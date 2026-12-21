"""Symmetric angular face barrier for the fully symmetric grid search."""
import numpy as np
import cubature_generic as cg


def simplex_angles(bary):
    """Invert normalized squared sines with sum(theta)=pi/2."""
    lo = np.zeros((len(bary), 1))
    hi = np.ones_like(lo)
    for _ in range(52):
        mid = (lo + hi) / 2
        small = np.arcsin(np.sqrt(mid*bary)).sum(1, keepdims=True) < np.pi/2
        lo = np.where(small, mid, lo)
        hi = np.where(small, hi, mid)
    scale = (lo + hi) / 2
    return np.arcsin(np.sqrt(scale*bary)), scale


class AngularBarrier:
    def __init__(self, domain, n):
        self.simplex = domain in ('triangle', 'tetra')
        divisor = dict(cube=n, square=n+.54, triangle=2*n+1, tetra=2*n+2)
        self.b = np.pi / divisor[domain] / 8
        self.limit = np.cos(self.b/2) - 1e-15

    @staticmethod
    def bary(x):
        return np.c_[x, 1-x.sum(1)]

    def clip(self, x):
        if not self.simplex:
            return x if abs(x).max() <= self.limit else np.clip(x, -self.limit, self.limit)
        # Scale lies in [1/(dim+1),1] since sum sin²(theta) >= 1/(dim+1).
        b = self.bary(x)
        floor = self.b/2 + 1e-12
        near = b.min(1) < b.shape[1]*np.sin(floor)**2
        if not near.any():
            return x
        y = np.maximum(b[near], 0)
        theta, _ = simplex_angles(y/y.sum(1, keepdims=True))
        moved = theta.min(1) < floor
        if not moved.any():
            return x
        # Redistribute excess angle proportionally, preserving equal coordinates.
        excess = np.maximum(theta[moved]-floor, 0)
        free = np.pi/2 - floor*b.shape[1]
        z = np.sin(floor + free*excess/excess.sum(1, keepdims=True))**2
        out = x.copy()
        out[np.flatnonzero(near)[moved]] = z[:, :-1]/z.sum(1, keepdims=True)
        return out

    def project(self, q, orbits):
        x = cg.decode_orbit_representatives(orbits, q)[0]
        y = self.clip(x)
        if y is x:
            return q
        out = q.copy()
        i = 0
        for orbit, v, z in zip(orbits, x, y):
            j = i + orbit.spatial_dof
            if np.any(v != z):
                out[i:j] = orbit.subspace_basis.T @ (z-orbit.subspace_origin)
            i = j+1
        return out

    def evaluate(self, x, sizes):
        b = self.b
        if not self.simplex:
            d = np.arccos(abs(x))
            t = np.maximum(b/d-1, 0)
            u = np.sqrt(1-x*x)
            a = b/(d*d*u)
            c = 25*b*b*sizes[:, None]
            g = c*t*a*np.sign(x)
            h = c*((t > 0)*a*a+t*a*(2/(d*u)+abs(x)/u**2))
            return .5*np.sum(c*t*t), g, h[:, :, None]*np.eye(x.shape[1])
        y = self.bary(x)
        near = y.min(1) < y.shape[1]*np.sin(b)**2
        g = np.zeros_like(x)
        h = np.zeros((*x.shape, x.shape[1]))
        if not near.any():
            return 0., g, h
        y = y[near]
        d, scale = simplex_angles(y)
        t = np.maximum(b/d-1, 0)
        c = 25*b*b*sizes[near, None]
        # Differentiate sum(theta)=pi/2 implicitly, including normalization.
        inv = 1/np.sin(2*d)
        jac = scale[:, :, None]*inv[:, :, None]*np.eye(y.shape[1])
        normal = y*inv
        jac -= (normal/normal.sum(1, keepdims=True))[:, :, None]*jac.sum(1, keepdims=True)
        jac = (jac[:, :, :-1]-jac[:, :, -1:])*(-b/d**2)[:, :, None]
        g[near] = np.einsum('nij,ni->nj', jac, c*t)
        h[near] = jac.transpose(0, 2, 1) @ (jac*(c*(t>0))[:, :, None])
        return .5*np.sum(c*t*t), g, h

    def penalty(self, orbits, q):
        x, _, _, sizes = cg.decode_orbit_representatives(orbits, q)
        cost, g, h = self.evaluate(x, sizes)
        grad = np.zeros_like(q)
        blocks = []
        if not cost:
            return cost, grad, blocks
        i = 0
        for orbit, v, z in zip(orbits, g, h):
            j = i + orbit.spatial_dof
            if z.any() and j > i:
                basis = orbit.subspace_basis
                grad[i:j] = basis.T@v
                blocks.append((i, j-i, basis.T@z@basis))
            i = j+1
        return cost, grad, blocks
