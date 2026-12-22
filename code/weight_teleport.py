"""Angular weight floors, soft penalties and fallback orbit relocation."""
from collections import deque

import numpy as np

import cubature_generic as cg
from angular_barrier import simplex_angles


class StageBudget:
    """Stage-local allowance, with jump numbering shared across one solver run."""

    window = 50

    def __init__(self, limit, final, teleport):
        self.limit = limit
        self.final = final
        self.teleport = teleport
        self.history = deque(maxlen=self.window + 1)
        self.steps = 0

    def __iter__(self):
        while self.steps < self.limit and not self.stopped:
            self.steps += 1
            yield self.steps

    @property
    def stopped(self):
        return self.teleport is not None and self.teleport.jump_steps >= 20

    def accepted(self, residual, jumped):
        if jumped:
            self.teleport.jump_steps += 1
            if self.stopped:
                return
            self.limit += 21 - self.teleport.jump_steps
            self.history.clear()
        if not self.final:
            return
        self.history.append(float(np.linalg.norm(residual)))
        if self.steps < self.limit or self.history[-1] < 1e-12:
            return
        if len(self.history) <= self.window:
            # Finish a fresh window after a late jump.
            self.limit += self.window + 1 - len(self.history)
        elif self.history[-1] <= 0.9 * self.history[0]:
            self.limit += self.window


class WeightScale:
    """Corner weight of the angular quadrature, normalized by current node density."""

    def __init__(self, wall, orbits):
        self.last_points = None
        self.wall = wall
        self.orbits = orbits
        self.sizes = np.array([o.size for o in orbits])
        self.columns = cg.orbit_layout(orbits).weight_columns
        delta = wall.b / 2
        dim = len(orbits[0].subspace_origin)
        if wall.simplex:
            corner = np.full((1, dim+1), delta)
            corner[0, -1] = np.pi/2 - dim*delta
            self.minimum = simplex_jacobian(corner)[0]
        else:
            self.minimum = np.sin(delta)**dim

    def threshold(self, points):
        # Projection, trial cost and the next Jacobian often reuse the same grid.
        if self.last_points is not None and np.array_equal(points, self.last_points):
            return self.last_threshold
        if self.wall.simplex:
            theta, _ = simplex_angles(self.wall.bary(points))
            factors = simplex_jacobian(theta)
        else:
            factors = np.sqrt(1-points**2).prod(axis=1)
        self.last_points = points.copy()
        self.last_threshold = self.minimum / (16 * (self.sizes @ factors))
        return self.last_threshold


class WeightBarrier(WeightScale):
    """Project trial roots and add a soft residual below twice the floor."""

    def floor(self, points, roots):
        limit = np.sqrt(self.threshold(points))
        if np.min(np.abs(roots)) >= limit:
            return roots
        return np.copysign(np.maximum(np.abs(roots), limit), roots)

    def project(self, params):
        x, _, roots, _ = cg.decode_orbit_representatives(self.orbits, params)
        corrected = self.floor(x, roots)
        if corrected is roots:
            return params
        out = params.copy()
        out[self.columns] = corrected
        return out

    def gradient(self, points):
        """Differentiate the soft threshold including its normalization."""
        if self.wall.simplex:
            bary = self.wall.bary(points)
            theta, scale = simplex_angles(bary)
            factors = simplex_jacobian(theta)
            # d log(J)/d theta, then implicitly differentiate sum(theta)=pi/2.
            sine = np.sin(2*theta)
            g = (2*np.cos(2*theta)/sine
                 + 1/(np.cos(theta)**2*np.tan(theta).sum(axis=1, keepdims=True))
                 - theta.shape[1]*sine/scale)
            normal = bary/sine
            g -= (g*normal).sum(axis=1, keepdims=True)/normal.sum(axis=1, keepdims=True)
            g *= scale/sine
            g = g[:, :-1]-g[:, -1:]
        else:
            factors = np.sqrt(1-points**2).prod(axis=1)
            g = -points/(1-points**2)
        mass = self.sizes*factors
        return -self.minimum/(8*mass.sum()**2) * mass[:, None]*g

    def terms(self, points, roots, jac=False, directions=None):
        b = 2*self.threshold(points)
        w = roots**2
        active = np.flatnonzero(w < b)
        scale = 5*np.sqrt(self.sizes[active])
        ratio = b/w[active]
        residual = scale*b*(ratio-1)
        if not jac or not len(active):
            return residual, None
        db = self.gradient(points)
        if directions is None:
            # Packed LM coordinates interleave positions with signed roots.
            derivative = np.zeros(self.columns[-1]+1)
            for i, orbit, grad in zip(self.columns, self.orbits, db):
                derivative[i-orbit.spatial_dof:i] = grad @ orbit.subspace_basis
            columns = self.columns[active]
        else:
            # Frequency coordinates put every signed root after the modes.
            derivative = np.r_[db.ravel() @ directions, np.zeros(len(roots))]
            columns = directions.shape[1]+active
        rows = np.outer(scale*(2*ratio-1), derivative)
        rows[np.arange(len(active)), columns] = -scale*ratio**2*2*roots[active]
        return residual, rows

    def cost(self, params):
        x, _, roots, _ = cg.decode_orbit_representatives(self.orbits, params)
        r, _ = self.terms(x, roots)
        return r @ r / 2

    def append(self, params, r, j):
        x, _, roots, _ = cg.decode_orbit_representatives(self.orbits, params)
        extra, rows = self.terms(x, roots, jac=True)
        if rows is None:
            return r, j
        return np.r_[r, extra], np.vstack([j, rows])


class WeightTeleport(WeightScale):
    def __init__(self, wall, orbits, seed):
        super().__init__(wall, orbits)
        self.positions = np.random.default_rng(seed)
        self.center_weights = np.random.default_rng([seed, 71])
        self.count = 0
        self.jump_steps = 0

    def relocate(self, orbit):
        # The initial representative encodes the equal coordinates and fixed axes.
        v = orbit.representative_point()
        delta = self.wall.b / 2
        if self.wall.simplex:
            bary = np.r_[v, 1-v.sum()]
            _, idx = np.unique(bary.round(10), return_inverse=True)
            angles = self.positions.exponential(size=idx.max()+1)[idx]
            angles *= (np.pi/2 - len(bary)*delta) / angles.sum()
            z = np.sin(delta + angles)**2
            return z[:-1]/z.sum()
        levels, idx = np.unique(np.abs(v).round(10), return_inverse=True)
        angles = self.positions.uniform(0, np.pi/2-delta, len(levels))
        angles[levels == 0] = 0
        return np.sign(v)*np.sin(angles[idx])

    def apply(self, points, roots):
        """Keep signed roots, total mass and orbit multiplicities intact."""
        weights = roots**2
        low = self.threshold(points)
        mask = weights < low
        if not mask.any() or mask.all():
            return points, roots
        total = self.sizes @ weights
        mean = total / self.sizes.sum()
        if mean < low:
            return points, roots
        moved = points.copy()
        updated = weights.copy()
        for i in np.flatnonzero(mask):
            orbit = self.orbits[i]
            if orbit.size == 1:
                updated[i] = self.center_weights.uniform(low, 2*mean-low)
            else:
                moved[i] = self.relocate(orbit)
                updated[i] = mean
        remaining = total - self.sizes[mask] @ updated[mask]
        if remaining <= 0:
            return points, roots
        updated[~mask] *= remaining / (self.sizes[~mask] @ weights[~mask])
        self.count += int(mask.sum())
        return moved, np.copysign(np.sqrt(updated), roots)

    def packed(self, params):
        x, _, roots, _ = cg.decode_orbit_representatives(self.orbits, params)
        y, new_roots = self.apply(x, roots)
        if y is x:
            return params
        out = params.copy()
        for i in np.flatnonzero((x != y).any(axis=1)):
            orbit = self.orbits[i]
            j = self.columns[i]
            out[j-orbit.spatial_dof:j] = orbit.subspace_basis.T @ (y[i]-orbit.subspace_origin)
        out[self.columns] = new_roots
        return out


def simplex_jacobian(theta):
    """Jacobian of normalized sin² on the sum(theta)=pi/2 hyperplane."""
    z = np.sin(theta)**2
    deriv = np.sin(2*theta)
    return (deriv.prod(axis=1) * (z/deriv).sum(axis=1)
            / z.sum(axis=1)**theta.shape[1])
