"""Full-symmetry Chebyshev displacement fields and reduced LM."""
from itertools import product

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve

import cubature_generic as cg
from weight_teleport import StageBudget


def _directions(x, orbits, simplex, k, lower=0):
    """Average over the group, taking the SVD in the expanded-node metric."""
    n, dim = x.shape
    eye = np.eye(dim)
    transforms = cg.build_symmetry_group('simplex' if simplex else 'cube', dim, 'full')
    metric = sum(g.linear.T @ g.linear for g in transforms) / len(transforms)
    blocks = []
    for orbit in orbits:
        b = orbit.subspace_basis
        gram = orbit.size * (b.T @ metric @ b)
        blocks.append(b @ np.linalg.inv(np.linalg.cholesky(gram).T))
    lift = block_diag(*blocks)
    if not lift.shape[1]:
        return np.zeros((n, dim, 0))

    powers = np.array([a for a in product(range(k+1), repeat=dim) if lower <= sum(a) <= k
                       and (simplex or sum(a) % 2 == 1)])
    fields = 0
    for g in transforms:
        v = x @ g.linear.T + g.translation
        if simplex:
            u = np.c_[v, 1-v.sum(axis=1)]
            f = v[:, :, None] * (np.eye(dim, dim+1) - u[:, None, :])
            v = 2*v-1
        else:
            f = (1-v*v)[:, :, None] * eye
        f = np.linalg.inv(g.linear) @ f
        t = np.polynomial.chebyshev.chebvander(v, k)
        p = np.prod(t[:, np.arange(dim), powers], axis=2)
        fields += (f[..., None] * p[:, None, None, :]).reshape(n*dim, -1) / len(transforms)
    projected = np.linalg.lstsq(lift, fields, rcond=None)[0]
    q, s, _ = np.linalg.svd(projected, full_matrices=False)
    rank = np.count_nonzero(s > s[0]*1e-9)
    return (lift @ q[:, :rank]).reshape(n, dim, rank)


def solve_frequency(sb, orbits, params, descending=True, wall=None, teleport=None, barrier=None):
    """Optimize signed roots, using squared weights in every trial."""
    x, _, w, sizes = cg.decode_orbit_representatives(orbits, params)
    dim = sb.dimension
    simplex = sb.domain == 'simplex'
    eye = np.eye(dim)
    normals = np.vstack((-eye, np.ones(dim) if simplex else eye))
    offset = np.r_[np.zeros(dim), 1.] if simplex else np.ones(2*dim)
    tau = 1/(sb.degree+1)**2
    dof = sum(o.spatial_dof for o in orbits)
    history = []

    def evaluate(points, roots, jac=False):
        weights = roots**2
        if wall is not None:
            penalty, g, h = wall.evaluate(points, sizes)
        else:
            a = np.maximum(points @ normals.T - offset, 0)/tau
            with np.errstate(over='ignore'):
                h = np.expm1(a)
            if not np.isfinite(h).all():
                return np.inf, None
            penalty = 25*tau**2*(sizes @ (h-a).sum(1))
        if jac:
            values, grads = sb.evaluate_values_and_gradients(points)
        else:
            values = sb.evaluate_values(points)
        r = values @ (sizes*weights) - sb.exact_moments
        cost = r@r/2 + penalty
        if barrier is not None:
            modes = directions.reshape(points.size, rank) if jac else None
            extra, rows = barrier.terms(points, roots, jac, modes)
            cost += extra @ extra / 2
        if not jac:
            return cost, r
        j = np.c_[np.einsum('dmn,ndk,n->mk', grads, directions, sizes*weights), values*(2*sizes*roots)]
        if barrier is not None and rows is not None:
            r = np.r_[r, extra]
            j = np.vstack([j, rows])
        grad, mat = j.T @ r, j.T @ j
        if wall is not None:
            D = directions.reshape(x.size, rank)
            grad[:rank] += D.T@g.ravel()
            mat[:rank, :rank] += D.T@(h@directions).reshape(x.size, rank)
            return cost, grad, mat
        grad[:rank] += 25*tau*face.T @ (h*sizes[:, None]).ravel()
        curvature = ((a > 0)*(1+h)*sizes[:, None]).reshape(-1, 1)
        mat[:rank, :rank] += 25*face.T @ (curvature*face)
        return cost, grad, mat

    k = 1
    lower = 0
    if descending:
        # Locate the same full band that ascending search would use at the start.
        while True:
            full = _directions(x, orbits, simplex, k)
            if full.shape[-1] == dof:
                break
            k *= 2
        # Central inversion cancels all even shells on boxes.
        lower = k if simplex or k == 1 else k-1
    while True:
        # A point on a face loses the normal direction for every tangential
        # field. The initial full basis still spans the fixed orbit subspaces.
        reused = descending and lower == 0
        directions = full if reused else _directions(x, orbits, simplex, k, lower)
        rank = directions.shape[-1]
        face = np.einsum('fd,ndk->nfk', normals, directions).reshape(len(x)*len(normals), rank)
        lam = .25
        budget = StageBudget(250 if rank == dof else 30, rank == dof, teleport)
        for it in budget:
            cost, grad, mat = evaluate(x, w, True)
            diag = mat.diagonal().copy()
            diag[diag == 0] = 1e-12*diag.max()
            for _ in range(12):
                step = cho_solve(cho_factor(mat + lam*np.diag(diag)), -grad)
                trial, trial_roots = x + directions @ step[:rank], w + step[rank:]
                if wall is not None:
                    trial = wall.clip(trial)
                if barrier is not None:
                    trial_roots = barrier.floor(trial, trial_roots)
                new_cost, residual = evaluate(trial, trial_roots)
                if new_cost < cost:
                    x, w = trial, trial_roots
                    if teleport is not None:
                        x, w = teleport.apply(x, w)
                    jumped = x is not trial
                    if jumped and rank == dof:
                        _, residual = evaluate(x, w)
                    budget.accepted(residual, jumped)
                    lam = max(lam/3, 1e-13)
                    break
                lam = min(5*lam, 1e10)
            else:
                break
            if not jumped and rank < dof and new_cost > .995*cost and lam > 1e-6:
                break
        err = float(np.linalg.norm(evaluate(x, w)[1]))
        history.append(dict(K=k, lower=lower, reused_full_basis=reused, rank=rank, iterations=it, limit=budget.limit, residual=err,
                            nonpositive_nodes=int(sizes[w**2 <= 0].sum())))
        if budget.stopped:
            return None, x, history
        if rank == dof:
            break
        if descending:
            lower = max(0, lower - (1 if simplex else 2))
        else:
            k *= 2

    if np.any(w**2 <= 0):
        return None, x, history
    q = np.concatenate([np.r_[o.subspace_basis.T @ (v-o.subspace_origin), root]
                        for o, v, root in zip(orbits, x, w)])
    return q, x, history
