"""Projected damped Newton search for small PI, equal and density-weighted rules."""
import argparse
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from atlas_kernels import compiled
from scipy.linalg import solve_triangular, cho_factor, cho_solve
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_atlas as atlas
from rule_io import write_rule

families = dict(EQW="equal_weights", MPC="minimal_pointcount_for_degree_n_PI", TW="theoretical_weights")
NEW_DOMAINS = ("shell", "torus", "cylinder", "cone", "sphere3", "hyperball")


def _fill_moments(powers, exponents, weights, values, derivative):
    """Fill the Vandermonde matrix and optionally its weighted coordinate derivatives.

    Differentiate powers directly so that nodes on coordinate planes are safe.
    """
    dim = exponents.shape[1]
    want_jac = derivative.shape[0] != 0
    # The common 2D and 3D domains have short products. Hoist their degrees
    # out of the node loop and avoid repeated coordinate-index branches.
    if dim == 2:
        for row in range(len(exponents)):
            a, b = exponents[row, 0], exponents[row, 1]
            for i in range(len(weights)):
                x, y = powers[a, 0, i], powers[b, 1, i]
                values[row, i] = x*y
                if want_jac:
                    derivative[row, i, 0] = a*powers[max(a-1, 0), 0, i]*y*weights[i]
                    derivative[row, i, 1] = b*powers[max(b-1, 0), 1, i]*x*weights[i]
    elif dim == 3:
        for row in range(len(exponents)):
            a, b, c = exponents[row, 0], exponents[row, 1], exponents[row, 2]
            for i in range(len(weights)):
                x, y, z = powers[a, 0, i], powers[b, 1, i], powers[c, 2, i]
                values[row, i] = x*y*z
                if want_jac:
                    derivative[row, i, 0] = a*powers[max(a-1, 0), 0, i]*y*z*weights[i]
                    derivative[row, i, 1] = b*powers[max(b-1, 0), 1, i]*x*z*weights[i]
                    derivative[row, i, 2] = c*powers[max(c-1, 0), 2, i]*x*y*weights[i]
    else:
        for row in range(len(exponents)):
            for i in range(len(weights)):
                value = 1.0
                for k in range(dim):
                    value *= powers[exponents[row, k], k, i]
                values[row, i] = value
                if not want_jac:
                    continue
                for k in range(dim):
                    e = exponents[row, k]
                    partial = e*powers[max(e-1, 0), k, i]
                    for j in range(dim):
                        if j != k:
                            partial *= powers[exponents[row, j], j, i]
                    derivative[row, i, k] = partial*weights[i]


compiled_moments = compiled(_fill_moments)


def _fill_powers(points, powers):
    """Degree-first powers with contiguous node columns and no broadcast temporary."""
    for c in range(points.shape[1]):
        for i in range(len(points)):
            powers[0, c, i] = 1.0
        for k in range(1, len(powers)):
            for i in range(len(points)):
                powers[k, c, i] = powers[k - 1, c, i] * points[i, c]


compiled_powers = compiled(_fill_powers)


def _moment_arrays(points, exponents, weights, degree, num_parameters, jac):
    """Moment tables and weighted coordinate derivatives, leaving BLAS outside.

    Use the same compiled evaluation for independent CLI and family-wrapper
    searches. Tiny arrays keep the NumPy path to avoid cold JIT overhead.
    """
    dim = points.shape[1]
    powers = np.empty((degree + 1, dim, len(points)))
    J = np.empty((len(exponents) if jac else 0, len(points), num_parameters))
    if compiled_moments is not None and compiled_powers is not None and len(exponents)*len(points) >= 512:
        M = np.empty((len(exponents), len(points)))
        compiled_powers(points, powers)
        compiled_moments(powers, exponents, weights, M, J)
    else:
        powers[0] = 1.0
        np.cumprod(np.broadcast_to(points.T, powers[1:].shape), axis=0, out=powers[1:])
        factors = powers[exponents.T, np.arange(dim)[:, None]]
        M = factors.prod(0)
        if jac:
            for k in range(dim):
                deriv = exponents[:, k, None]*powers[np.maximum(exponents[:, k]-1, 0), k]
                for j in range(dim):
                    if j != k:
                        deriv *= factors[j]
                J[:, :, k] = deriv*weights
    return M, J


def search(dom, n, tag, counts, seed, tries, out, central=False, *, starts=(), quality="PI", deadline=math.inf, pin_negative=False):
    """Use optional (nodes, physical weights) starts before random restarts.

    With out=None return the fitted arrays for the family search driver.
    The original command line retains its deterministic random sequence.
    """
    if time.monotonic() >= deadline:
        return
    if quality in ("NI", "NO") and dom in ("triangle", "square", "tetra", "cube"):
        from neg_weight_search import signed_point_lower_bound, exterior_ray_point
        lower = signed_point_lower_bound(dom, n)
        counts = [count for count in counts if count >= lower]
        if not counts:
            print(f"No signed rule: all counts < {lower} (positive moment-rank plus one negative node)", flush=True)
            return
    rng = np.random.default_rng(seed)
    d = atlas.DIM[dom]
    vol = atlas.VOL[dom]
    requested_tag = tag
    free = tag == "MPC"
    sphere = dom in ("sphere", "sphere3") and quality.endswith("I")
    if tag == "TW" and dom in ("sphere", "sphere3", "torus"):   # constant density
        tag = "EQW"
    basis = None
    if free and quality in ("NI", "NO", "PO") and not central and dom in ("triangle", "square", "tetra", "cube"):
        # The exact orthogonal polynomial basis avoids an ill-conditioned
        # monomial Gram factorization on high-degree signed/exterior fits.
        from cubature_generic import CubeBasis, SimplexBasis
        basis = (SimplexBasis if dom in ("triangle", "tetra") else CubeBasis)(d, n)
    else:
        E, target = atlas.monomials(dom, n)
        if central:
            keep = E.sum(1) % 2 == 0
            E, target = E[keep], target[keep]
        if sphere:
            keep = E[:, -1] <= 1
            E, target = E[keep], target[keep]
        if dom == "torus" and quality.endswith("I"):
            keep = E[:, 2] < 4
            E, target = E[keep], target[keep]
        target = target / vol
        # Whiten the moment system using the Gram matrix of the monomials.
        powers, moments = atlas.monomials(dom, 2*n)
        table = np.zeros((2*n+1,)*d)
        table[tuple(powers.T)] = moments / vol
        gram = table[tuple((E[:, None] + E).transpose(2, 0, 1))]
        L = np.linalg.cholesky(gram + np.eye(len(E))*1e-16)
        A = solve_triangular(L, np.eye(len(E)), lower=True)

    negative_pin = None

    def project(p):
        X = p[:, :d]
        if free and quality.startswith("P"):
            p[:, d] = np.maximum(0.001, p[:, d])
        if negative_pin is not None:
            index, mass = negative_pin
            p[index, d] = mass
        if quality.endswith("O"):
            return p
        if dom in ("interval", "square", "cube"):
            np.clip(X, -0.9999999, 0.9999999, out=X)
        elif dom in ("triangle", "tetra"):
            np.maximum(X, 1e-7, out=X)
            X /= np.maximum(1, X.sum(1, keepdims=True)/0.9999999)
        elif dom == "prism":
            X[:, :2] = np.maximum(X[:, :2], 1e-7)
            X[:, :2] /= np.maximum(1, X[:, :2].sum(1, keepdims=True)/0.9999999)
            X[:, 2] = X[:, 2].clip(-0.9999999, 0.9999999)
        elif dom == "pyramid":
            floor = 1e-7 if tag == "TW" else 0
            X[:, 2] = X[:, 2].clip(floor, 0.9999999)
            h = 1-X[:, 2:]
            X[:, :2] = X[:, :2].clip(-h*(1-floor), h*(1-floor))
        elif dom in ("cylinder", "cone"):
            X[:, 2] = X[:, 2].clip(-.9999999 if dom=="cylinder" else 1e-7,.9999999)
            cap = np.ones(len(X)) if dom=="cylinder" else X[:,2]
            rho = np.linalg.norm(X[:,:2],axis=1)
            X[:,:2] /= np.maximum(1,rho/(cap*(1-1e-7)))[:,None]
        elif dom == "shell":
            r = np.linalg.norm(X,axis=1)
            X[r==0,0] = .75
            r = np.linalg.norm(X,axis=1)
            X *= (np.clip(r,.5000001,.9999999)/r)[:,None]
        elif tag == "TW" and dom in ("disk", "ball", "hyperball"):
            # the density sqrt(1-r^2) needs interior nodes
            X /= np.maximum(1, np.linalg.norm(X, axis=1)/0.9999999)[:, None]
        elif dom == "torus":
            rho = np.linalg.norm(X[:,:2],axis=1)
            u = np.arctan2(X[:,1],X[:,0])
            v = np.arctan2(X[:,2],rho-2)
            X[:] = np.c_[(2+np.cos(v))*np.cos(u),(2+np.cos(v))*np.sin(u),np.sin(v)]
        else:
            r = np.linalg.norm(X, axis=1, keepdims=True)
            if sphere:
                X[r[:,0]==0,0] = 1
                r = np.linalg.norm(X, axis=1, keepdims=True)
            X /= r if sphere else np.maximum(1, r)
        if central:
            pairs = len(p)//2
            X[pairs:2*pairs] = -X[:pairs]
            X[2*pairs:] = 0
            if free:
                p[pairs:2*pairs, d] = p[:pairs, d]
        return p

    def evaluate(p, jac):
        X = p[:, :d]
        w = p[:, d]/len(p) if free else np.full(len(p), 1/len(p))
        if basis is not None:
            if jac:
                values, gradients = basis.evaluate_values_and_gradients(X)
            else:
                values = basis.evaluate_values(X)
            residual = values @ w - basis.exact_moments
            if not jac:
                return residual, w
            J = np.empty((basis.num_basis, len(p), d+1))
            J[:, :, :d] = np.moveaxis(gradients, 0, -1) * w[None, :, None]
            J[:, :, d] = values / len(p)
            if negative_pin is not None:
                J[:, negative_pin[0], d] = 0
            return residual, J.reshape(basis.num_basis, -1)
        if tag == "TW" and dom in ("interval", "square", "cube"):
            rho = np.prod(np.sqrt(1-X*X), axis=1)
            w = rho/rho.sum()
        elif tag == "TW" and dom in ("triangle", "tetra"):
            t = 1-X.sum(1)
            rho = np.sqrt(X.prod(1)*t)
            w = rho/rho.sum()
        elif tag == "TW" and dom in ("disk", "ball", "hyperball"):
            rho = np.sqrt(np.maximum(1e-30, 1-(X*X).sum(1)))
            w = rho/rho.sum()
        elif tag == "TW" and dom == "shell":
            r = np.linalg.norm(X, axis=1)
            rho = np.sqrt(np.maximum(1e-30, (1-r)*(r-atlas.SHELL_R)))
            w = rho/rho.sum()
        elif tag == "TW" and dom == "cylinder":
            s = (X[:, :2]**2).sum(1)
            rho = np.sqrt(np.maximum(1e-30, (1-s)*(1-X[:, 2]**2)))
            w = rho/rho.sum()
        elif tag == "TW" and dom == "cone":
            s = (X[:, :2]**2).sum(1)
            rho = np.sqrt(np.maximum(1e-30, (X[:, 2]**2-s)*(1-X[:, 2])))
            w = rho/rho.sum()
        elif tag == "TW" and dom == "pyramid":
            x, y, z = X.T
            h = 1-z
            u = h*h-x*x
            v = h*h-y*y
            rho = np.sqrt(z*u*v)
            w = rho/rho.sum()
        elif tag == "TW":
            x, y, z = X.T
            t = 1-x-y
            rho = np.sqrt(x*y*t*(1-z*z))
            w = rho/rho.sum()
        M, J = _moment_arrays(X, E, w, n, p.shape[1], jac)
        b = M@w
        residual = A@(b-target)
        if not jac:
            return residual, w
        if sphere:
            J[:, :, :d] -= (J[:, :, :d]*X).sum(2, keepdims=True)*X
        elif dom == "torus" and quality.endswith("I"):
            rho = np.linalg.norm(X[:,:2],axis=1)
            normal = np.c_[X[:,:2]*(1-2/rho)[:,None],X[:,2]]
            J[:, :, :d] -= (J[:, :, :d]*normal).sum(2,keepdims=True)*normal
        if free:
            J[:, :, d] = M/len(p)
            if negative_pin is not None:
                J[:, negative_pin[0], d] = 0
        if tag == "TW":
            # Differentiate the normalized weights using the log-density.
            if dom in ("interval", "square", "cube"):
                grad = -X/(1-X*X)
            elif dom in ("triangle", "tetra"):
                grad = 0.5/X-0.5/t[:, None]
            elif dom in ("disk", "ball", "hyperball"):
                grad = -X/rho[:, None]**2
            elif dom == "shell":
                grad = (0.5*(1/(r-atlas.SHELL_R)-1/(1-r))/r)[:, None]*X
            elif dom == "cylinder":
                grad = np.c_[-X[:, :2]/(1-s)[:, None], -X[:, 2]/(1-X[:, 2]**2)]
            elif dom == "cone":
                q = X[:, 2]**2-s
                grad = np.c_[-X[:, :2]/q[:, None], X[:, 2]/q-0.5/(1-X[:, 2])]
            elif dom == "pyramid":
                grad = np.stack([-x/u, -y/v, 0.5/z-h/u-h/v], axis=1)
            else:
                grad = np.stack([0.5/x-0.5/t, 0.5/y-0.5/t, -z/(1-z*z)], axis=1)
            J += ((M-b[:, None])*w)[:, :, None]*grad
        if central:
            pairs = len(p)//2
            J[:, :pairs] *= 2
            J[:, pairs:2*pairs] = 0
            J[:, 2*pairs:, :d] = 0
        return residual, A@J.reshape(len(E), -1)

    def refine(p, stop=deadline):
        """Refit one start and report its lowest scaled residual norm."""
        low = math.inf
        damping = 0.01
        for step in range(180):
            if time.monotonic() >= stop:
                break
            with np.errstate(over="ignore", invalid="ignore"):
                r, J = evaluate(p, True)
                err = np.linalg.norm(r)
            if not np.isfinite(err) or not np.isfinite(J).all():
                break
            low = min(low, err)
            if err < 3e-15 or damping > 1e7:
                break
            with np.errstate(over="ignore", invalid="ignore"):
                H = J@J.T
            if not np.isfinite(H).all():
                break
            for attempt in range(14):
                if time.monotonic() >= stop:
                    break
                # For exterior starts the Gram matrix may have very unequal
                # scales. A positive diagonal shift can round away, so failed
                # Cholesky is a rejected trial, not the end of the count search.
                try:
                    with np.errstate(over="ignore", invalid="ignore"):
                        delta = J.T@cho_solve(cho_factor(H+damping*np.eye(len(r))), r)
                except np.linalg.LinAlgError:
                    damping *= 5
                    continue
                if not np.isfinite(delta).all():
                    damping *= 5
                    continue
                with np.errstate(over="ignore", invalid="ignore"):
                    q = project(p-delta.reshape(p.shape))
                    trial_err = np.linalg.norm(evaluate(q, False)[0]) if np.isfinite(q).all() else math.inf
                if trial_err < err:
                    p = q
                    damping = max(1e-12, damping*0.25)
                    break
                damping *= 5
        return p, low

    best = None
    for N in counts:
        low = math.inf
        quality_rejections = {}
        for trial in range(tries):
            if time.monotonic() >= deadline:
                break
            p = rng.uniform(-1, 1, (N, d+int(free)))
            if free:
                p[:, d] = 1
            if dom in ("triangle", "tetra"):
                p[:, :d] = rng.dirichlet(np.ones(d+1), N)[:, :d]
            if dom == "prism":
                p[:, :2] = rng.dirichlet(np.ones(3), N)[:, :2]
            if dom == "pyramid":
                p[:, 2] = rng.beta(1, 3, N)
                p[:, :2] *= 1-p[:, 2:3]
            if tag == "TW" and dom in ("disk", "ball"):
                p[:, :d] /= np.maximum(1, np.linalg.norm(p[:, :d], axis=1)/0.99)[:, None]
                p[:, :d] *= 0.98
            if dom in NEW_DOMAINS:
                from interpolatory_search import sample
                p[:,:d] = sample(dom,N,rng)
            if trial < len(starts):
                nodes, mass = starts[trial]
                p[:, :d] = nodes
                if free:
                    p[:, d] = mass*N/vol
            elif quality.startswith("N"):
                p[0, d] = -0.5
                if quality == "NO" and dom in ("triangle", "square", "tetra", "cube") and trial % 2:
                    # Do not start every exterior fit with interior nodes.
                    # Normalize signed mass, then force a distinct exterior
                    # node on half of the random starts.
                    p[1:, d] = (N + 0.5) / (N - 1)
                    exterior = exterior_ray_point(dom, p[-1, :d], 0.2)
                    if exterior is not None:
                        p[-1, :d] = exterior
            elif quality == "PO" and trial % 2:
                # A positive exterior search should not restart exclusively
                # inside the domain. Geometry is still checked independently.
                if dom in ("triangle", "square", "tetra", "cube"):
                    from neg_weight_search import exterior_ray_point
                    outside = exterior_ray_point(dom,p[-1,:d],0.1)
                    if outside is not None:
                        p[-1,:d] = outside
                elif dom == "pyramid":
                    p[-1,0] = 1-p[-1,2]+0.1
                elif dom in ("shell","hyperball","cylinder","cone"):
                    p[-1,0] = 1.1
            if best is not None and trial == 0:
                p = best[np.argsort(weights)[-N:]].copy()
            negative_pin = None
            if pin_negative and quality == "NI" and free and trial < len(starts):
                index = int(np.argmin(p[:, d]))
                if p[index, d] < 0:
                    negative_pin = index, p[index, d]
            if central and N%2 and dom in ("sphere","sphere3","shell","torus"):
                continue
            project(p)
            stop = deadline
            if quality in ("NI","NO","PO") and math.isfinite(deadline):
                now = time.monotonic()
                stop = now + max(0,deadline-now)/min(3,tries-trial)
            p, err = refine(p, stop)
            low = min(low, err)
            X = p[:, :d]
            with np.errstate(over="ignore", invalid="ignore"):
                w = vol*evaluate(p, False)[1]
            if not np.isfinite(X).all() or not np.isfinite(w).all():
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                residual = atlas.moment_residual(dom, n, X, w)
            if not math.isfinite(residual) or residual >= 3e-14:
                continue
            if N > 1 and pdist(X).min() <= 1e-5:
                print(f"{dom} {n} {tag} {N}: moment fit has coincident or close nodes", flush=True)
                if tag != "EQW" or out is not None or central:
                    continue
                # Merging would double a weight. Break the symmetry of the
                # coincident nodes, then restore the moments by a fresh fit.
                print("Separating nodes and refitting with equal weights.", flush=True)
                p, err = refine(project(p + rng.normal(0, 0.003, p.shape)))
                low = min(low, err)
                X = p[:, :d]
                w = vol*evaluate(p, False)[1]
                residual = atlas.moment_residual(dom, n, X, w)
            if residual < 3e-14 and (N == 1 or pdist(X).min() > 1e-5):
                if out is None:
                    actual_quality = atlas.quality(w.min(), atlas.margin(dom, X))
                    if actual_quality != quality:
                        quality_rejections[actual_quality] = quality_rejections.get(actual_quality, 0) + 1
                        continue
                best = p
                weights = w
                break
        if out is None:
            print(f"{dom} {n} {tag} {N}: best whitened norm {low:.3e}", flush=True)
            if quality_rejections:
                details = ", ".join(f"{q}: {count}" for q, count in sorted(quality_rejections.items()))
                print(f"{dom} {n} {tag} {N}: rejected exact distinct fits by quality "
                      f"({details}); requested {quality}", flush=True)
        else:
            print(dom, n, tag, N, low, flush=True)
        if best is not None and (counts[0] <= counts[-1] or len(best) != N):
            break
    if best is None:
        return
    if out is None:
        return best[:, :d], weights
    N = len(best)
    rid = f"CA-{atlas.SYM[dom]}-{n:02}-{N}-PI-{requested_tag}"
    rule = dict(id=rid, family=families[requested_tag], domain=dom, dimension=d, degree=n,
                points=N, quality="PI", origin="found", author="OpenAI Codex (AI-assisted)",
                status="proposed", nodes=best[:, :d].tolist(), weights=weights.tolist(),
                method="Projected damped Newton iteration on Gram-scaled moments with seeded random starts.",
                reproduce=dict(script="code/gap_search.py", seed=seed,
                               command="OPENBLAS_NUM_THREADS=1 python "+shlex.join(sys.argv)))
    folder = out/families[requested_tag]/dom
    folder.mkdir(parents=True, exist_ok=True)
    write_rule(str(folder/(rid+".json")), rule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["cube", "tetra", "prism", "pyramid", "ball", "sphere", "disk", *NEW_DOMAINS])
    parser.add_argument("degree", type=int)
    parser.add_argument("tag", choices=families)
    parser.add_argument("counts", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tries", type=int, default=4)
    parser.add_argument("--central", action="store_true")
    args = parser.parse_args()
    if min(args.counts) < 1 or args.degree < 1 or args.tries < 1:
        parser.error("degree, counts and tries must be positive")
    if args.counts not in (sorted(args.counts), sorted(args.counts, reverse=True)):
        parser.error("counts must be monotone")
    if args.central and (args.domain not in ("ball", "disk", "sphere", "sphere3", "torus", "shell", "hyperball", "cylinder") or
                         (args.domain in ("sphere","sphere3","torus","shell") and any(k % 2 for k in args.counts))):
        parser.error("central requires ball, disk or even counts on sphere")
    if args.tag == "TW" and args.domain not in ("prism", "cube", "tetra", "disk", "ball", *NEW_DOMAINS):
        parser.error("unsupported TW density")
    search(args.domain, args.degree, args.tag, args.counts, args.seed, args.tries, args.out, args.central)
