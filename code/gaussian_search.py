"""Numerical cubature on R^d for the measure exp(-|x|^2) dx.

Hermite products are orthonormal for the normalized Gaussian measure.
For odd degrees try an antipodal orbit system as well as the unconstrained
system. No boundary or coordinate penalties: all coordinates are free.
"""
import argparse
from functools import lru_cache
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas as atlas
from add_interpolation import memory_budget
from rule_io import load_rule, write_rule

DOMAINS = {"plane_gauss": 2, "space_gauss": 3, "hyperspace_gauss": 4}
FAMILIES = {
    "minimal_pointcount_for_degree_n_PI": ("PI", "MPC"),
    "minimal_pointcount_for_degree_n_NI": ("NI", "MPCNI"),
    "equal_weights": ("PI", "EQW"),
}


def exponents(d, q, central=False, fixed=False):
    def total_degree(dim, remaining):
        if dim == 0:
            yield ()
        else:
            for a in range(remaining + 1):
                for rest in total_degree(dim - 1, remaining - a):
                    yield (a,) + rest

    return np.array([e for e in total_degree(d, q)
                     if (not central or sum(e) % 2 == 0)
                     and (not fixed or sum(e) != 0)], dtype=np.int64).reshape(-1, d)


def hermite(x, q):
    n, d = x.shape
    h = np.empty((n, d, q + 1))
    for i in range(n):
        for j in range(d):
            h[i, j, 0] = 1.0
            if q >= 1:
                h[i, j, 1] = math.sqrt(2.0) * x[i, j]
            for k in range(1, q):
                h[i, j, k + 1] = (math.sqrt(2.0 / (k + 1)) * x[i, j] * h[i, j, k]
                                    - math.sqrt(k / (k + 1)) * h[i, j, k - 1])
    return h


def _moments(x, w, exps, q, free_nodes, fixed, jac):
    """Residual and analytic derivatives, with orbit masses as weight variables."""
    n, d = x.shape
    h = hermite(x, q)
    m = len(exps)
    r = np.zeros(m)
    cols = free_nodes * d + (0 if fixed else n)
    J = np.zeros((m, cols)) if jac else np.empty((0, 0))
    for k in range(m):
        e = exps[k]
        constant = True
        for j in range(d):
            if e[j]:
                constant = False
        if constant:
            r[k] = -1.0
        for i in range(n):
            v = 1.0
            for j in range(d):
                v *= h[i, j, e[j]]
            r[k] += w[i] * v
            if jac:
                if not fixed:
                    J[k, free_nodes * d + i] = v
                if i < free_nodes:
                    for j in range(d):
                        if e[j] == 0:
                            continue
                        dv = math.sqrt(2.0 * e[j]) * h[i, j, e[j] - 1]
                        for l in range(d):
                            if l != j:
                                dv *= h[i, l, e[l]]
                        J[k, i * d + j] = w[i] * dv
    return r, J


@lru_cache(maxsize=1)
def compiled_moments():
    """Initialize Numba only when a sufficiently large moment fit needs it."""
    from numba import njit
    from numba.extending import register_jitable

    register_jitable(hermite)
    return njit(cache=True)(_moments)


def moments(x, w, exps, q, free_nodes, fixed, jac):
    return compiled_moments()(x, w, exps, q, free_nodes, fixed, jac)


class Deadline(Exception):
    pass


class System:
    def __init__(self, d, q, n, central, family, deadline=float("inf")):
        self.d = d
        self.q = q
        self.n = n
        self.central = central
        self.fixed = family == "equal_weights"
        self.signed = family == "minimal_pointcount_for_degree_n_NI"
        self.free = n // 2 if central else n
        self.orbits = self.free + (n % 2 if central else 0)
        self.mult = np.full(self.orbits, 2.0 if central else 1.0)
        if central and n % 2:
            self.mult[-1] = 1.0
        self.deadline = deadline
        self.cols = self.free * d + (0 if self.fixed else self.orbits)
        size = (sum(math.comb(d + k - 1, d - 1) for k in range(0, q + 1, 2))
                if central else math.comb(q + d, d)) - int(self.fixed)
        budget = memory_budget()
        if budget is not None and 12 * 8 * self.cols * size > budget:
            raise MemoryError("dense Hermite Jacobian exceeds half available memory")
        self.e = exponents(d, q, central, self.fixed)
        # For tiny degree-one/two systems the cost of loading or compiling
        # Numba machine code exceeds the complete fit. Use the same kernel
        # and arithmetic, uncompiled, only for this bounded workload.
        self.kernel = _moments if q <= 2 and n <= 8 else compiled_moments()

    def pack(self, x, w):
        return np.r_[x[:self.free].ravel(), [] if self.fixed else w]

    def unpack(self, z):
        x = z[:self.free * self.d].reshape(self.free, self.d)
        if self.orbits > self.free:
            x = np.vstack((x, np.zeros(self.d)))
        w = self.mult / self.n if self.fixed else z[self.free * self.d:]
        return x, w

    def evaluate(self, z, jac=False):
        if time.monotonic() > self.deadline:
            raise Deadline
        x, w = self.unpack(z)
        r, J = self.kernel(x, w, self.e, self.q, self.free, self.fixed, jac)
        return J if jac else r

    def expand(self, z):
        x, w = self.unpack(z)
        if not self.central:
            return x, w
        p = x[:self.free]
        v = w[:self.free] / 2
        xx = np.vstack((p, -p))
        ww = np.r_[v, v]
        if self.n % 2:
            xx = np.vstack((xx, np.zeros(self.d)))
            ww = np.r_[ww, w[-1]]
        return xx, ww

    def fit(self, x, w):
        z = self.pack(x, w)
        if len(self.e) == 0:
            return z, 0.0
        lo = np.full(self.cols, -np.inf)
        hi = np.full(self.cols, np.inf)
        if not self.fixed and not self.signed:
            lo[self.free * self.d:] = 0.0
        if self.signed:
            j = int(np.argmin(w))
            if w[j] < 0:
                hi[self.free * self.d + j] = 0.0
        best = [float("inf"), z.copy()]

        def residual(v):
            r = self.evaluate(v)
            norm = np.max(np.abs(r))
            if norm < best[0]:
                best[:] = [norm, v.copy()]
            return r

        try:
            least_squares(residual, z, jac=lambda v: self.evaluate(v, True),
                          bounds=(lo, hi), x_scale="jac", max_nfev=1000,
                          ftol=1e-14, xtol=1e-14, gtol=1e-14)
        except (Deadline, ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
        return best[1], best[0]


def start(system, rng, source=None, perturb=False):
    d, k, f = system.d, system.orbits, system.free
    if source is not None:
        x, w = (np.array(v, dtype=float, copy=True) for v in source)
        if system.central:
            # Convert antipodal partners to a common representative.
            flip = np.array([next((c < 0 for c in p if abs(c) > 1e-12), False) for p in x])
            x[flip] *= -1
            keep = []
            for p, mass in zip(x, w):
                hit = next((i for i, (q, _) in enumerate(keep) if np.linalg.norm(p-q) < 1e-10), None)
                if hit is None:
                    keep.append((p, mass))
                else:
                    keep[hit] = (keep[hit][0], keep[hit][1] + mass)
            x = np.array([p for p, _ in keep])
            w = np.array([v for _, v in keep])
        while len(w) > k:
            # Drop a light node into its nearest neighbor (centroid warm start).
            i = int(np.argmin(np.abs(w)))
            ds = np.linalg.norm(x - x[i], axis=1)
            ds[i] = np.inf
            j = int(np.argmin(ds))
            total = w[i] + w[j]
            if abs(total) > 1e-12:
                x[j] = (w[i] * x[i] + w[j] * x[j]) / total
            w[j] = total
            x = np.delete(x, i, 0)
            w = np.delete(w, i)
        while len(w) < k:
            i = int(np.argmax(np.abs(w)))
            w[i] *= 0.5
            w = np.r_[w, w[i]]
            x = np.vstack((x, x[i] + rng.normal(0, 0.15, d)))
        if perturb:
            x += rng.normal(0, 0.05, x.shape)
    else:
        x = rng.normal(0, 0.8, (k, d))
        w = system.mult / system.n
    if system.orbits > f:
        x[-1] = 0.0
    if not system.signed:
        w = np.maximum(w, 1e-10)
    elif not np.any(w < 0):
        w[int(rng.integers(len(w)))] *= -0.15
    if abs(w.sum()) < 1e-12:
        w = system.mult / system.n
    w /= w.sum()
    return x, w


def validated(domain, q, x, w, quality, family):
    W = w * atlas.VOL[domain]
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(W)):
        return None
    if np.min(np.abs(W)) == 0 or atlas.quality(W.min(), 1) != quality:
        return None
    if len(W) > 1 and cKDTree(x).query(x, k=2)[0][:, 1].min() <= 1e-10:
        return None
    if family == "equal_weights" and not np.all(W == W[0]):
        return None
    residual = atlas.moment_residual(domain, q, x, W)
    return residual if residual <= atlas.RES_TOL else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", choices=DOMAINS, required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--max-target", type=int, help="optional inclusive count cap for growth before first success")
    p.add_argument("--symmetry", choices=("auto", "none", "central"), default="auto")
    p.add_argument("--tries", type=int, default=5)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--from-rule", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if min(a.degree, a.target, a.tries, a.seconds) <= 0:
        p.error("positive degree, target, tries and seconds required")
    if a.max_target is not None and a.max_target < a.target:
        p.error("--max-target must be at least --target")
    domain, q, n = a.domain, a.degree, a.target
    d = DOMAINS[domain]
    quality, tag = FAMILIES[a.family]
    rng = np.random.default_rng(a.seed)
    deadline = time.monotonic() + a.seconds
    original = load_rule(a.from_rule) if a.from_rule else None
    if original and original["domain"] != domain:
        p.error("warm rule domain differs")
    source = (original["nodes"], np.array(original["weights"]) / atlas.VOL[domain]) if original else None
    command_args = ["python", "code/gaussian_search.py", "--domain", domain,
                    "--degree", str(q), "--target", str(n), "--tries", str(a.tries),
                    "--seconds", str(a.seconds), "--seed", str(a.seed),
                    "--family", a.family, "--symmetry", a.symmetry, "--out", "results"]
    if a.max_target is not None:
        command_args += ["--max-target", str(a.max_target)]
    if a.from_rule:
        try:
            source_path = a.from_rule.resolve().relative_to(ROOT)
        except ValueError:
            source_path = a.from_rule
        command_args += ["--from-rule", source_path.as_posix()]
    command = shlex.join(command_args)
    method = "Normalized orthonormal Hermite products, analytic Jacobian, free coordinates and joint moment fit."
    seed = a.seed
    if original:
        method += " Warm source: " + original.get("method", "")
        rep = original.get("reproduce", {})
        if rep.get("command"):
            command = rep["command"] + " && " + command
        if rep.get("seed") is not None:
            prior_seed = rep["seed"]
            seed = [*prior_seed, a.seed] if isinstance(prior_seed, list) else [prior_seed, a.seed]
    a.out.mkdir(parents=True, exist_ok=True)
    rank_floor = math.comb(q // 2 + d, d) + int(quality == "NI")
    cap = a.max_target or a.target
    n = max(n, rank_floor)
    have_fit = False
    while rank_floor <= n <= cap and time.monotonic() < deadline:
        found = False
        for t in range(a.tries):
            if time.monotonic() >= deadline:
                break
            central = a.symmetry == "central" or (a.symmetry == "auto" and q % 2 == 1 and t % 2 == 0)
            try:
                remaining_counts = 1 if have_fit else min(cap-n+1, 4)
                budget = (deadline-time.monotonic()) / max(1, (a.tries-t)*remaining_counts)
                sysm = System(d, q, n, central, a.family,
                              min(deadline, time.monotonic() + max(0.1, budget)))
                x, w = start(sysm, rng, source if t % 3 != 2 else None, t > 0)
                z, norm = sysm.fit(x, w)
                x, w = sysm.expand(z)
                residual = validated(domain, q, x, w, quality, a.family)
            except (MemoryError, ValueError, FloatingPointError) as err:
                print(f"{domain} {q} {tag} {n}: {err}", flush=True)
                continue
            print(f"{domain} {q} {tag} {n} central={central}: Hermite residual {norm:.3e}", flush=True)
            if residual is None or norm > 1e-11:
                continue
            rid = f"CA-{atlas.SYM[domain]}-{q:02d}-{n}-{quality}-{tag}"
            rec = dict(id=rid, family=a.family, domain=domain, dimension=d, degree=q,
                       points=n, quality=quality, origin="found", status="proposed",
                       author="Cubature Atlas numerical search", method=method,
                       reproduce=dict(script="code/gaussian_search.py", seed=seed, command=command),
                       nodes=x.tolist(), weights=(w * atlas.VOL[domain]).tolist())
            write_rule(a.out / (rid + ".json"), rec)
            print(f"Accepted {rid}: stock residual {residual:.3e}", flush=True)
            source = (x, w)
            found = True
            have_fit = True
            n -= 1
            break
        if not found:
            if have_fit:
                break
            n += 1
    if n < rank_floor:
        print(f"Reached moment-matrix rank lower bound {rank_floor}", flush=True)


if __name__ == "__main__":
    main()
