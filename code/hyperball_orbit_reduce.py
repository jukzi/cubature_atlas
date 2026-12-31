"""Reduce a fully B4-symmetric rule of the 4-ball orbit by orbit.

python code/hyperball_orbit_reduce.py SOURCE.json --degree 15 --out results

The nodes are grouped into B4 orbits (template of tesseract_search), then the orbit with the
smallest mass is removed and the invariant moment equations are solved again (bounded
least squares, masses >= 0, orbits inside the ball); the removal is kept when the fit
converges.  The last result is written after every accepted removal.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln

from tesseract_search import templates, basis, expansion, orbit_moments_jac

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import load_rule, write_rule
from verify_4d import radial_moment

TEMPLATES = templates()
BY_PATTERN = {t[2]: i for i, t in enumerate(TEMPLATES)}


def orbits_of(nodes, weights, tol=1e-9):
    """List of (template index, parameter vector [mass, values by label]) from a symmetric rule."""
    seen = {}
    for x, w in zip(nodes, weights):
        a = np.sort(np.abs(x))[::-1]
        key = tuple(np.round(a, 8))
        seen.setdefault(key, [a, 0.0, 0])
        seen[key][1] += w
        seen[key][2] += 1
    out = []
    for a, wsum, count in seen.values():
        vals = []
        for v in a:
            if v < tol:
                continue
            for g in vals:
                if abs(g[0] - v) < 1e-7:
                    g[1] += 1
                    break
            else:
                vals.append([v, 1])
        vals.sort(key=lambda g: -g[1])
        label = {}
        t = [0] * (4 - sum(g[1] for g in vals))
        for j, (v, m) in enumerate(vals, start=1):
            t += [j] * m
        t = tuple(sorted(t))
        index = BY_PATTERN.get(t)
        if index is None:
            raise ValueError("no template for %s" % (t,))
        out.append((index, [wsum] + [g[0] for g in vals], count))
    return out


class Fit:
    def __init__(self, degree, protect=False, boundary=False):
        self.protect = protect
        self.boundary = boundary
        self.powers = basis(degree)
        self.targets = np.array([float(radial_moment(tuple(map(int, a)), False)) for a in self.powers])
        self.scale = 1 / self.targets

    def solve(self, cfg_idx, v0, nfev=60, fixed=None, frozen=None):
        cfg = [TEMPLATES[i] for i in cfg_idx]
        sizes = np.array([len(p) for _, _, _, p in cfg])
        patterns = np.zeros((len(cfg), max(sizes), 4), dtype=int)
        offsets = np.cumsum([0] + [k + 1 for _, k, _, _ in cfg])
        multiplicity = np.zeros((len(cfg), offsets[-1]))
        for i, (_, k, labels, perm) in enumerate(cfg):
            patterns[i, :sizes[i]] = perm
            for j in range(1, k + 1):
                multiplicity[i, offsets[i] + j] = labels.count(j)

        limit = np.full(len(cfg), .9999)
        bidx = []
        if self.boundary:
            rad0 = multiplicity @ (v0 * v0)
            bidx = [i for i in range(len(cfg)) if rad0[i] > 1 - 1e-8]
            s3 = np.array([np.exp(sum(gammaln((a + 1) / 2) for a in e) - gammaln((sum(e) + 4) / 2)) / np.pi ** 2 for e in self.powers])

        def boundary_rows(v):
            """Radius 1 of the boundary orbits and S3 moments of the boundary shell (positive rule of degree n)."""
            norm = np.zeros(len(bidx))
            avg = np.zeros((len(self.powers), len(bidx)))
            for c, i in enumerate(bidx):
                o = offsets[i]
                coords = np.r_[0.0, v[o + 1:offsets[i + 1]]][patterns[i, :sizes[i]]]
                avg[:, c] = np.mean(np.prod(coords[:, None, :] ** self.powers[None], axis=2), axis=0)
                norm[c] = v[o]
            rows = (avg - s3[:, None]) @ norm / (norm.sum() * s3)
            return rows

        if self.protect:
            rad = multiplicity @ (v0 * v0)
            frozen = np.zeros(len(v0), dtype=bool)
            for i in range(len(cfg)):
                if rad[i] > 1 - 1e-8:
                    limit[i] = 1 + 1e-9
                    frozen[offsets[i]:offsets[i + 1]] = True

        def evaluate(v):
            res, jac = orbit_moments_jac(self.powers, self.targets, self.scale, patterns, offsets, sizes, v)
            outside = multiplicity @ (v * v) - limit
            penalty = 2 * multiplicity * v
            penalty[outside < 0] = 0
            if not bidx:
                return np.r_[res, np.maximum(outside, 0)], np.vstack((jac, penalty))
            for i in bidx:
                outside[i] = multiplicity[i] @ (v * v) - 1
                penalty[i] = 2 * multiplicity[i] * v
            keep = np.zeros(len(cfg), dtype=bool)
            keep[bidx] = True
            out_rows = np.where(keep, outside, np.maximum(outside, 0))
            pen = penalty.copy()
            pen[(outside < 0) & ~keep] = 0
            b0 = boundary_rows(v)
            cols = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in bidx])
            jb = np.zeros((len(b0), len(v)))
            for c in cols:
                w = v.copy()
                h = 1e-7 * max(abs(v[c]), 1e-3)
                w[c] += h
                jb[:, c] = (boundary_rows(w) - b0) / h
            return np.r_[res, out_rows, b0], np.vstack((jac, pen, jb))

        # Levenberg-Marquardt with minimum-norm steps in relative coordinates; keeps v positive.
        v = np.clip(v0, 1e-9, None)
        if fixed is not None:
            v[fixed[0]] = fixed[1]
        lam = 1e-6
        res, jac = evaluate(v)
        cost = np.linalg.norm(res)
        for it in range(nfev):
            if cost < 1e-14:
                break
            jr = jac * v
            if frozen is not None:
                jr[:, frozen] = 0
            if fixed is not None:
                jr[:, fixed[0]] = 0
            while True:
                m = jr @ jr.T + lam * np.eye(len(res))
                step = -jr.T @ np.linalg.solve(m, res)
                step = np.clip(step, -0.5, 1.0)
                trial = v * (1 + step)
                r2, j2 = evaluate(trial)
                c2 = np.linalg.norm(r2)
                if c2 < cost:
                    v, res, jac, cost = trial, r2, j2, c2
                    lam = max(lam / 5, 1e-14)
                    break
                lam *= 8
                if lam > 1e8:
                    break
            if lam > 1e8:
                break

        class fit:
            fun = res
            x = v
        return fit, cfg


def pack(orbs):
    idx = [o[0] for o in orbs]
    v = np.concatenate([np.array(o[1], dtype=float) for o in orbs])
    return idx, v


def split(idx, v):
    out = []
    p = 0
    for i in idx:
        k = TEMPLATES[i][1]
        out.append((i, list(v[p:p + k + 1])))
        p += k + 1
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protect", action="store_true", help="keep the orbits on the unit sphere fixed (boundary collocation)")
    parser.add_argument("--boundary", action="store_true", help="boundary collocation with free boundary orbits (S3 moment rows)")
    parser.add_argument("--nfev", type=int, default=80)
    parser.add_argument("--seconds", type=float, default=3000)
    parser.add_argument("--tries", type=int, default=6, help="orbits tried per step")
    parser.add_argument("--merge", type=int, default=20, help="closest orbit pairs tried for merging")
    parser.add_argument("--fade", type=int, default=8, help="orbits tried with mass fading when direct removal fails")
    args = parser.parse_args()
    rule = load_rule(args.source)
    orbs = orbits_of(np.array(rule["nodes"]), np.array(rule["weights"]))
    total = sum(o[1][0] for o in orbs)
    orbs = [(o[0], [o[1][0] / total] + o[1][1:]) for o in orbs]
    fitter = Fit(args.degree, args.protect, args.boundary)
    idx, v = pack(orbs)
    deadline = time.time() + args.seconds
    args.out.mkdir(exist_ok=True, parents=True)
    while time.time() < deadline:
        cur = split(idx, v)
        masses = np.array([o[1][0] for o in cur])
        if args.protect:
            inner = [k for k, o in enumerate(cur) if (np.array(o[1][1:]) ** 2 * np.array([TEMPLATES[o[0]][2].count(j + 1) for j in range(len(o[1]) - 1)])).sum() < 1 - 1e-8]
        else:
            inner = list(range(len(cur)))
        order = np.array([k for k in np.argsort(masses) if k in inner])[:args.tries]
        accepted = False
        for j in order:
            sub = cur[:j] + cur[j + 1:]
            sidx, sv = pack(sub)
            fit, cfg = fitter.solve(sidx, sv, args.nfev)
            if np.max(np.abs(fit.fun)) < 1e-13:
                idx, v = sidx, fit.x
                accepted = True
                break
        if not accepted:
            # merge the closest pair of orbits of the same template (mass-weighted mean)
            pairs = []
            for a in range(len(cur)):
                for b in range(a + 1, len(cur)):
                    if cur[a][0] != cur[b][0] or a not in inner or b not in inner:
                        continue
                    pa, pb = np.array(cur[a][1][1:]), np.array(cur[b][1][1:])
                    pairs.append((np.linalg.norm(pa - pb), a, b))
            pairs.sort()
            for _, a, b in pairs[:args.merge]:
                ma, mb = cur[a][1][0], cur[b][1][0]
                pm = (np.array(cur[a][1][1:]) * ma + np.array(cur[b][1][1:]) * mb) / (ma + mb)
                new_orb = (cur[a][0], [ma + mb] + list(pm))
                sub = [o for k, o in enumerate(cur) if k not in (a, b)] + [new_orb]
                sidx, sv = pack(sub)
                fit, cfg = fitter.solve(sidx, sv, args.nfev)
                if np.max(np.abs(fit.fun)) < 1e-13:
                    idx, v = sidx, fit.x
                    accepted = True
                    break
        if not accepted:
            for j in order[:args.fade]:
                # fade the mass of orbit j to zero in steps, then drop the orbit
                pos = sum(TEMPLATES[i][1] + 1 for i in idx[:j])
                w = v.copy()
                m0 = w[pos]
                ok = True
                for s in (.6, .35, .18, .08, .03, .01):
                    fit, cfg = fitter.solve(idx, w, args.nfev, fixed=(pos, m0 * s))
                    if np.max(np.abs(fit.fun)) >= 1e-13:
                        ok = False
                        break
                    w = fit.x
                if ok:
                    sub = split(idx, w)
                    sub = sub[:j] + sub[j + 1:]
                    sidx, sv = pack(sub)
                    fit, cfg = fitter.solve(sidx, sv, args.nfev)
                    if np.max(np.abs(fit.fun)) < 1e-13:
                        idx, v = sidx, fit.x
                        accepted = True
                        break
        x, w = expansion([TEMPLATES[i] for i in idx], v)
        print(len(x), len(idx), "accepted" if accepted else "stuck", flush=True)
        if accepted:
            w = w * (np.pi ** 2 / 32)
            suffix = "SBP" if (args.protect or args.boundary) else "MSYM"
            key = f"CA-B4-{args.degree:02d}-{len(x)}-PI-{suffix}"
            command = f"python code/hyperball_orbit_reduce.py {args.source.name} --degree {args.degree}{' --protect' if args.protect else ''}{' --boundary' if args.boundary else ''} --out results"
            r = dict(id=key, domain="hyperball", family="boundary_collocated" if (args.protect or args.boundary) else "minimal_fully_symmetric", dimension=4,
                     degree=args.degree, points=len(x), quality="PI", origin="found", status="proposed",
                     symmetry="full", nodes=x.tolist(), weights=w.tolist(),
                     method="Orbit-by-orbit reduction of a fully symmetric product rule: smallest-mass orbit removed, positive orbit masses and invariant moments refitted.",
                     reproduce=dict(script="code/hyperball_orbit_reduce.py", command=command, seed=None))
            write_rule(args.out / (key + ".json"), r)
        else:
            break


if __name__ == "__main__":
    main()
