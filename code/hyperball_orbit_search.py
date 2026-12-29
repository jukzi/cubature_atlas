"""Fit prescribed B4 orbits using the invariant moments of a unit hyperball."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

from tesseract_search import templates, basis, expansion, orbit_moments_jac

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import write_rule
from verify_4d import radial_moment


def solve(degree, shapes, seed, starts):
    """Match normalized monomial moments, penalizing shells outside the ball."""
    cfg = [templates()[i] for i in shapes]
    powers = basis(degree)
    targets = np.array([float(radial_moment(tuple(map(int, a)), False)) for a in powers])
    scale = 1 / targets
    sizes = np.array([len(p) for _, _, _, p in cfg])
    patterns = np.zeros((len(cfg), max(sizes), 4), dtype=int)
    offsets = np.cumsum([0] + [k + 1 for _, k, _, _ in cfg])
    multiplicity = np.zeros((len(cfg), offsets[-1]))
    for i, (_, k, labels, perm) in enumerate(cfg):
        patterns[i, :sizes[i]] = perm
        for j in range(1, k + 1):
            multiplicity[i, offsets[i] + j] = labels.count(j)

    def evaluate(v):
        res, jac = orbit_moments_jac(powers, targets, scale, patterns, offsets, sizes, v)
        outside = multiplicity @ (v * v) - .9999
        penalty = 2 * multiplicity * v
        penalty[outside < 0] = 0
        return np.r_[res, np.maximum(outside, 0)], np.vstack((jac, penalty))

    rng = np.random.default_rng(seed)
    for trial in range(1, starts + 1):
        v = rng.uniform(.03, 1, offsets[-1])
        v[offsets[:-1]] = 1 / len(cfg)
        for i in range(len(cfg)):
            r = np.linalg.norm(v * np.sqrt(multiplicity[i]))
            if r:
                v[offsets[i] + 1:offsets[i + 1]] *= rng.uniform(.3, .99) / r
        fit = least_squares(lambda u: evaluate(u)[0], v, jac=lambda u: evaluate(u)[1],
                            bounds=(1e-7, 1), max_nfev=300, gtol=1e-14)
        if max(abs(fit.fun)) < 1e-13:
            x, w = expansion(cfg, fit.x)
            if np.min(pdist(x)) > 1e-6:
                return x, w * (np.pi ** 2 / 32), trial
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("shapes", help="Comma-separated indices in tesseract_search.templates()")
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    shapes = list(map(int, args.shapes.split(",")))
    if args.degree < 3 or args.degree % 2 == 0 or not all(0 <= i < len(templates()) for i in shapes):
        parser.error("Use an odd degree >= 3 and valid template indices")
    result = solve(args.degree, shapes, args.seed, args.starts)
    if result is None:
        print("No candidate found.")
        return
    x, w, trial = result
    key = f"CA-B4-{args.degree:02d}-{len(x)}-PI-MSYM"
    script = "code/hyperball_orbit_search.py"
    command = f"python {script} {args.degree} {args.shapes} --seed {args.seed} --starts {trial} --out results"
    rule = dict(id=key, domain="hyperball", family="minimal_fully_symmetric", dimension=4,
                degree=args.degree, points=len(x), quality="PI", origin="found",
                status="proposed", symmetry="full", nodes=x.tolist(), weights=w.tolist(),
                method="Fit positive orbit masses and invariant moments of the unit 4-ball.",
                reproduce=dict(script=script, command=command, seed=args.seed))
    args.out.mkdir(exist_ok=True, parents=True)
    write_rule(args.out / (key + ".json"), rule)
    print(key)


if __name__ == "__main__":
    main()
