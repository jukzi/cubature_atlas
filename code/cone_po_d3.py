"""Find a positive 14-node cone rule via D3 invariant moments."""

import argparse
import sys
import numpy as np, math, time, json, itertools
from scipy.optimize import least_squares
from scipy.special import eval_jacobi
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("rule")
parser.add_argument("--out", required=True)
parser.add_argument("--seed", type=int, default=20261230)
args = parser.parse_args()
rng = np.random.default_rng(args.seed)
stop = time.monotonic() + 80
best = 1e9
modes = [
    (m, j, c)
    for m in (0, 3)
    for j in range((5 - m) // 2 + 1)
    for c in range(5 - m - 2 * j + 1)
]
print(modes, len(modes), flush=True)
for i in range(500):
    if time.monotonic() > stop:
        break
    signs = np.array(list(itertools.product([-1, 1], repeat=4))[i % 16])

    def ev(p):
        r = np.r_[p[:4], 0, 0]
        z = p[4:10]
        w = p[10:16]
        M = []
        for m, j, c in modes:
            # polynomial even if z outside; avoid z=0 with lower bound
            q = (
                r**m
                * z ** (2 * j)
                * eval_jacobi(j, 0, m, 2 * r**2 / z**2 - 1)
                * eval_jacobi(c, 0, 2 * m + 4 * j + 2, 2 * z - 1)
            )
            if m:
                q[:4] *= signs
            M.append(q @ w - (1 if m == j == c == 0 else 0))
        return np.array(M)

    p = np.r_[
        rng.uniform(0.1, 0.9, 4), rng.uniform(0.05, 1.15, 6), rng.uniform(0.05, 0.4, 6)
    ]
    p[10:] /= sum(p[10:])
    s = least_squares(
        ev,
        p,
        bounds=(np.r_[[1e-5] * 10, [1e-9] * 6], np.r_[[2] * 10, [2] * 6]),
        max_nfev=250,
        gtol=1e-13,
        ftol=1e-13,
        xtol=1e-13,
    )
    norm = np.linalg.norm(s.fun)
    if norm < best:
        best = norm
        print(i, best, flush=True)
    if norm < 1e-11:
        p = s.x
        r = np.r_[p[:4], 0, 0]
        z = p[4:10]
        w = p[10:] * math.pi / 3
        a = []
        for j in range(6):
            for k in range(3 if j < 4 else 1):
                t = 2 * math.pi * k / 3 + (math.pi / 3 if j < 4 and signs[j] < 0 else 0)
                a.append(
                    [
                        r[j] * math.cos(t),
                        r[j] * math.sin(t),
                        z[j],
                        w[j] / (3 if j < 4 else 1),
                    ]
                )
        if min(np.minimum(z - r, 1 - z)) >= -1e-9:
            continue
        d = json.loads(Path(args.rule).read_text())
        d["nodes"] = a
        d["method"] = "D3 orbit fit, invariant collapsed Jacobi basis. " + d["method"]
        d["reproduce"]["command"] += (
            " && python code/cone_po_d3.py "
            + args.rule
            + " --out "
            + args.out
            + " --seed "
            + str(args.seed)
        )
        Path(args.out).write_text(json.dumps(d, indent=1) + "\n")
        print("FOUND", norm, flush=True)
        break
