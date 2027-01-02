"""Polish a free cone/cylinder candidate at fixed QR-selected coordinates."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import qr
from flint import arb, arb_mat, ctx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from volume_proof import moment_over_pi, basis


def polish(d):
    ctx.prec = 200
    exps = basis(d["degree"])
    N = len(d["nodes"])
    E = len(exps)
    a = [[arb(float(x)) for x in row] for row in d["nodes"]]
    target = []
    for e in exps:
        m = moment_over_pi(d["domain"], *e)
        target.append(arb(m.numerator) / m.denominator * arb.pi())

    def evaluate():
        f = [-x for x in target]
        J = [[arb(0)] * (4 * N) for _ in range(E)]
        for i, (*p, w) in enumerate(a):
            powers = [[arb(1)] for _ in range(3)]
            for k in range(3):
                for _ in range(d["degree"]):
                    powers[k].append(powers[k][-1] * p[k])
            for j, e in enumerate(exps):
                val = powers[0][e[0]] * powers[1][e[1]] * powers[2][e[2]]
                f[j] += w * val
                J[j][4 * i + 3] = val
                for k in range(3):
                    if e[k]:
                        g = e[k] * w * powers[k][e[k] - 1]
                        for l in range(3):
                            if l != k:
                                g *= powers[l][e[l]]
                        J[j][4 * i + k] = g
        return f, J

    for _ in range(4):
        f, J = evaluate()
        if _ == 0:
            j = np.array([[float(x.mid()) for x in row] for row in J])
            scale = np.max(np.abs(j), axis=0)
            scale[scale == 0] = 1
            _, _, piv = qr(j / scale, pivoting=True)
            free = sorted(map(int, piv[:E]))
        delta = arb_mat([[row[k].mid() for k in free] for row in J]).solve(
            arb_mat(E, 1, f), algorithm="approx"
        )
        for i, k in enumerate(free):
            a[k // 4][k % 4] = (a[k // 4][k % 4] - delta[i, 0]).mid()
    return [[float(x) for x in row] for row in a]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rule")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rule = json.loads(Path(args.rule).read_text())
    rule["nodes"] = polish(rule)
    rule["method"] = (
        "High-precision moment Newton polishing, QR-selected coordinates. "
        + rule["method"]
    )
    rule["reproduce"]["command"] += (
        " && python tools/refine_axial.py " + args.rule + " --out " + args.out
    )
    Path(args.out).write_text(json.dumps(rule, indent=1) + "\n")
