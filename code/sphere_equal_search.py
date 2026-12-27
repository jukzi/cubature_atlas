"""Equal-weight spherical designs by fixed-weight harmonic moment fitting."""
import argparse
import shlex
import sys
from pathlib import Path

import numpy as np

from sphere_free_search import Rule, angles, fibonacci_points
from rule_io import write_rule


class EqualRule(Rule):
    def jac(self, v):
        matrix = super().jac(v)
        matrix[:, :len(v)//3] = 0
        return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("counts", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--central", action="store_true")
    args = parser.parse_args()
    if args.degree < 1 or min(args.counts) < 1:
        parser.error("degree and counts must be positive")
    rule = EqualRule(args.degree, args.central)
    for count in args.counts:
        if args.central and count % 2:
            parser.error("antipodal designs require even point counts")
        size = count//2 if args.central else count
        theta, phi = angles(fibonacci_points(count)[:size])
        v = np.r_[np.full(size, 4*np.pi/count), theta, phi]
        v, F = rule.solve(v, max_nfev=70, tol=4e-15)
        print(args.degree, count, max(abs(F)), flush=True)
        if max(abs(F)) > 1e-13:
            continue
        X, w = rule.nodes(v)
        rid = f"CA-S2-{args.degree:02}-{count}-PI-EQW"
        data = dict(id=rid, family="equal_weights", domain="sphere", dimension=3,
                    points=count, degree=args.degree, quality="PI", origin="found",
                    author="OpenAI Codex (AI-assisted)", status="proposed",
                    method="Fixed equal weights, damped harmonic moment fitting from a Fibonacci spiral.",
                    reproduce=dict(script="code/sphere_equal_search.py", seed=None,
                                   command="OPENBLAS_NUM_THREADS=1 python "+shlex.join(sys.argv)),
                    nodes=X.tolist(), weights=w.tolist())
        args.out.mkdir(parents=True, exist_ok=True)
        write_rule(str(args.out/(rid+".json")), data)
        break


if __name__ == "__main__":
    main()
