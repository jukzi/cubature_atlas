"""Remove low-weight nodes from a higher-degree tetrahedron density rule."""
import argparse
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.spatial.distance import pdist

import theoretical_weights as tw
from rule_io import load_rule, write_rule


def reduce_nodes(x, n):
    """Refit in positive hyperspherical angles and polish in the orthogonal basis."""
    while len(x) > 4:
        lam = np.column_stack((1-x.sum(1), x))
        for index in np.argsort(lam.prod(1))[:5]:
            p = np.delete(lam, index, axis=0)
            tail = np.cumsum(p[:, ::-1], axis=1)[:, ::-1]
            angles = np.arctan2(np.sqrt(tail[:, 1:]), np.sqrt(p[:, :-1]))
            fit, residual = tw.tetra_lm(angles.ravel(), n)
            if np.max(abs(residual)) > tw.TETRA_GATE:
                continue
            fit, residual = tw.tetra_polish(fit, n)
            trial = tw.tetra_pts(fit)[:, 1:]
            if np.max(abs(residual)) < 1e-13 and pdist(trial).min() > 1e-5:
                x = trial
                print(len(x), flush=True)
                break
        else:
            break
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    r = load_rule(args.source)
    if r["domain"] != "tetra" or r["family"] != "theoretical_weights" or r["degree"] < args.degree:
        parser.error("Expected a tetrahedron density rule of sufficient degree")
    x = reduce_nodes(np.asarray(r["nodes"]), args.degree)
    if len(x) >= r["points"]:
        parser.error("No reduction")
    rho = np.sqrt((1-x.sum(1))*x.prod(1))
    rid = f"CA-T3-{args.degree:02d}-{len(x)}-PI-TW"
    r["reproduce"]["command"] += " && OPENBLAS_NUM_THREADS=1 python " + shlex.join(sys.argv)
    r["reproduce"]["script"] = "code/tetra_density_reduce.py"
    r.update(id=rid, degree=args.degree, points=len(x), weights=(rho/rho.sum()/6).tolist(),
             nodes=x.tolist(), status="proposed", author="OpenAI Codex (AI-assisted)",
             method=f"Delete low-density nodes of {r['id']} and refit in sphere angles. " + r["method"])
    args.out.mkdir(exist_ok=True, parents=True)
    write_rule(args.out/(rid+".json"), r)


if __name__ == "__main__":
    main()
