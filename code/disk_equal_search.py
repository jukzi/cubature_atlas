"""Fit equal weights on the unit disk with cyclic symmetry and a spiral start."""
import argparse
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

from disk_search import rows_of, radial
from disk_moment_kernels import equal_rows,equal_rows_fast
from rule_io import write_rule


def fit(n, k, count):
    size = count//k
    rows = rows_of(n, k)[1:]
    _, m = np.array(rows).T[:, :, None]
    mask = m[:, 0] > 0

    def residual(p, jac=False):
        if equal_rows_fast is not None:
            return equal_rows(rows,p,jac)
        r, theta = np.split(p, 2)
        e = np.exp(1j*m*theta)
        R, D = np.array([radial(a, b, r, True) for a, b in rows]).transpose(1, 0, 2)
        Z = e*R
        F = np.hstack((D*e, 1j*m*Z)) if jac else Z.sum(1)
        return np.concatenate((F.real, F.imag[mask]))

    i = np.arange(size)+0.5
    p = np.r_[np.sqrt(i/size), 2*np.pi*i*0.61803398875/k]
    lower = np.r_[np.full(size, 1e-4), np.full(size, -np.inf)]
    upper = np.r_[np.full(size, 1-1e-7), np.full(size, np.inf)]
    result = least_squares(residual, p, jac=lambda p: residual(p, True),
                           bounds=(lower, upper), max_nfev=100, gtol=1e-14, xtol=1e-14)
    r, theta = np.split(result.x, 2)
    z = (r*np.exp(1j*(theta+2*np.pi*np.arange(k)[:, None]/k))).ravel()
    return np.c_[z.real, z.imag], max(abs(result.fun))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("counts", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.degree < 2 or min(args.counts) < 2:
        parser.error("use degree and counts of at least two")
    for count in args.counts:
        for k in (8, 6, 4, 2):
            if count % k or count < k:
                continue
            X, err = fit(args.degree, k, count)
            print(args.degree, count, k, err, flush=True)
            if err > 1e-12 or pdist(X).min() < 1e-5:
                continue
            rid = f"CA-B2-{args.degree:02}-{count}-PI-EQW"
            data = dict(id=rid, family="equal_weights", domain="disk", dimension=2,
                        degree=args.degree, points=count, quality="PI", origin="found",
                        author="OpenAI Codex (AI-assisted)", status="proposed",
                        method=f"C{k} spiral start, bounded least squares on Zernike moments with fixed equal weights.",
                        reproduce=dict(script="code/disk_equal_search.py", seed=None,
                                       command="OPENBLAS_NUM_THREADS=1 python "+shlex.join(sys.argv)),
                        nodes=X.tolist(), weights=[np.pi/count]*count)
            args.out.mkdir(parents=True, exist_ok=True)
            write_rule(str(args.out/(rid+".json")), data)
            return


if __name__ == "__main__":
    main()
