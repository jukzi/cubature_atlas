"""Import the efficient spherical designs on S^3 (R^4) of R. S. Womersley into the domain sphere3.

The point files of https://web.maths.unsw.edu.au/~rsw/Sphere/EffSphDes/S3SD.html (Womersley, Efficient Spherical Designs with Good
Geometric Properties, 2018, doi:10.1007/978-3-319-72456-0_57) hold one point per row (four Cartesian coordinates).  A spherical
t-design with N points is the equal weight rule with all weights 2 pi^2 / N (surface of S^3).  Imported are the antipodal designs sds<t>.<N> (t = 1..31) up to --max-degree (default 21; only degrees up to 15 have an interval proof); the general designs sdf<t>.<N> are not imported because the interval proof of the domain sphere3 needs antipodal pairs; the regular point sets sdr<t>.<N> are the polytope rules
already stored (family polytopes_s3_2010).  The files are numerical designs with moment errors of about 1e-9, so the coordinates are refined by Gauss-Newton steps (shift printed).

    python code/import_sphere3_womersley.py --sds DIR [--out rules]
"""
import argparse
from fractions import Fraction
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key  # noqa: E402
from build_atlas import moment_residual  # noqa: E402
from rule_io import dumps_rule  # noqa: E402
from rule_paths import new_literature_directory  # noqa: E402

AREA = 2.0 * math.pi ** 2
SOURCE = ("R. S. Womersley: Efficient Spherical Designs with Good Geometric Properties. In: Contemporary Computational Mathematics, Springer (2018) "
          "1243-1285, doi:10.1007/978-3-319-72456-0_57; point file %s of https://web.maths.unsw.edu.au/~rsw/Sphere/EffSphDes/S3SD.html "
          "(numerical %s spherical design on S^3, equal weights 2 pi^2/N).")


def exps(t):
    for a in range(t + 1):
        for b in range(t - a + 1):
            for c in range(t - a - b + 1):
                for e in range(t - a - b - c + 1):
                    yield a, b, c, e


def exact_moment(p):
    """Mean of x^p over S^3 (even exponents only)."""
    if any(x % 2 for x in p):
        return 0.0
    h = [x // 2 for x in p]
    num = Fraction(1)
    for k in h:
        num *= Fraction(math.comb(2 * k, k) * math.factorial(k), 4 ** k)
    return float(num / math.factorial(sum(h) + 1))


def refine(X, t, steps=4):
    """Antipodal designs (all points paired with their antipodes) are refined as pairs, keeping the pairing exact."""
    from scipy.spatial import cKDTree
    dist, match = cKDTree(X).query(-X, p=np.inf)
    if dist.max() < 1e-12 and all(match[match[i]] == i and match[i] != i for i in range(len(X))):
        half = X[[i for i in range(len(X)) if i < match[i]]]
        return refine_core(half, t, steps, True)
    return refine_core(X, t, steps, False)


def refine_core(X, t, steps, antipodal):
    """Minimum-norm Gauss-Newton on the point coordinates (equal weights fixed), points kept on the unit sphere.

    The published files hold a numerical design with moment errors of about 1e-9; the shift is the largest coordinate change."""
    ex = list(exps(t))
    target = np.array([exact_moment(p) for p in ex])
    X0 = X.copy()
    for _ in range(steps):
        H = X
        if antipodal:
            X = np.vstack([H, -H])
        P = [np.array([X[:, j] ** k for k in range(t + 1)]) for j in range(4)]
        res = np.empty(len(ex))
        G = np.zeros((len(ex), 4, len(X)))
        for r, p in enumerate(ex):
            f = [P[j][p[j]] for j in range(4)]
            res[r] = (f[0] * f[1] * f[2] * f[3]).mean() - target[r]
            for j in range(4):
                if p[j]:
                    g = [P[i][p[i]] if i != j else p[j] * P[j][p[j] - 1] for i in range(4)]
                    G[r, j] = g[0] * g[1] * g[2] * g[3] / len(X)
        radial = np.einsum("rjn,nj->rn", G, X)
        G = G - radial[:, None, :] * X.T[None, :, :]
        if antipodal:
            h = len(H)
            G = G[:, :, :h] - G[:, :, h:]
        J = G.reshape(len(ex), 4 * len(H))
        d = np.linalg.lstsq(J, -res, rcond=1e-12)[0].reshape(4, len(H)).T
        X = H + d
        X = X / np.linalg.norm(X, axis=1)[:, None]
    shift = float(np.abs(X - X0).max())
    if antipodal:
        X = np.vstack([X, -X])
    return X, shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf", default=None, help="unused: the general designs have no antipodal interval proof")
    ap.add_argument("--sds", required=True)
    ap.add_argument("--out", default=str(ROOT / "rules"))
    ap.add_argument("--max-degree", type=int, default=21)
    a = ap.parse_args()
    for directory, kind in ((a.sds, "antipodal"),):
        for path in sorted(Path(directory).glob("sd[fs]*")):
            m = re.fullmatch(r"sd[fs](\d{3})\.(\d{5})", path.name)
            if not m:
                continue
            degree, count = int(m.group(1)), int(m.group(2))
            if degree > a.max_degree:
                continue
            X = np.loadtxt(path)
            assert X.shape == (count, 4), path
            W = np.full(count, AREA / count)
            X, shift = refine(X, degree)
            res = moment_residual("sphere3", degree, X, W)
            print(path.name, "shift %.1e residual %.2e" % (shift, res), flush=True)
            assert res < 1e-12 and shift < 1e-4, (path.name, res)
            key = rule_symmetry_key(dict(domain="sphere3", nodes=X, weights=W))
            rid = "CA-S3-%02d-%d-PI-WOM" % (degree, count)
            rule = dict(id=rid, family="womersley_2018", domain="sphere3", dimension=4, degree=degree, points=count, quality="PI",
                        origin="literature", symmetry=key, author="R. S. Womersley", source=SOURCE % (path.name, kind),
                        method="Published point file refined by minimum-norm Gauss-Newton steps on the coordinates (the file is a design to about 1e-9); largest coordinate shift %.1e; equal weights 2 pi^2/N." % shift,
                        nodes=X.tolist(), weights=W.tolist())
            folder = new_literature_directory(a.out, "womersley_2018", "sphere3", key)
            Path(folder).mkdir(parents=True, exist_ok=True)
            (Path(folder) / (rid + ".json")).write_text(dumps_rule(rule), encoding="utf8")


if __name__ == "__main__":
    main()
