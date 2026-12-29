"""Import the invariant cubature rules for the torus surface (ring radius R = 2, tube radius 1, ratio R / a = 2) of the Omsk group.

Sources, all by I. M. Fedotova, M. I. Medvedeva, A. S. Katsunova (CC BY; printed with 4 digits, exact radicals for some entries):
  * Vestnik Rossijskih Universitetov. Matematika 29(146) (2024) 218-228, doi 10.20310/2686-9667-2024-29-146-218-228: degrees 5 (Table 2) and 7 (Table 5), r = 2.
  * Matematicheskie Struktury i Modelirovanie 2024 No. 2 (70), 29-41, doi 10.24147/2222-8772.2024.2.29-41: degree 11 with 112 nodes (Table 6), r = 2.
  * Matematicheskie Struktury i Modelirovanie 2025 No. 3 (75), 80-89, doi 10.24147/2222-8772.2025.3.80-89: degree 2 with 4 nodes (Table 2), r = 2.
The printed numbers only have 4 digits and cannot be proven, so every rule is re-solved: the orbit structure and the printed values are the
starting point of a Gauss-Newton iteration on the exact moment equations (the monomial basis of the torus, tools/torus_proof.py); free
unknowns are the angles of every orbit representative that do not lie on a mirror plane, and the weights. Positions on mirror planes are kept.
The weights printed there sum to 1; the atlas weights sum to the surface area 8 pi^2.

Usage: python code/import_torus_fedotova.py [--root REPO] [--degrees 2 5 7 11]
"""
import argparse
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import torus_proof as tp
from atlas_symmetry import rule_symmetry_key
from build_atlas import margin, moment_residual, quality
from rule_io import dumps_rule
from rule_paths import rule_destination

R = 2.0
AREA = 8.0 * math.pi ** 2
S2 = math.sqrt(2.0)

# orbit representatives (x, y, z) and printed weight (sum of weight * orbit size = 1), group "d2" = sign changes of x, y, z
D5 = [(0, 3, 0, -0.0420), (2.443, 1.7412, 0, 0.0654), (2.0270, 0, 0.9996, 0.0723), (0, 2.7395, 0.6731, 0.0808), (0, 1.1677, 0.5544, 0.0525)]
D7 = [(3, 0, 0, 0.01428), (0, 3, 0, -0.14690), (3 * S2 / 2, 3 * S2 / 2, 0, 18823 / 525312),
      (251 * S2 / 218, 251 * S2 / 218, 2 * math.sqrt(2698) / 109, 5031300332523 / 154446630950912),
      (2.7366, 0, 0.6762, 0.02974), (1.3464, 0, 0.7568, 0.03668), (0, 1.0050, 0.1003, 0.01902), (0, 1.7255, 0.9615, 0.02467),
      (0, 2.9602, 0.2791, 0.10520)]
# degree 11: group "d8" = rotations by 45 degrees, mirrors through the axis, z -> -z
D11 = [(1, 0, 0, 0.0058), (3 * math.sqrt(2 + S2) / 2, 3 * math.sqrt(2 - S2) / 2, 0, 0.0137), (2.3788, 0.9853, 0.8182, 0.0134),
       (1.1644, 0, 0.5494, 0.0066), (1.5893, 0, 0.9093, 0.0086), (2.1082, 0, 0.9941, 0.0110), (2.4484, 0, 0.8938, -0.0007),
       (2.8935, 0, 0.4489, 0.0136)]
# degree 2: four nodes without symmetry; the first node (2 + sqrt(3)/2, 0, 1/2) is kept
D2 = [(2 + math.sqrt(3) / 2, 0, 0.5, 0.2229), (-0.7112, -2.8794, -0.2587, 0.2308), (-0.1833, 1.4001, -0.8089, 0.3296),
      (-1.9111, 0.9369, 0.9917, 0.2197)]

CASES = {
    2: dict(family="fedotova_2025", tag="FD", start=D2, group="none", freeze=[(0, 1)], source="Fedotova, Medvedeva, Katsunova, Mat. Struct. Model. 2025 No. 3 (75) 80-89, doi 10.24147/2222-8772.2025.3.80-89, Table 2 (r = 2)"),
    5: dict(family="fedotova_2024", tag="FE", start=D5, group="d2", source="Fedotova, Medvedeva, Katsunova, Vestn. Ross. Univ. Mat. 29(146) (2024) 218-228, doi 10.20310/2686-9667-2024-29-146-218-228, Table 2 (r = 2)"),
    7: dict(family="fedotova_2024", tag="FE", start=D7, group="d2", source="Fedotova, Medvedeva, Katsunova, Vestn. Ross. Univ. Mat. 29(146) (2024) 218-228, doi 10.20310/2686-9667-2024-29-146-218-228, Table 5 (r = 2)"),
    11: dict(family="fedotova_2024", tag="FE", start=D11, group="d8", source="Fedotova, Medvedeva, Katsunova, Mat. Struct. Model. 2024 No. 2 (70) 29-41, doi 10.24147/2222-8772.2024.2.29-41, Table 6 (r = 2)"),
}


def to_angles(p):
    return math.atan2(p[1], p[0]), math.atan2(p[2], math.hypot(p[0], p[1]) - R)


def images(u, v, group):
    if group == "d2":
        us = [u, -u, math.pi - u, math.pi + u]
    elif group == "d8":
        us = [s * u + k * math.pi / 4 for s in (1, -1) for k in range(8)]
    else:
        us = [u]
    vs = [v, -v] if group != "none" else [v]
    pts = {}
    for uu in us:
        for vv in vs:
            p = ((R + math.cos(vv)) * math.cos(uu), (R + math.cos(vv)) * math.sin(uu), math.sin(vv))
            pts[tuple(round(c, 8) + 0.0 for c in p)] = p
    return list(pts.values())


def rule_from(reps, group):
    X, W = [], []
    for u, v, w in reps:
        for p in images(u, v, group):
            X.append(p)
            W.append(w)
    return np.array(X), np.array(W)


def frozen(a, group, kind):
    """Angles on a mirror plane (or at the 45 degree position of the printed exact radicals) stay as they are."""
    if kind == "v":
        return abs(math.sin(a)) < 0.02
    if group == "d8":
        return abs(math.sin(8 * a)) < 0.02
    if group == "d2":
        return abs(math.sin(2 * a)) < 0.02 or abs(math.sin(2 * a)) > 0.9999
    return False


def solve(degree):
    cfg = CASES[degree]
    group = cfg["group"]
    basis = tp.basis(degree)
    moments = np.array([float(tp.moment_over_pi2(*b)) * math.pi ** 2 for b in basis])
    scale = np.array([3.0 ** (a + b) for a, b, c in basis])
    reps = np.array([[*to_angles(s[:3]), s[3] * AREA] for s in cfg["start"]])
    free = np.ones(reps.shape, dtype=bool)
    for i in range(len(reps)):
        for k, kind in ((0, "u"), (1, "v")):
            if frozen(reps[i, k], group, kind):
                free[i, k] = False
                step = {"d8": math.pi / 8, "d2": math.pi / 4}.get(group, None) if kind == "u" else math.pi
                if step:
                    reps[i, k] = round(reps[i, k] / step) * step
    for i, k in cfg.get("freeze", []):
        free[i, k] = False

    def unpack(p):
        r = reps.copy()
        r[free] = p
        return r

    def res(p):
        X, W = rule_from(unpack(p), group)
        vals = np.array([np.sum(W * X[:, 0] ** a * X[:, 1] ** b * X[:, 2] ** c) for a, b, c in basis])
        return (vals - moments) / scale

    sol = least_squares(res, reps[free], xtol=1e-15, ftol=1e-15, gtol=1e-15, method="lm" if len(basis) >= free.sum() else "trf", max_nfev=5000)
    X, W = rule_from(unpack(sol.x), group)
    return X, W, float(np.abs(res(sol.x)).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--degrees", type=int, nargs="+", default=[2, 5, 7, 11])
    a = ap.parse_args()
    for degree in a.degrees:
        X, W, err = solve(degree)
        merr = moment_residual("torus", degree, X, W)
        q = quality(float(W.min()), margin("torus", X))
        if merr > 1e-11:
            raise SystemExit("degree %d: moment error %.2e" % (degree, merr))
        sym = rule_symmetry_key(dict(domain="torus", nodes=X, weights=W))
        count = len(W)
        rule = dict(id="CA-Q3-%02d-%d-%s-%s" % (degree, count, q, CASES[degree]["tag"]), family=CASES[degree]["family"], domain="torus", dimension=3, degree=degree,
                    points=count, quality=q, origin="literature", symmetry=sym, author="Fedotova, Medvedeva, Katsunova",
                    source=CASES[degree]["source"] + "; CC BY",
                    method="Orbit structure and the printed 4-digit values of the publication, refined by Gauss-Newton on the exact moment "
                           "equations (code/import_torus_fedotova.py); weights multiplied by the surface area 8 pi^2.",
                    nodes=[[float(v) for v in row] for row in X], weights=[float(w) for w in W])
        folder = rule_destination(a.root / "rules", rule)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (rule["id"] + ".json")).write_text(dumps_rule(rule), encoding="utf8")
        print(rule["id"], sym, "min weight %.4g" % W.min(), "residual %.2e (scaled %.2e)" % (merr, err))


if __name__ == "__main__":
    main()
