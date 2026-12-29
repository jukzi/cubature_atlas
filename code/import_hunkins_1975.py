"""Import of the two square rules of D. R. Hunkins (1975) into the family hunkins_1975.

D. R. Hunkins: Cubatures of precision 2k and 2k+1 for hyperrectangles. Math. Comp. 29 (1975) 1098-1104,
doi:10.1090/S0025-5718-1975-0388738-X.  Tables I and II print the nodes (to 5 and 6 decimals, computed in single
precision) of the rule of Theorem 3.2 for n = 2 and k = 3 (12 nodes, degree 7) and k = 5 (30 nodes, degree 11).
The printed digits do not satisfy the moment equations to working precision, so the rules are recomputed here from the
construction of the paper itself: the abscissae mu_i are the Gauss-Legendre nodes, the ordinates lambda_ij are the roots
of phi_0 phi_k(y) - phi_k(mu_i) phi_{k-1}(y) (phi_i the normalised Legendre polynomials), and the weights are
A_i B_ij with A_i = 1/sum_{l<=k} phi_l(mu_i)^2 and B_ij = 1/sum_{l<k} phi_l(lambda_ij)^2.  The result agrees with the printed
tables (lambda and B) to their printed digits, which this script checks.

    python code/import_hunkins_1975.py
"""
import os
import sys

import numpy as np
from numpy.polynomial import legendre as L

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_io import dumps_rule, pack_rule  # noqa: E402
from rule_paths import rule_destination  # noqa: E402

FAMILY = "hunkins_1975"
SOURCE = ("D. R. Hunkins: Cubatures of precision 2k and 2k+1 for hyperrectangles. Math. Comp. 29 (1975) 1098-1104, "
          "doi:10.1090/S0025-5718-1975-0388738-X, %s (the printed nodes have 5 to 6 decimals; recomputed to full precision from "
          "the construction of Theorem 3.2 and checked against the printed values). Retrieved 2026-12-29.")

# printed values of the first abscissa: (lambda_1j, B_1j) for mu_1 (largest Gauss node)
PRINTED = {
    3: [(0.905324, 0.326846), (0.212374, 0.966221), (-0.708838, 0.706934)],
    5: [(0.944096, 0.156115), (0.647156, 0.435729), (0.114424, 0.596903), (-0.471752, 0.537090), (-0.891065, 0.274168)],
}
TABLE = {3: "Table I", 5: "Table II"}


def phi(i, x):
    return np.sqrt((2 * i + 1) / 2.0) * L.legval(x, [0] * i + [1])


def build(k):
    mus = np.sort(L.leggauss(k + 1)[0])[::-1]
    rows = []
    for mu in mus:
        c = np.zeros(k + 1)
        c[k] += np.sqrt(0.5) * np.sqrt((2 * k + 1) / 2.0)
        c[k - 1] -= phi(k, mu) * np.sqrt((2 * (k - 1) + 1) / 2.0)
        lams = np.sort(L.legroots(c).real)[::-1]
        a = 1.0 / sum(phi(i, mu) ** 2 for i in range(k + 1))
        for lam in lams:
            b = 1.0 / sum(phi(i, lam) ** 2 for i in range(k))
            rows.append((float(mu), float(lam), float(a * b), float(b), float(lam)))
    return rows


def main():
    root = os.path.join(HERE, "..")
    for k in (3, 5):
        rows = build(k)
        first = sorted(rows[:k], key=lambda r: -r[1])
        for (lam, b), r in zip(sorted(PRINTED[k], key=lambda p: -p[0]), first):
            assert abs(lam - r[1]) < 1e-5 and abs(b - r[3]) < 5e-5, (k, lam, r)
        nodes = [[m, y, w] for m, y, w, b, l in rows]
        n = len(nodes)
        outside = any(abs(x) > 1 or abs(y) > 1 for x, y, w in nodes)
        quality = ("P" if all(w > 0 for x, y, w in nodes) else "N") + ("O" if outside else "I")
        degree = 2 * k + 1
        rid = "CA-C2-%02d-%d-%s-HK" % (degree, n, quality)
        rule = {"id": rid, "family": FAMILY, "domain": "square", "dimension": 2, "degree": degree, "points": n, "quality": quality,
                "origin": "literature", "method": "taken from the literature (construction of Theorem 3.2 recomputed to full precision; the printed table has 5 to 6 decimals), moment equations re-checked by the build",
                "author": "Hunkins", "source": SOURCE % TABLE[k], "status": "proven",
                "nodes": [[x, y] for x, y, w in nodes], "weights": [w for x, y, w in nodes]}
        d = str(rule_destination(os.path.join(root, "rules"), pack_rule(rule)))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, rid + ".json"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(dumps_rule(rule).rstrip("\n") + "\n")
        print(rid, n, "sum w =", sum(w for x, y, w in nodes))


if __name__ == "__main__":
    main()
