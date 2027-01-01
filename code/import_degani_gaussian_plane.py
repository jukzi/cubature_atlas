"""Import of the plane rules for the weight exp(-r^2) of I. Degani and J. Schiff (degree 11, 13, 15, 17) into plane_gauss.

The web page https://u.math.biu.ac.il/~schiff/gc.html lists four rules (26, 35, 46 and 57 nodes) found by the method of commuting
extensions (I. Degani, J. Schiff, D. J. Tannor: Commuting extensions and cubature formulae, Numer. Math. 101 (2005) 479-500,
doi:10.1007/s00211-005-0628-z).  The page prints 14 digits and states that the rules need "a bit of final polishing" (moment error up
to 3e-12).  The nodes come in pairs +-(x, y) (plus the origin for degrees 13 and 17), so the printed digits are refined by
minimum-norm Newton steps on the pair parameters (x, y, w) in 80 digit arithmetic; the shift against the printed digits is
printed (about 1e-12).

    python code/import_degani_gaussian_plane.py --table tabs.json [--out rules]

tabs.json maps the degree to the rows [x, y, w] as printed (strings).  Fetch it with the --fetch option (downloads the page).
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

from flint import arb, arb_mat
from import_precision import precision, decimal, double_factorial

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from atlas_symmetry import rule_symmetry_key  # noqa: E402
from rule_paths import new_literature_directory  # noqa: E402

URL = "https://u.math.biu.ac.il/~schiff/gc.html"
FAMILY = "degani_schiff_tannor_2005"
TAG = "DST"
SOURCE = ("I. Degani, J. Schiff: Cubature nodes for Gaussian weight on the plane, %s (web page, Bar-Ilan University, https://u.math.biu.ac.il/~schiff/gc.html); "
          "method of commuting extensions, I. Degani, J. Schiff, D. J. Tannor, Numer. Math. 101 (2005) 479-500, doi:10.1007/s00211-005-0628-z "
          "(whole plane, weight exp(-r^2); 14 digits printed, refined).")


def fetch():
    html = urllib.request.urlopen(URL).read().decode("latin-1")
    parts = re.split(r"<h3>Table \d+: d=(\d+), N=(\d+)</h3>", html)
    out = {}
    for i in range(1, len(parts), 3):
        body = parts[i + 2].split("</table>")[0]
        out[int(parts[i])] = re.findall(r"<tr><td>\s*(-?[\d.]+)\s*<td>\s*(-?[\d.]+)\s*<td>\s*(-?[\d.]+)", body)
    return out


def pairs(rows):
    """Split the printed nodes into +-pairs and the origin; returns (pair rows, centre weight or None)."""
    pts = [(float(x), float(y), float(w), (x, y, w)) for x, y, w in rows]
    used = [False] * len(pts)
    prs = []
    centre = None
    for i, p in enumerate(pts):
        if used[i]:
            continue
        used[i] = True
        if abs(p[0]) < 1e-9 and abs(p[1]) < 1e-9:
            centre = p[3][2]
            continue
        rest = [k for k in range(len(pts)) if not used[k]]
        if not rest:
            return None, None
        j = min(rest, key=lambda k: (pts[k][0] + p[0]) ** 2 + (pts[k][1] + p[1]) ** 2)
        if (pts[j][0] + p[0]) ** 2 + (pts[j][1] + p[1]) ** 2 > 1e-16:
            return None, None
        used[j] = True
        prs.append(p[3])
    return prs, centre


@precision(80)
def refine(prs, centre, degree, steps=6, central=True):
    """Newton on the pair parameters (central=True) or on all nodes (central=False, prs = the printed rows)."""
    mult = 2 if central else 1
    v = []
    for x, y, w in prs:
        v += [arb(x), arb(y), arb(w)]
    if centre is not None:
        v.append(arb(centre))
    v0 = list(v)
    n = len(prs)
    ab = [(a, b) for a in range(degree + 1) for b in range(degree + 1 - a) if (not central or (a + b) % 2 == 0)]
    target = []
    for a, b in ab:
        if a % 2 or b % 2:
            target.append(arb(0))
            continue
        target.append(double_factorial(a - 1) * double_factorial(b - 1) / arb(2) ** ((a + b) // 2))

    def evaluate(vec):
        res = arb_mat(len(ab), 1)
        jac = arb_mat(len(ab), len(vec))
        for r, (a, b) in enumerate(ab):
            s = arb(0)
            for k in range(n):
                x, y, w = vec[3 * k], vec[3 * k + 1], vec[3 * k + 2]
                s += mult * w * x ** a * y ** b
                jac[r, 3 * k] = mult * w * a * x ** (a - 1) * y ** b if a else 0
                jac[r, 3 * k + 1] = mult * w * b * x ** a * y ** (b - 1) if b else 0
                jac[r, 3 * k + 2] = mult * x ** a * y ** b
            if centre is not None:
                cw = vec[3 * n]
                jac[r, 3 * n] = 1 if (a == 0 and b == 0) else 0
                s += cw if (a == 0 and b == 0) else 0
            res[r, 0] = s / arb.pi() - target[r]
            for c in range(len(vec)):
                jac[r, c] /= arb.pi()
        return res, jac

    for _ in range(steps):
        res, jac = evaluate(v)
        T = jac.transpose()
        d = -(T * (jac * T).solve(res))
        v = [(a + d[i, 0].mid()).mid() for i, a in enumerate(v)]
    res, _ = evaluate(v)
    shift = max(abs(a - b) for a, b in zip(v, v0))
    return v, shift, max(abs(x) for x in res.entries())


@precision(80)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", help="json file degree -> printed rows")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "rules"))
    a = ap.parse_args()
    tabs = json.load(open(a.table)) if a.table else fetch()
    for degree_s, rows in sorted(tabs.items(), key=lambda t: int(t[0])):
        degree = int(degree_s)
        prs, centre = pairs(rows)
        central = prs is not None
        if not central:
            prs, centre = rows, None
        v, shift, res = refine(prs, centre, degree, central=central)
        n = len(prs)
        print("degree", degree, len(rows), "nodes, shift %.2e, residual %.2e" % (shift, res))
        assert res < arb("1e-30") and shift < arb("1e-8")
        nodes = []
        for k in range(n):
            x, y, w = v[3 * k], v[3 * k + 1], v[3 * k + 2]
            nodes.append([decimal(x, 30), decimal(y, 30), decimal(w, 30)])
            if central:
                nodes.append([decimal(-x, 30), decimal(-y, 30), decimal(w, 30)])
        if centre is not None:
            nodes.append(["0.0", "0.0", decimal(v[3 * n], 30)])
        assert len(nodes) == len(rows)
        quality = "PI" if min(float(r[2]) for r in nodes) > 0 else "NI"
        rid = "CA-E2-%02d-%d-%s-%s" % (degree, len(nodes), quality, TAG)
        probe = {"domain": "plane_gauss", "nodes": [[float(r[0]), float(r[1])] for r in nodes], "weights": [float(r[2]) for r in nodes]}
        folder = new_literature_directory(a.out, FAMILY, "plane_gauss", rule_symmetry_key(probe))
        Path(folder).mkdir(parents=True, exist_ok=True)
        rule = {"id": rid, "family": FAMILY, "domain": "plane_gauss", "dimension": 2, "degree": degree, "points": len(nodes),
                "quality": quality, "origin": "literature", "author": "I. Degani, J. Schiff", "source": SOURCE % ("degree %d, N = %d" % (degree, len(nodes))),
                "method": "Original 14-digit table refined by minimum-norm Newton steps on the node parameters (80 digits); the shift against the printed digits is %s." % decimal(shift, 2),
                "nodes": nodes}
        text = json.dumps(rule, indent=1)
        text = re.sub(r'"(-?\d+\.\d+(?:[eE][+-]?\d+)?)"', r"\1", text)
        text = re.sub(r'"(-?\d+(?:[eE][+-]?\d+)?)"', r"\1", text)
        (Path(folder) / (rid + ".json")).write_text(text + "\n", encoding="utf8")
        print("wrote", Path(folder) / (rid + ".json"))


if __name__ == "__main__":
    main()
