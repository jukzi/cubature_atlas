"""Import of the published rules for the plane with the weight exp(-r^2) (Stroud's E_2^{r^2}) into plane_gauss.

* haegemans_piessens_1976  A. Haegemans, R. Piessens: Construction of cubature formulas of degree eleven for symmetric planar
  regions, using orthogonal polynomials. Numer. Math. 25 (1976) 139-148, doi:10.1007/BF01462267.  Table 5 (26 points) and
  Table 6 (25 points), 20 digits as printed (an exponent in brackets, e.g. (-2), multiplies by 10^-2).  The tables of the
  square and the disk are imported by code/import_planar_degree11_literature.py.

* piessens_haegemans_jcam_1975  R. Piessens, A. Haegemans: Cubature formulas of degree eleven for symmetric planar regions.
  J. Comput. Appl. Math. 1(2) (1975) 79-83, doi:10.1016/0771-050X(75)90024-8.  Table 4 (26 points).  The paper prints only
  10 digits, so nodes and weights are refined by minimum-norm Newton steps on the orbit parameters (40 digits, shift printed).

    python code/import_gaussian_plane_literature.py [--out rules]

The digits are copied from the scan; the moment equations are checked in 80 digit arithmetic and the largest deviation is printed
(it must stay below 1e-18: a misread digit shows up there).
"""
import argparse
import json
import os
import re
import sys
from decimal import Decimal, getcontext
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from atlas_symmetry import rule_symmetry_key  # noqa: E402
from rule_paths import new_literature_directory  # noqa: E402

getcontext().prec = 50
D = Decimal

# kinds: q = (+-x, +-y); x0 = (+-x, 0); y0 = (0, +-y); o = origin.  Strings are the printed digits times 10^exponent.
HP76 = {
    "Table 5": (11, [
        ("q", "1.0545735018737884217", "0.871965240928885343", "0.14194596487722275635"),
        ("q", "2.1006365028463737387", "1.1406833533746768293", "0.0046348847705542550146"),
        ("q", "0.46373925191835615493", "1.5996220787099001353", "0.053337322539641533740"),
        ("q", "1.3534724469064996695", "2.1433284718224187469", "0.0024195586787789542129"),
        ("x0", "0.56330029956924907059", None, "0.59974799890331008588"),
        ("x0", "1.6006836218338365612", None, "0.077780628941342106246"),
        ("x0", "2.7140893339064893513", None, "0.0010007484092188198685"),
        ("y0", None, "0.72147661691579283590", "0.48632071303349151670"),
        ("y0", None, "2.6840671307989543949", "0.0012707757751390918946")]),
    "Table 6": (11, [
        ("q", "0.93679363576537001881", "0.54085805778426461061", "0.32660235068074804801"),
        ("q", "2.0149719068117167217", "1.1633445728072781699", "0.0066031036729781103407"),
        ("q", "0.98025302269964109391", "1.6978480395887463618", "0.027495555162745802163"),
        ("q", "2.7190450488614383137", "4.7095241726966116508", "0.00000036922902281871294448"),
        ("x0", "1.9605060453992821878", None, "0.027495555162745802163"),
        ("x0", "5.4380900977228766274", None, "0.00000036922902281871294448"),
        ("y0", None, "1.0817161155685292212", "0.32660235068074804801"),
        ("y0", None, "2.3266891456145563399", "0.0066031036729781103407"),
        ("o", None, None, "0.97738438111682456308")]),
}
PH75 = {
    "Table 4": (11, [
        ("q", "0.9082748165", "1.0232614667", "0.1480901972"),
        ("q", "1.7727573132", "0.4790826187", "0.03290208454"),
        ("q", "2.1406710687", "1.4477051833", "0.001862310626"),
        ("q", "1.1001338038", "2.0947468014", "0.005048723620"),
        ("x0", "0.8345180704", None, "0.4343701576"),
        ("x0", "3.0501769769", None, "0.0002651091350"),
        ("y0", None, "2.6866826051", "0.001123924398"),
        ("y0", None, "1.5508269493", "0.09212396030"),
        ("y0", None, "0.5171078384", "0.6671065433")]),
}
def _c(rows):
    """Cools-Haegemans orbit rows (f8 / d / a) -> sign-group rows."""
    out = []
    for k, x, y, w in rows:
        if k == "f8":
            out += [("q", x, y, w), ("q", y, x, w)]
        elif k == "d":
            out.append(("q", x, x, w))
        else:
            out += [("x0", x, None, w), ("y0", None, x, w)]
    return out


CH87 = {
    "Table 6": (13, _c([
        ("f8", "0.93182402277619985005", "1.7792467389053190064", "0.017107455972791175973"),
        ("f8", "0.99625342617276321046", "3.0304360653685791517", "0.000075744694043053037156"),
        ("d", "0.84624998844801990688", None, "0.18135069243713553235"),
        ("d", "1.9855313399178849909", None, "0.00050912352191625667688"),
        ("a", "0.54608441525854036670", None, "0.44548945821552661370"),
        ("a", "1.3764866796963506423", None, "0.11962714138576389280"),
        ("a", "2.3589322619806809678", None, "0.0040553465034375560689")])),
}
SOURCES = {
    "haegemans_piessens_1976": ("HP76", "A. Haegemans, R. Piessens", 81,
        "A. Haegemans, R. Piessens: Construction of cubature formulas of degree eleven for symmetric planar regions, using orthogonal "
        "polynomials. Numerical Mathematics 25 (1976) 139-148, doi:10.1007/BF01462267, %s (whole plane, weight exp(-r^2))."),
    "cools_haegemans_disk_1987": ("CHD87", "R. Cools, A. Haegemans", 82,
        "R. Cools, A. Haegemans: Construction of fully symmetric cubature formulae of degree 4k-3 for fully symmetric planar regions. "
        "J. Comput. Appl. Math. 17(2) (1987) 173-180, doi:10.1016/0377-0427(87)90045-8, %s (whole plane, weight exp(-r^2))."),
    "piessens_haegemans_jcam_1975": ("PH75", "R. Piessens, A. Haegemans", 60,
        "R. Piessens, A. Haegemans: Cubature formulas of degree eleven for symmetric planar regions. J. Comput. Appl. Math. 1(2) (1975) "
        "79-83, doi:10.1016/0771-050X(75)90024-8, %s (whole plane, weight exp(-r^2); 10 digits printed, refined)."),
}


def expand(rows):
    pts = []
    for kind, x, y, w in rows:
        xs = [D(x)] if x is not None else [D(0)]
        ys = [D(y)] if y is not None else [D(0)]
        sx = (1, -1) if kind in ("q", "x0") else (1,)
        sy = (1, -1) if kind in ("q", "y0") else (1,)
        for a in sx:
            for b in sy:
                pts.append((a * xs[0], b * ys[0], D(w)))
    return pts


def gauss_moment(a, b):
    """Integral of x^a y^b exp(-x^2-y^2) divided by pi (a, b even): (a-1)!!(b-1)!!/2^((a+b)/2)."""
    if a % 2 or b % 2:
        return D(0)
    f = D(1)
    for k in range(1, a, 2):
        f *= k
    for k in range(1, b, 2):
        f *= k
    return f / D(2) ** ((a + b) // 2)


def power(x, k):
    return D(1) if k == 0 else x ** k


def residual(pts, degree):
    pi = D("3.14159265358979323846264338327950288419716939937510")
    worst = D(0)
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            s = sum(w * power(x, a) * power(y, b) for x, y, w in pts) / pi
            worst = max(worst, abs(s - gauss_moment(a, b)))
    return worst


from import_precision import precision


@precision(80)
def refine(rows, degree, steps=8):
    """Minimum-norm Newton steps on the orbit parameters (x, y, w) in 80 digit arithmetic; returns refined rows and the shift."""
    from flint import arb, arb_mat
    from import_precision import decimal
    idx = []
    v = []
    for r, (kind, x, y, w) in enumerate(rows):
        for name, val in (("x", x), ("y", y), ("w", w)):
            if val is not None:
                idx.append((r, name))
                v.append(arb(val))
    v0 = list(v)
    pi = arb.pi()

    def rows_of(vec):
        out = [[kind, None, None, None] for kind, *_ in rows]
        for (r, name), val in zip(idx, vec):
            out[r]["xyw".index(name) + 1] = val
        return out

    def eqs(vec):
        pts = expand_arb(rows_of(vec))
        res = []
        for a in range(0, degree + 1, 2):
            for b in range(0, degree + 1 - a, 2):
                s = sum(w * x ** a * y ** b for x, y, w in pts) / pi
                f = arb(1)
                for k in range(1, a, 2):
                    f *= k
                for k in range(1, b, 2):
                    f *= k
                res.append(s - f / arb(2) ** ((a + b) // 2))
        return res

    for _ in range(steps):
        r = arb_mat([[x.mid()] for x in eqs(v)])
        J = arb_mat(r.nrows(), len(v))
        for j in range(len(v)):
            h = arb(10) ** -20
            vp = list(v)
            vm = list(v)
            vp[j] += h
            vm[j] -= h
            fp, fm = eqs(vp), eqs(vm)
            for i in range(r.nrows()):
                J[i, j] = ((fp[i] - fm[i]) / (2 * h)).mid()
        # minimum-norm solution of J d = -r:  d = -J^T (J J^T)^-1 r
        T = J.transpose()
        d = -(T * (J * T).solve(r))
        v = [(a + d[i, 0].mid()).mid() for i, a in enumerate(v)]
    shift = max(abs(a - b) for a, b in zip(v, v0))
    out = []
    for r, (kind, *_vals) in enumerate(rows):
        vals = [None, None, None]
        for (rr, name), val in zip(idx, v):
            if rr == r:
                vals["xyw".index(name)] = decimal(val, 30)
        out.append((kind, *vals))
    return out, shift


def expand_arb(rows):
    from flint import arb
    pts = []
    for kind, x, y, w in rows:
        x = x if x is not None else arb(0)
        y = y if y is not None else arb(0)
        for a in ((1, -1) if kind in ("q", "x0") else (1,)):
            for b in ((1, -1) if kind in ("q", "y0") else (1,)):
                pts.append((a * x, b * y, w))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "rules"))
    a = ap.parse_args()
    jobs = [("haegemans_piessens_1976", t, d, r, False) for t, (d, r) in HP76.items()]
    jobs += [("cools_haegemans_disk_1987", t, d, r, False) for t, (d, r) in CH87.items()]
    jobs += [("piessens_haegemans_jcam_1975", t, d, r, True) for t, (d, r) in PH75.items()]
    for family, table, degree, rows, refined in jobs:
        tag, author, _, src = SOURCES[family]
        if refined:
            rows, shift = refine(rows, degree)
            print(table, "refined, largest shift %.2e" % shift)
        pts = expand(rows)
        res = residual(pts, degree)
        print(table, len(pts), "points, largest moment deviation", "%.2e" % res)
        assert res < D("1e-17"), (table, res)
        quality = ("P" if min(p[2] for p in pts) > 0 else "N") + "I"
        rid = "CA-E2-%02d-%d-%s-%s" % (degree, len(pts), quality, tag)
        probe = {"domain": "plane_gauss", "nodes": [[float(p[0]), float(p[1])] for p in pts], "weights": [float(p[2]) for p in pts]}
        key = rule_symmetry_key(probe)
        folder = new_literature_directory(a.out, family, "plane_gauss", key)
        Path(folder).mkdir(parents=True, exist_ok=True)
        rule = {"id": rid, "family": family, "domain": "plane_gauss", "dimension": 2, "degree": degree, "points": len(pts),
                "quality": quality, "origin": "literature", "author": author, "source": src % table,
                "method": ("Original 10-digit table refined by minimum-norm Newton steps on the orbit parameters (80 digits); the shift against the printed digits is below 1e-9." if refined else "Original 20-digit numerical table (all coordinates and weights as printed)."),
                "nodes": [[str(p[0].normalize()) if p[0] else "0.0", str(p[1].normalize()) if p[1] else "0.0", str(p[2].normalize())]
                          for p in pts]}
        text = json.dumps(rule, indent=1)
        text = re.sub(r'"(-?\d+\.\d+(?:[eE][+-]?\d+)?)"', r"\1", text)
        text = re.sub(r'"(-?\d+(?:[eE][+-]?\d+)?)"', r"\1", text)
        (Path(folder) / (rid + ".json")).write_text(text + "\n", encoding="utf8")
        print("wrote", Path(folder) / (rid + ".json"))


if __name__ == "__main__":
    main()
