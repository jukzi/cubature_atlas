"""Import of degree-11 (and degree-13) planar rules of Haegemans, Piessens and Cools into three literature families.

* haegemans_piessens_1976  A. Haegemans, R. Piessens: Construction of cubature formulas of degree eleven for symmetric planar
  regions, using orthogonal polynomials. Numer. Math. 25 (1976) 139-148, doi:10.1007/BF01462267.  Tables 1-4 (square 26 and 25
  points, disk 26 and 25 points), 20 digits.  Tables 5 and 6 (whole plane, weight exp(-r^2)) are not atlas domains.
* piessens_haegemans_jcam_1975  R. Piessens, A. Haegemans: Cubature formulas of degree eleven for symmetric planar regions.
  J. Comput. Appl. Math. 1(2) (1975) 79-83, doi:10.1016/0771-050X(75)90024-8.  Tables 1-3 (square 25 and 26 points, disk
  26 points).  The paper prints only 10 digits, which satisfy the moment equations to about 4e-10, so the nodes and weights are
  refined by a few Gauss-Newton steps on the orbit parameters (the shift is below 1e-9).  Tables 4 and 5 (whole plane) are not atlas domains.
* cools_haegemans_disk_1987  R. Cools, A. Haegemans: Construction of fully symmetric cubature formulae of degree 4k-3 for fully
  symmetric planar regions. J. Comput. Appl. Math. 17 (1987) 173-180, doi:10.1016/0377-0427(87)90045-8.  Table 5 (disk, degree 13,
  36 points, 20 digits).  Tables 6 and 7 (whole plane) are not atlas domains.

    python code/import_planar_degree11_literature.py
"""
import os
import sys
from math import gamma, hypot

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_io import dumps_rule, pack_rule  # noqa: E402
from rule_paths import rule_destination  # noqa: E402

# ---------------------------------------------------------------- printed tables
# kinds: q = four sign variants of (x, y); x0 = (+-x, 0); y0 = (0, +-y); o = origin;
#        dg = (+-x, +-x); ax = (+-x, 0), (0, +-x); gen = q-orbit of (x, y) and (y, x)
HP76 = {
    "Table 1": ("square", 11, [
        ("q", 0.74384640806531831796, 0.41030633340365954333, 0.23731766137682604398),
        ("q", 0.95938357767932242568, 0.73769935792483576349, 0.62525692537635166696e-1),
        ("q", 0.44649660326130471462, 0.80010669023116178086, 0.20834091593593751823),
        ("q", 0.80811998938185854539, 0.96368955276855042988, 0.51273627032500503165e-1),
        ("x0", 0.39111848667790855796, None, 0.37621539443252957200),
        ("x0", 0.66760510930977522089, None, -0.31287988669365580860e-1),
        ("x0", 0.94920522633206868690, None, 0.10577605926617642138),
        ("y0", None, 0.48006384519113892850, 0.34948224556185450944),
        ("y0", None, 0.97041901889174007543, 0.80898495643006613900e-1)]),
    "Table 2": ("square", 11, [
        ("q", 0.96223828506584819154, 0.43035868048018571868, 0.80983534059726465853e-1),
        ("q", 0.59484481520969733251, 0.59484481520969733251, 0.26422979467382826372),
        ("q", 0.88691172300697793111, 0.88691172300697793111, 0.81217087176247066617e-1),
        ("q", 0.43035868048018571868, 0.96223828506584819154, 0.80983534059726465853e-1),
        ("x0", 0.12959213863087408457, None, 1.5474057468114113203),
        ("x0", 0.77861102521189370619, None, 0.24075291012763968434),
        ("y0", None, 0.12959213863087408457, 1.5474057468114113203),
        ("y0", None, 0.77861102521189370619, 0.24075291012763968434),
        ("o", None, None, -5.1822904276343170667)]),
    "Table 3": ("disk", 11, [
        ("q", 0.51971730297458508235, 0.40994717778980319898, 0.16296349090155978412),
        ("q", 0.81303146829667011053, 0.45693313330657174165, 0.82515870418829229790e-1),
        ("q", 0.21032078351802222087, 0.69705740189589037414, 0.12704851214780870568),
        ("q", 0.48394682109598109586, 0.80835645673107781980, 0.73240033674853279614e-1),
        ("x0", 0.32905206664375694758, None, 0.20616315336607774377),
        ("x0", 0.75771227759767792646, None, 0.14338086416049617082),
        ("x0", 0.96482030925540806539, None, 0.48757566902329716619e-1),
        ("y0", None, 0.33072427428946319870, 0.21320750203461950881),
        ("y0", None, 0.94862666824663530602, 0.67751426045271480805e-1)]),
}
# Table 4 (disk, 25 points) has hexagonal symmetry; the nine printed rows are single orbit parts (x, y, w)
HP76_T4 = [
    (0.47387627909160081382, 0.27359259729611395721, 0.23452619863885009395),
    (0.79997061589579948603, 0.46186325043123054885, 0.95220342393753295809e-1),
    (0.43012069286085967408, 0.74499089342173703285, 0.14230397164896209663),
    (0.55779865871921467740, 0.96613561729545235970, 0.40365221679988593192e-2),
    (0.86024138572171934816, 0.0, 0.14230397164896209663),
    (1.1155973174384293548, 0.0, 0.40365221679988593192e-2),
    (0.0, 0.54718519459222791441, 0.23452619863885009395),
    (0.0, 0.92372650086246109771, 0.95220342393753295809e-1),
    (0.0, 0.0, 0.28507044449240716423)]

PH75 = {
    "Table 1": ("square", 11, [
        ("q", 0.9622382851, 0.4303586805, 0.08098353406), ("dg", 0.5948448152, None, 0.2642297947),
        ("dg", 0.8869117230, None, 0.08121708718), ("q", 0.4303586805, 0.9622382851, 0.08098353406),
        ("x0", 0.1295921386, None, 1.547405747), ("x0", 0.7786110252, None, 0.2407529101),
        ("y0", None, 0.1295921386, 1.547405747), ("y0", None, 0.7786110252, 0.2407529101),
        ("o", None, None, -5.182290428)]),
    "Table 2": ("square", 11, [
        ("q", 0.7979894169, 0.4424217259, 0.2096777549), ("q", 0.4147496674, 0.7472626425, 0.2354791816),
        ("q", 0.9627287366, 0.8049178125, 0.05239746178), ("q", 0.7411753059, 0.9610814604, 0.06088301393),
        ("x0", 0.9706872185, None, 0.08061339098), ("x0", 0.4741389284, None, 0.3497966130),
        ("y0", None, 0.3922975345, 0.3670664181), ("y0", None, 0.9468169607, 0.1101027008),
        ("y0", None, 0.7556248386, -0.02445394721)]),
    "Table 3": ("disk", 11, [
        ("q", 0.7700399234, 0.2077544664, 0.1124135813), ("q", 0.4332553445, 0.4967812243, 0.1741604140),
        ("q", 0.8042027006, 0.5047957527, 0.06356382332), ("q", 0.4487567036, 0.8138343334, 0.08475275483),
        ("x0", 0.9774742944, None, 0.04192925977), ("x0", 0.4222292895, None, 0.2108288631),
        ("y0", None, 0.2757676283, 0.2337746724), ("y0", None, 0.7248280903, 0.1582130408),
        ("y0", None, 0.9564095370, 0.05626934370)]),
}

CH87 = {
    "Table 5": ("disk", 13, [
        ("gen", 0.33576760082954354550, 0.93869458383510668309, 0.18199321926122896141e-1),
        ("gen", 0.37971701117007969684, 0.75204277680393794374, 0.95780705939433496639e-1),
        ("dg", 0.67735510602806963256, None, 0.43376583887154491274e-1),
        ("dg", 0.41267221676327888215, None, 0.15022833414000382130),
        ("ax", 0.28340283234884034026, None, 0.15623986983734141614),
        ("ax", 0.64900723057802385714, None, 0.13814591053486340382),
        ("ax", 0.92057547403625597841, None, 0.6944740926697239152e-1)]),
}


# ---------------------------------------------------------------- orbits, moments, refinement
def orbit(kind, x, y):
    if kind == "o":
        return [(0.0, 0.0)]
    if kind == "ax":
        return [(x, 0.0), (-x, 0.0), (0.0, x), (0.0, -x)]
    if kind == "dg":
        return [(a * x, b * x) for a in (1, -1) for b in (1, -1)]
    if kind == "gen":
        return [(a * u, b * v) for u, v in ((x, y), (y, x)) for a in (1, -1) for b in (1, -1)]
    if kind == "x0":
        return [(x, 0.0), (-x, 0.0)]
    if kind == "y0":
        return [(0.0, y), (0.0, -y)]
    return [(a * x, b * y) for a in (1, -1) for b in (1, -1)]  # q


def hex_orbit(x, y):
    if x == 0.0 and y == 0.0:
        return [(0.0, 0.0)]
    if y == 0.0:
        return [(x, 0.0), (-x, 0.0)]
    if x == 0.0:
        return [(0.0, y), (0.0, -y)]
    return [(a * x, b * y) for a in (1, -1) for b in (1, -1)]


def moment(dom, a, b):
    if a % 2 or b % 2:
        return 0.0
    if dom == "square":
        return 4.0 / ((a + 1) * (b + 1))
    return 2 * gamma((a + 1) / 2) * gamma((b + 1) / 2) / gamma((a + b + 2) / 2) / (a + b + 2)


def expand(orbs):
    P, W = [], []
    for kind, x, y, w in orbs:
        for p in orbit(kind, x, y):
            P.append(p)
            W.append(w)
    return np.array(P), np.array(W)


def residual(dom, orbs, deg):
    P, W = expand(orbs)
    return np.array([(W * P[:, 0] ** a * P[:, 1] ** b).sum() - moment(dom, a, b)
                     for a in range(0, deg + 1, 2) for b in range(0, deg + 1 - a, 2)])


def pack(orbs):
    v = []
    for kind, x, y, w in orbs:
        v.append(w)
        if kind in ("ax", "dg", "x0"):
            v.append(x)
        elif kind == "y0":
            v.append(y)
        elif kind in ("gen", "q"):
            v += [x, y]
    return np.array(v, float)


def unpack(v, orbs):
    out, i = [], 0
    for kind, x, y, w in orbs:
        w = v[i]
        i += 1
        if kind in ("ax", "dg", "x0"):
            x = v[i]
            i += 1
        elif kind == "y0":
            y = v[i]
            i += 1
        elif kind in ("gen", "q"):
            x, y = v[i], v[i + 1]
            i += 2
        out.append((kind, x, y, w))
    return out


def refine(dom, orbs, deg, steps=5):
    v = pack(orbs)
    for _ in range(steps):
        f = lambda u: residual(dom, unpack(u, orbs), deg)
        r = f(v)
        J = np.zeros((len(r), len(v)))
        for a in range(len(v)):
            h = 1e-7
            d = np.zeros(len(v))
            d[a] = h
            J[:, a] = (f(v + d) - f(v - d)) / (2 * h)
        v = v + np.linalg.lstsq(J, -r, rcond=None)[0]
    return unpack(v, orbs)


def hex_expand(rows):
    out = []
    for x, y, w in rows:
        out += [(px, py, w) for px, py in hex_orbit(x, y)]
    return out


# ---------------------------------------------------------------- writing
def write_rule(root, family, tag, author, source, method, dom, deg, pts):
    n = len(pts)
    inside = all(hypot(x, y) <= 1 + 1e-12 for x, y, w in pts) if dom == "disk" else \
        all(abs(x) <= 1 + 1e-12 and abs(y) <= 1 + 1e-12 for x, y, w in pts)
    quality = ("P" if all(w > 0 for x, y, w in pts) else "N") + ("I" if inside else "O")
    rid = "CA-%s-%02d-%d-%s-%s" % ("C2" if dom == "square" else "B2", deg, n, quality, tag)
    rule = {"id": rid, "family": family, "domain": dom, "dimension": 2, "degree": deg, "points": n, "quality": quality,
            "origin": "literature", "method": method, "author": author, "source": source, "status": "proven",
            "nodes": [[x, y] for x, y, w in pts], "weights": [w for x, y, w in pts]}
    d = str(rule_destination(os.path.join(root, "rules"), pack_rule(rule)))
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, rid + ".json")
    if os.path.exists(path):  # a second rule with the same id (e.g. table of a later duplicate)
        rid += "-a"
        rule["id"] = rid
        path = os.path.join(d, rid + ".json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_rule(rule).rstrip("\n") + "\n")
    print(rid, n, "sum w =", sum(w for x, y, w in pts))


def main():
    root = os.path.join(HERE, "..")
    S76 = ("A. Haegemans, R. Piessens: Construction of cubature formulas of degree eleven for symmetric planar regions, using "
           "orthogonal polynomials. Numer. Math. 25 (1976) 139-148, doi:10.1007/BF01462267, %s (20 digits as printed). "
           "Retrieved 2026-12-30.")
    M76 = "taken from the literature (digits as printed, symmetric points generated), moment equations re-checked by the build"
    for t, (dom, deg, rows) in HP76.items():
        P, W = expand(rows)
        assert np.abs(residual(dom, rows, deg)).max() < 1e-14, t
        write_rule(root, "haegemans_piessens_1976", "HP76", "Haegemans, Piessens", S76 % t, M76, dom, deg,
                   [(p[0], p[1], w) for p, w in zip(P, W)])
    pts = hex_expand(HP76_T4)
    write_rule(root, "haegemans_piessens_1976", "HP76", "Haegemans, Piessens", S76 % "Table 4", M76 +
               " (hexagonal symmetry, one point of each orbit printed per row)", "disk", 11, pts)

    S75 = ("R. Piessens, A. Haegemans: Cubature formulas of degree eleven for symmetric planar regions. J. Comput. Appl. Math. "
           "1(2) (1975) 79-83, doi:10.1016/0771-050X(75)90024-8, %s (10 digits printed, refined). Retrieved 2026-12-30.")
    M75 = ("taken from the literature; the paper prints only 10 digits, which satisfy the moment equations to about 4e-10, so "
           "nodes and weights were refined by Gauss-Newton steps on the orbit parameters (shift below 1e-9) and the moment "
           "equations re-checked by the build")
    for t, (dom, deg, rows) in PH75.items():
        orbs = refine(dom, rows, deg)
        assert np.abs(residual(dom, orbs, deg)).max() < 1e-14, t
        P, W = expand(orbs)
        write_rule(root, "piessens_haegemans_jcam_1975", "PH75", "Piessens, Haegemans", S75 % t, M75, dom, deg,
                   [(p[0], p[1], w) for p, w in zip(P, W)])

    S87 = ("R. Cools, A. Haegemans: Construction of fully symmetric cubature formulae of degree 4k-3 for fully symmetric planar "
           "regions. J. Comput. Appl. Math. 17 (1987) 173-180, doi:10.1016/0377-0427(87)90045-8, %s (20 digits as printed). "
           "Retrieved 2026-12-30.")
    for t, (dom, deg, rows) in CH87.items():
        assert np.abs(residual(dom, rows, deg)).max() < 1e-14, t
        P, W = expand(rows)
        write_rule(root, "cools_haegemans_disk_1987", "CHD87", "Cools, Haegemans", S87 % t, M76, dom, deg,
                   [(p[0], p[1], w) for p, w in zip(P, W)])


if __name__ == "__main__":
    main()
