"""Import of the new disk rules of Cools and Kim (2000) into the family cools_kim_2000.

R. Cools, K. Kim: A survey of known and new cubature formulas for the unit disk. Korean J. Comput. Appl. Math. 7(3) (2000)
477-485, doi:10.1007/BF03012263.  Tables 2-4 give one generator (weight, x, y, type) per orbit of the symmetry group of the
square: type I is the origin, II is (x, 0) with 4 points, III is (x, x) with 4 points and IV is (x, y) with 8 points.
The rules have degree 17 (57 points), 19 (69 points) and 21 (88 points); the digits are those printed (17 places).

    python code/import_cools_kim_2000.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_paths import rule_destination  # noqa: E402
from rule_io import dumps_rule, pack_rule  # noqa: E402

FAMILY = "cools_kim_2000"
SOURCE = ("R. Cools, K. Kim: A survey of known and new cubature formulas for the unit disk. Korean J. Comput. Appl. Math. 7(3) "
          "(2000) 477-485, doi:10.1007/BF03012263, %s (digits as printed; the orbits are generated). Retrieved 2026-12-29.")

# rows "weight x y type"
TABLES = {
    ("Table 2", 17, 57): """0.11498334179998566 0.0 0.0 I
0.042666281539386779 0.88696766316393713 0.0 II
0.087938325357145539 0.42463390374323367 0.0 II
0.076206570461793249 0.69446902308083445 0.0 II
0.019156522218855521 0.68785354082699271 0.68785354082699271 III
0.062085722273139239 0.59664767781455707 0.59664767781455707 III
0.095664962820418119 0.23562252091530831 0.23562252091530831 III
0.085162533604288747 0.31294754888343992 0.54894025523701459 IV
0.020201237989565462 0.96121228504617867 0.17385745088683603 IV
0.056834571713156972 0.30538732225214729 0.79035487531148609 IV
0.024268628331345539 0.84937290409632805 0.46270056598293749 IV""",
    ("Table 3", 19, 69): """0.092826182741729107 0.0 0.0 I
0.061210649714171629 0.79836610957931832 0.0 II
0.084701305074092631 0.30042292336770777 0.0 II
0.0064918529741922661 0.99615333438631671 0.0 II
0.014104347317113714 0.69583191637449732 0.69583191637449732 III
0.077590938349196292 0.28670391168237706 0.28670391168237706 III
0.046841922848831439 0.61667878163587778 0.61667878163587778 III
0.071523458803010660 0.47214212637530880 0.47214212637530880 III
0.077267777905420501 0.56686082157858617 0.15587783378762243 IV
0.034350583657896668 0.92555127310854838 0.17347695471172525 IV
0.028368949384516057 0.83822144355055265 0.46025996563724600 IV
0.0018669074320751099 0.96670876580048578 0.33737925901740466 IV
0.058009352935795362 0.73773390012389973 0.32685240870845720 IV""",
    ("Table 4", 21, 88): """0.064712088156233115 0.18089963670914432 0.0 II
0.012203257346077736 0.98391537714755427 0.0 II
4.6214466764876138e-5 0.77364389614737803 0.77364389614737803 III
0.020941123674084990 0.67975937134823609 0.67975937134823609 III
0.044321766954122515 0.59230560995561076 0.59230560995561076 III
0.052715691149269700 0.41774444740353380 0.41774444740353380 III
0.028690025849304919 0.89789289495208579 0.13375169526590821 IV
0.013819709344648730 0.93927352486965313 0.27985732696474981 IV
0.037034888202855274 0.79099671385625722 0.39385576573951899 IV
0.047520136607474831 0.56605481445792489 0.10885005806786229 IV
0.014296165120136605 0.83180776464845906 0.51224072541565606 IV
0.042923763669888949 0.76010583069266321 0.12830595415488073 IV
0.047444099811669938 0.62209339812108792 0.34691040719842391 IV
0.063500222219468438 0.36200059276768541 0.16676191877222966 IV""",
}


def orbit(kind, x, y):
    if kind == "I":
        return [(0.0, 0.0)]
    if kind == "II":
        return [(x, 0.0), (-x, 0.0), (0.0, x), (0.0, -x)]
    if kind == "III":
        return [(sx * x, sy * x) for sx in (1, -1) for sy in (1, -1)]
    return [(sx * a, sy * b) for a, b in ((x, y), (y, x)) for sx in (1, -1) for sy in (1, -1)]


def main():
    root = os.path.join(HERE, "..")
    for (name, degree, n), text in TABLES.items():
        nodes = []
        for line in text.splitlines():
            w, x, y, kind = line.split()
            for px, py in orbit(kind, float(x), float(y)):
                nodes.append([px + 0.0, py + 0.0, float(w)])
        assert len(nodes) == n, (name, len(nodes))
        outside = any(x * x + y * y > 1 for x, y, w in nodes)
        quality = ("P" if all(w > 0 for x, y, w in nodes) else "N") + ("O" if outside else "I")
        rid = "CA-B2-%02d-%d-%s-CK" % (degree, n, quality)
        rule = {"id": rid, "family": FAMILY, "domain": "disk", "dimension": 2, "degree": degree, "points": n, "quality": quality,
                "origin": "literature", "method": "taken from the literature (17 digits as printed, symmetric orbits generated), moment equations re-checked by the build",
                "author": "Cools, Kim", "source": SOURCE % name, "status": "proven",
                "nodes": [[x, y] for x, y, w in nodes], "weights": [w for x, y, w in nodes]}
        outdir = str(rule_destination(os.path.join(root, "rules"), pack_rule(rule)))
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, rid + ".json"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(dumps_rule(rule).rstrip("\n") + "\n")
        print(rid, n, "sum w =", sum(w for x, y, w in nodes))


if __name__ == "__main__":
    main()
