"""Import of the new rules of R. Cools and K.-J. Kim (2000) for the unit disk.

Tables 2 to 4 of the paper (degree 17 with 57 nodes, degree 19 with 69 nodes, degree 21 with 88 nodes) give one generator
per orbit of the symmetry group of the square, with its weight and a type (I: the centre; II: (x, 0); III: (x, x);
IV: (x, y)).  The nodes and weights are taken unchanged as printed; the orbits are expanded here.  The degree 17 rule
has all nodes inside the disk (family cools_kim_2000, PI), the two others have nodes outside the disk and positive weights
(family cools_kim_po_2000, PO).  The build re-checks the moment equations of every rule.

    python code/import_disk_cools_kim.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_io import dumps_rule  # noqa: E402
from rule_paths import domain_directory  # noqa: E402

SOURCE = ("R. Cools, K.-J. Kim: A survey of known and new cubature formulas for the unit disk. Korean J. Comput. Appl. Math. "
          "7 (2000) 477-485, doi:10.1007/BF03012263, Table %d (generators, weights and types as printed in the preprint of "
          "1 February 2000; the orbits under the symmetry group of the square are expanded, nodes and weights unchanged). "
          "Retrieved 2026-12-27.")

# (weight, x, y, type)
TABLES = {
    2: (17, "PI", "CK", "cools_kim_2000", [
        (0.11498334179998566, 0.0, 0.0, "I"),
        (0.042666281539386779, 0.88696766316393713, 0.0, "II"),
        (0.087938325357145539, 0.42463390374323367, 0.0, "II"),
        (0.076206570461793249, 0.69446902308083445, 0.0, "II"),
        (0.019156522218855521, 0.68785354082699271, 0.68785354082699271, "III"),
        (0.062085722273139239, 0.59664767781455707, 0.59664767781455707, "III"),
        (0.095664962820418119, 0.23562252091530831, 0.23562252091530831, "III"),
        (0.085162533604288747, 0.31294754888343992, 0.54894025523701459, "IV"),
        (0.020201237989565462, 0.96121228504617867, 0.17385745088683603, "IV"),
        (0.056834571713156972, 0.30538732225214729, 0.79035487531148609, "IV"),
        (0.024268628331345539, 0.84937290409632805, 0.46270056598293749, "IV"),
    ]),
    3: (19, "PO", "CK", "cools_kim_po_2000", [
        (0.092826182741729107, 0.0, 0.0, "I"),
        (0.061210649714171629, 0.79836610957931832, 0.0, "II"),
        (0.084701305074092631, 0.30042292336770777, 0.0, "II"),
        (0.0064918529741922661, 0.99615333438631671, 0.0, "II"),
        (0.014104347317113714, 0.69583191637449732, 0.69583191637449732, "III"),
        (0.077590938349196292, 0.28670391168237706, 0.28670391168237706, "III"),
        (0.046841922848831439, 0.61667878163587778, 0.61667878163587778, "III"),
        (0.071523458803010660, 0.47214212637530880, 0.47214212637530880, "III"),
        (0.077267777905420501, 0.56686082157858617, 0.15587783378762243, "IV"),
        (0.034350583657896668, 0.92555127310854838, 0.17347695471172525, "IV"),
        (0.028368949384516057, 0.83822144355055265, 0.46025996563724600, "IV"),
        (0.0018669074320751099, 0.96670876580048578, 0.33737925901740466, "IV"),
        (0.058009352935795362, 0.73773390012389973, 0.32685240870845720, "IV"),
    ]),
    4: (21, "PO", "CK", "cools_kim_po_2000", [
        (0.064712088156233115, 0.18089963670914432, 0.0, "II"),
        (0.012203257346077736, 0.98391537714755427, 0.0, "II"),
        (4.6214466764876138e-5, 0.77364389614737803, 0.77364389614737803, "III"),
        (0.020941123674084990, 0.67975937134823609, 0.67975937134823609, "III"),
        (0.044321766954122515, 0.59230560995561076, 0.59230560995561076, "III"),
        (0.052715691149269700, 0.41774444740353380, 0.41774444740353380, "III"),
        (0.028690025849304919, 0.89789289495208579, 0.13375169526590821, "IV"),
        (0.013819709344648730, 0.93927352486965313, 0.27985732696474981, "IV"),
        (0.037034888202855274, 0.79099671385625722, 0.39385576573951899, "IV"),
        (0.047520136607474831, 0.56605481445792489, 0.10885005806786229, "IV"),
        (0.014296165120136605, 0.83180776464845906, 0.51224072541565606, "IV"),
        (0.042923763669888949, 0.76010583069266321, 0.12830595415488073, "IV"),
        (0.047444099811669938, 0.62209339812108792, 0.34691040719842391, "IV"),
        (0.063500222219468438, 0.36200059276768541, 0.16676191877222966, "IV"),
    ]),
}


def expand(gens):
    nodes, weights = [], []
    for w, x, y, _t in gens:
        seen = []
        for a, b in ((x, y), (y, x)):
            for sx in (1, -1):
                for sy in (1, -1):
                    p = (sx * a + 0.0, sy * b + 0.0)
                    if p not in seen:
                        seen.append(p)
        for p in seen:
            nodes.append([p[0], p[1]])
            weights.append(w)
    return nodes, weights


def main():
    root = os.path.join(HERE, "..")
    for table, (degree, quality, tag, family, gens) in TABLES.items():
        refined = False
        nodes, weights = expand(refine(gens, degree) if refined else gens)
        rule = {"id": "CA-B2-%02d-%d-%s-%s" % (degree, len(nodes), quality, tag), "family": family, "domain": "disk",
                "dimension": 2, "degree": degree, "points": len(nodes), "quality": quality, "origin": "literature",
                "method": "taken from the literature (generators as printed, orbits expanded, nodes and weights unchanged), moment equations re-checked by the build",
                "author": "Cools, Kim", "source": SOURCE % table, "status": "proven",
                "nodes": nodes, "weights": weights}
        d = str(domain_directory(os.path.join(root, "rules"), family, "disk"))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, rule["id"] + ".json"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(dumps_rule(rule).rstrip("\n") + "\n")
        print(rule["id"], len(nodes))


if __name__ == "__main__":
    main()
