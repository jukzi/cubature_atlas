"""Import the prism rules of Witherden and Vincent (2015) from the electronic supplementary material of the paper.

Usage: python code/import_wv_supplement_prism.py UNZIPPED_SUPPLEMENT_DIR OUT_DIR

The supplementary data (file mmc1.zip of https://doi.org/10.1016/j.camwa.2015.03.017, licence CC BY 4.0) holds the rules as
text files expanded/pri/<degree>-<points>.txt with the prism triangle (-1,-1), (1,-1), (-1,1) times z in [-1,1] (weights sum
to 4).  The affine map x -> (x + 1) / 2, y -> (y + 1) / 2 gives the atlas prism (triangle (0,0), (1,0), (0,1), z in [-1,1],
volume 1) and the weights are divided by 4.  The decimal numbers are converted exactly and rounded once to double precision.
"""
import glob
import os
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
from rule_io import write_rule

SOURCE = ("F. D. Witherden, P. E. Vincent: On the identification of symmetric quadrature rules for finite element methods. "
          "Comput. Math. Appl. 69 (2015), electronic supplementary material (CC BY 4.0).")


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(src, "expanded", "pri", "*-*.txt"))):
        m = re.search(r"(\d+)-(\d+)\.txt$", path)
        degree, points = int(m.group(1)), int(m.group(2))
        nodes = []
        weights = []
        for line in open(path):
            if not line.strip():
                continue
            x, y, z, w = (Fraction(v) for v in line.split())
            nodes.append([float((x + 1) / 2), float((y + 1) / 2), float(z)])
            weights.append(float(w / 4))
        assert len(nodes) == points
        rid = "CA-W3-%02d-%d-PI-WV" % (degree, points)
        rule = {"id": rid, "family": "witherden_vincent_2015", "domain": "prism", "dimension": 3, "degree": degree,
                "points": points, "quality": "PI", "origin": "literature",
                "method": "taken from the literature, mapped to the atlas prism; moment equations re-checked by the build",
                "author": "Witherden–Vincent", "source": SOURCE, "nodes": nodes, "weights": weights}
        write_rule(os.path.join(out, rid + ".json"), rule)
        print(rid)


if __name__ == "__main__":
    main()
