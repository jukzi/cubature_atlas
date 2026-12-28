"""Import of the unit-disk rules of Takaki, Forbes and Rolland (2022) into the family takaki_2022.

N. Takaki, G. W. Forbes, J. P. Rolland: Schemes for cubature over the unit disk found via numerical optimization.
J. Comput. Appl. Math. 407 (2022) 114076, doi:10.1016/j.cam.2021.114076 (open access, CC BY 4.0).  The supplement
(doi:10.1016/j.cam.2021.114076, file mmc1.zip) lists one segment of each rule as rows (j, u_j, theta_j, W_j) with polar
coordinates; the files are copied unchanged to reference_data/takaki_2022.  The replication follows the Matlab routine
readCubatureScheme.m of the supplement: six-fold rotation (centre weight times 6), reflection in the x axis and rotation
by pi (fully symmetric, weights of points on the symmetry lines doubled, centre weight times 4) or both (reflection-
symmetric spiral, centre weight times 12).  Nodes and weights are not changed, the build re-checks the moment equations.

    python code/import_disk_takaki.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_paths import domain_directory, family_directory
from rule_io import dumps_rule  # noqa: E402

FAMILY = "takaki_2022"
DATA = os.path.join(HERE, "..", "reference_data", "takaki_2022")
THRESHOLD = 1e-10  # the file of degree 27 prints one axis angle with an error of 5e-12
SOURCE = ("N. Takaki, G. W. Forbes, J. P. Rolland: Schemes for cubature over the unit disk found via numerical optimization. "
          "J. Comput. Appl. Math. 407 (2022) 114076, doi:10.1016/j.cam.2021.114076 (CC BY 4.0), supplement mmc1.zip, file %s; "
          "points and weights taken unchanged (15 digits as published) and replicated by the symmetry of the file as in the "
          "Matlab routine readCubatureScheme.m of the supplement. Retrieved 2026-12-27.")


def SNAP(th, lines):
    """Angle of a point that the file puts on a symmetry line, exactly on that line (the file prints the angle rounded)."""
    for a in lines:
        if abs(th - a) < THRESHOLD:
            return a
    return th


def read_segment(path):
    rows = []
    with open(path, encoding="ascii") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 4:
                rows.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return rows


def replicate(rows, mode):
    """Return the list (u, theta, w) of the full rule on the unit disk."""
    def near(a, b):
        return abs(a - b) < THRESHOLD

    if mode == "6-segment":
        out = [(u, th, w * (6.0 if k == 0 else 1.0)) for k, (u, th, w) in enumerate(rows)]
        for seg in range(1, 6):
            for k, (u, th, w) in enumerate(rows):
                if k == 0:
                    continue
                out.append((u, th + seg * math.pi / 3.0, w))
        return out
    if mode == "full":
        scaled = []
        for k, (u, th, w) in enumerate(rows):
            th = SNAP(th, (0.0, -math.pi / 2.0))
            if k == 0:
                w = 4.0 * w
            elif near(th, 0.0) or near(th, -math.pi / 2.0):
                w = 2.0 * w
            scaled.append((u, th, w))
        half = list(scaled)
        for k, (u, th, w) in enumerate(scaled):
            if k == 0 or near(th, 0.0):
                continue
            half.append((u, -th, w))
        out = list(half)
        for k, (u, th, w) in enumerate(half):
            if k == 0:
                continue
            th2 = th + math.pi
            if near(th2, math.pi / 2.0) or near(th2, 3.0 * math.pi / 2.0):
                continue
            out.append((u, th2, w))
        return out
    if mode == "full6":
        scaled = []
        for k, (u, th, w) in enumerate(rows):
            th = SNAP(th, (0.0, -math.pi / 6.0))
            if k == 0:
                w = 12.0 * w
            elif near(th, 0.0) or near(th, -math.pi / 6.0):
                w = 2.0 * w
            scaled.append((u, th, w))
        seg = list(scaled)
        for k, (u, th, w) in enumerate(scaled):
            if k == 0 or near(th, 0.0):
                continue
            seg.append((u, -th, w))
        single = [p for k, p in enumerate(seg) if k != 0 and not near(p[1], math.pi / 6.0)]
        out = [seg[0]] + single
        for s in range(1, 6):
            for u, th, w in single:
                out.append((u, th + s * math.pi / 3.0, w))
        return out
    raise ValueError(mode)


def main():
    root = os.path.join(HERE, "..")
    outdir = str(domain_directory(os.path.join(root, "rules"), FAMILY, "disk"))
    os.makedirs(outdir, exist_ok=True)
    seen = {}
    for name in sorted(os.listdir(DATA)):
        if not name.startswith("T") or not name.endswith(".txt"):
            continue
        degree = int(name[1:3])
        mode = "6-segment" if name.endswith("6segment.txt") else "full6" if "reflection" in name else "full"
        full = replicate(read_segment(os.path.join(DATA, name)), mode)
        n = len(full)
        rule = {"id": "CA-B2-%02d-%d-PI-TFR" % (degree, n), "family": FAMILY, "domain": "disk", "dimension": 2,
                "degree": degree, "points": n, "quality": "PI", "origin": "literature",
                "method": "taken from the literature (polar coordinates and weights of the supplement, replicated by the stated symmetry), moment equations re-checked by the build",
                "author": "Takaki, Forbes, Rolland", "source": SOURCE % name, "status": "proven",
                "nodes": [[u * math.cos(th), u * math.sin(th)] for u, th, w in full], "weights": [w for u, th, w in full]}
        k = seen.get(rule["id"], 0)
        seen[rule["id"]] = k + 1
        if k:
            rule["id"] += "-" + "abcdefgh"[k - 1]
        with open(os.path.join(outdir, rule["id"] + ".json"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(dumps_rule(rule).rstrip("\n") + "\n")
        print(rule["id"], name, "sum w =", sum(w for u, th, w in full))


if __name__ == "__main__":
    main()
