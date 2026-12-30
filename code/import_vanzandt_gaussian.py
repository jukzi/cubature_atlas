"""Import the rules of J. R. Van Zandt (ETNA 51, 2019) for the weight exp(-r^2) on the plane, space and hyperspace.

The ancillary file quad.txt of arXiv:1712.07309 lists, per problem (G, E2, E1, S), rules with 32 digits.  The problem E2 is the
integral of f(x) exp(-|x|^2) over R^d (Stroud's E_n^{r^2}); its rules for d = 2, 3, 4 are stored unchanged (nodes and weights as
printed, no rounding).  Where the file lists two blocks of the same degree and node count, the one with the smaller printed
error is taken, and a second block is kept as a further rule only if its nodes differ.
Usage: python code/import_vanzandt_gaussian.py quad.txt [--out rules]
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from rule_paths import new_literature_directory
from atlas_symmetry import rule_symmetry_key

FAMILY = "vanzandt_gaussian_2019"
TAG = "VZG"
DOMAIN = {2: ("plane_gauss", "E2"), 3: ("space_gauss", "E3"), 4: ("hyperspace_gauss", "E4")}
SOURCE = ("J. R. Van Zandt, Efficient Cubature Rules, Electronic Transactions on Numerical Analysis 51 (2019), 219-239, "
          "DOI 10.1553/etna_vol51s219, problem E_n^{r^2} (weight exp(-r^2) over R^d), table of the ancillary file quad.txt of arXiv:1712.07309.")


def blocks(text):
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = re.match(r"# E2 (\d+) dimensions, (\d+) point rule of degree (\d+)", lines[i])
        if not m:
            i += 1
            continue
        d, n, q = (int(v) for v in m.groups())
        j = i + 1
        comment = []
        while j < len(lines) and lines[j].startswith("#"):
            comment.append(lines[j])
            j += 1
        rows = []
        while j < len(lines) and lines[j].strip() and not lines[j].startswith(("#", "==")):
            rows.append(lines[j].split()[:d + 1])
            j += 1
        err = re.search(r"error=([0-9.eE+-]+)", " ".join(comment))
        yield d, n, q, float(err.group(1)) if err else 0.0, rows
        i = j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("quad")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "rules"))
    a = ap.parse_args()
    found = {}
    for d, n, q, err, rows in blocks(Path(a.quad).read_text()):
        if d not in DOMAIN or len(rows) != n:
            continue
        x = np.array([[float(v) for v in r] for r in rows])
        cands = found.setdefault((d, q, n), [])
        for c in cands:
            if np.abs(np.sort(c[2][:, 0]) - np.sort(x[:, 0])).max() < 1e-9 and np.abs(np.sort(c[2][:, -1]) - np.sort(x[:, -1])).max() < 1e-9:
                if err < c[0]:
                    c[0], c[1] = err, rows
                break
        else:
            cands.append([err, rows, x])
    written = 0
    for (d, q, n), cands in sorted(found.items()):
        dom, code = DOMAIN[d]
        for k, (err, rows, x) in enumerate(cands):
            quality = ("P" if x[:, -1].min() > 0 else "N") + "I"
            rid = "CA-%s-%02d-%d-%s-%s%s" % (code, q, n, quality, TAG, "" if k == 0 else "-" + "abcdefgh"[k])
            probe = {"domain": dom, "nodes": x[:, :-1].tolist(), "weights": x[:, -1].tolist()}
            key = rule_symmetry_key(probe)
            sym = "sym" if key == "full" else "asym"
            folder = new_literature_directory(a.out, FAMILY, dom, key)
            folder = Path(str(folder).replace("/asym/", "/" + sym + "/").replace("/sym/", "/" + sym + "/"))
            folder.mkdir(parents=True, exist_ok=True)
            rule = {"id": rid, "family": FAMILY, "domain": dom, "dimension": d, "degree": q, "points": n, "quality": quality,
                    "origin": "literature", "author": "J. R. Van Zandt", "source": SOURCE,
                    "method": "Original 32-digit numerical table; all coordinates and weights unchanged.",
                    "nodes": [r for r in rows]}
            text = json.dumps(rule, indent=1)
            text = re.sub(r'"(-?\d+\.\d+(?:[eE][+-]?\d+)?)"', r"\1", text)
            (folder / (rid + ".json")).write_text(text + "\n", encoding="utf8")
            written += 1
    print("wrote", written, "rules")


if __name__ == "__main__":
    main()
