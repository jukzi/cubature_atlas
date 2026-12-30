"""Snap an Atlas-own boundary-collocated disk rule onto exact D2 orbits.

Only roundoff-size changes are allowed; keep the boundary ring, weights,
point count and all independent family checks. The dyadic grid matches the
stored-number verifier, avoiding a needlessly large global deviation bound.
"""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
import shlex
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import disk_maps
from verify_disk import EX, EW, find_orbits
from rule_io import _Number, load_rule, write_rule


def rounded(value, bits):
    with localcontext() as ctx:
        ctx.prec = bits + 10
        integer = round(Fraction(value) * (1 << bits))
        return format(Decimal(integer) / Decimal(1 << bits), "f")


def snap(rule):
    if (rule["domain"], rule["family"], rule["origin"], rule["quality"]) != (
        "disk", "boundary_collocated", "found", "PI"
    ):
        raise ValueError("expected own PI boundary-collocated disk rule")
    X = np.asarray(rule["nodes"], dtype=float)
    W = np.asarray(rule["weights"], dtype=float)
    found = find_orbits(X, W, disk_maps(X, W, 1e3 / max(np.abs(W))))
    if found is None or found[:2] != (2, True):
        raise ValueError("expected D2 orbits")
    points = [None] * len(X)
    weights = [None] * len(X)
    for orbit in found[2]:
        i = orbit["index"]
        x, y = map(Fraction, rule["nodes"][i])
        x, y = rounded(abs(x), EX), rounded(abs(y), EX)
        if orbit["kind"] == "centre":
            x = y = "0"
        elif orbit["kind"] == "axis":
            if orbit["par"]:
                x = "0"
            else:
                y = "0"
        w = rounded(rule["weights"][i], EW)
        for j in orbit["nodes"]:
            points[j] = [
                _Number("-" + p if X[j, k] < 0 and Fraction(p) else p)
                for k, p in enumerate((x, y))
            ]
            weights[j] = _Number(w)
    delta = np.max(np.linalg.norm(np.asarray(points, float) - X, axis=1))
    dw = np.max(np.abs(np.asarray(weights, float) - W))
    if delta > 5e-14 or dw > 5e-14:
        raise ValueError("not a roundoff-size change")
    rule["nodes"], rule["weights"] = points, weights
    rule["status"] = "proposed"
    return delta, dw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-rule", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rule = load_rule(args.from_rule, parse_float=_Number)
    delta, dw = snap(rule)
    rule["method"] = "Exact dyadic D2 orbit expansion to remove roundoff asymmetry. " + rule["method"]
    repro = rule["reproduce"]
    repro["script"] = "code/snap_disk_d2.py"
    repro["command"] += " && " + shlex.join([
        "python", "code/snap_disk_d2.py", "--from-rule", str(args.from_rule),
        "--out", str(args.out)
    ])
    args.out.mkdir(parents=True, exist_ok=True)
    write_rule(args.out / (rule["id"] + ".json"), rule)
    print(rule["id"], "max displacement", delta, "max weight change", dw)


if __name__ == "__main__":
    main()
