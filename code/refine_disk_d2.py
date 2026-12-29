"""Polish Atlas-found D2 disk rules with exact dyadic Zernike residuals.

Numerical Newton correction is not an existence proof. Output keeps decimal
digits of the dyadic centre so the unchanged interval verifier can prove it.
"""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.linalg import lstsq
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import disk_maps
import build_atlas as atlas
from rule_io import _Number, load_rule, write_rule
from verify_disk import Exact, PI_FR, find_orbits, zernike_rows


def _dyadic(value, bits):
    return int(round(Fraction(value) * (1 << bits)))


def _decimal(value, bits):
    with localcontext() as ctx:
        # A dyadic rational with denominator 2**bits has a terminating
        # decimal with at most bits places. Retain every digit.
        ctx.prec = bits + 10
        return _Number(format(Decimal(value) / Decimal(1 << bits), "f"))


def refine(rule, steps=4, coord_bits=110, weight_bits=140):
    if (rule["domain"] != "disk" or rule["origin"] != "found"
            or rule["quality"] != "PI"):
        raise ValueError("expected an Atlas-found PI disk rule")
    X = np.asarray(rule["nodes"], float)
    W = np.asarray(rule["weights"], float)
    n = rule["degree"]
    group = disk_maps(X, W, 1e3 / max(np.abs(W)))
    found = find_orbits(X, W, group)
    if found is None or found[:2] != (2, True):
        raise ValueError("expected D2 symmetry")
    orbits = found[2]
    rows = zernike_rows(n, 2, True)
    reps = len(orbits)
    Xd = []
    Yd = []
    Wd = []
    columns = []
    param = []
    for i, o in enumerate(orbits):
        idx = o["index"]
        x, y = map(Fraction, rule["nodes"][idx])
        if o["kind"] == "centre":
            x = y = Fraction(0)
        elif o["kind"] == "axis":
            # Use a positive radial coordinate in the x direction and
            # retain the x/y-axis type through the exact parity sign.
            x, y = abs(y if o["par"] else x), Fraction(0)
        else:
            x, y = abs(x), abs(y)
        Xd.append(_dyadic(x, coord_bits))
        Yd.append(_dyadic(y, coord_bits))
        Wd.append(_dyadic(rule["weights"][idx], weight_bits))
        col = [i]
        if o["kind"] != "centre":
            col.append(reps + len(param))
            param.append((i, "x"))
        if o["kind"] == "free":
            col.append(reps + len(param))
            param.append((i, "y"))
        columns.append(col)
    M, U = len(rows), reps + len(param)
    if M > U:
        raise ValueError("not enough degrees of freedom in D2 orbits")
    residuals = []
    pi = sum(PI_FR) / 2

    def evaluate(jacobian=True):
        exact = Exact(rows, Xd, Yd, coord_bits)
        residual = np.empty(M)
        J = np.zeros((M, U)) if jacobian else None
        for ri, (l, m, _) in enumerate(rows):
            den = 1 << (coord_bits*l)
            total = 0
            for oi, o in enumerate(orbits):
                sign = (-1)**((m//2)*o["par"]) if o["kind"] == "axis" else 1
                mult = sign*o["size"]
                v = exact.val[ri][oi]*mult
                total += Wd[oi]*v
                if J is None:
                    continue
                J[ri, oi] = float(Fraction(v, den))
                if l and len(columns[oi]) > 1:
                    derivative_den = (den >> coord_bits) << weight_bits
                    J[ri, columns[oi][1]] = float(Fraction(mult*Wd[oi]*exact.gx[ri][oi], derivative_den))
                    if len(columns[oi]) == 3:
                        J[ri, columns[oi][2]] = float(Fraction(mult*Wd[oi]*exact.gy[ri][oi], derivative_den))
            residual[ri] = float(Fraction(total, den << weight_bits) - (pi if l == 0 else 0))
        return residual, J

    for j in range(steps+1):
        f, J = evaluate(jacobian=j < steps)
        err = float(np.max(np.abs(f)))
        residuals.append(err)
        print(f"step {j}: {M} equations, {U} variables, exact-centre residual {err:.3e}", flush=True)
        if err < 1e-27 or j == steps:
            break
        # Column-scaled, minimum-norm correction. Only the candidate is
        # changed; no claim of existence is based on this linear solve.
        colnorm = np.maximum(np.linalg.norm(J,axis=0), np.finfo(float).tiny)
        delta, _, rank, _ = lstsq(J/colnorm, f, lapack_driver="gelsy", check_finite=False)
        if rank != M:
            raise ValueError("D2 Jacobian lacks full row rank")
        delta = delta/colnorm
        for i in range(reps):
            Wd[i] -= _dyadic(float(delta[i]), weight_bits)
        for k, (i, p) in enumerate(param, reps):
            (Xd if p == "x" else Yd)[i] -= _dyadic(float(delta[k]), coord_bits)

    if residuals[-1] >= 1e-24:
        raise RuntimeError("high-precision refinement did not converge")
    points, weights = [], []
    for i, o in enumerate(orbits):
        x, y = Xd[i], Yd[i]
        if o["kind"] == "centre":
            images = [(0,0)]
        elif o["kind"] == "axis":
            images = [(0,x),(0,-x)] if o["par"] else [(x,0),(-x,0)]
        else:
            images = [(a*x,b*y) for a,b in [(1,1),(1,-1),(-1,1),(-1,-1)]]
        assert len(images) == o["size"]
        points.extend([[_decimal(a,coord_bits), _decimal(b,coord_bits)] for a,b in images])
        weights.extend([_decimal(Wd[i],weight_bits)]*len(images))
    xx, ww = np.array(points,float), np.array(weights,float)
    if (len(xx)!=len(X) or np.min(ww)<=0 or atlas.margin("disk",xx)<=0
            or cKDTree(xx).query(xx,k=2)[0][:,1].min()<=0
            or atlas.moment_residual("disk",n,xx,ww)>atlas.RES_TOL):
        raise RuntimeError("unchanged PI candidate checks failed")
    return points, weights, residuals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-rule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    rule = load_rule(args.from_rule, parse_float=_Number)
    old_sha = hashlib.sha256(args.from_rule.read_bytes()).hexdigest()
    pts, w, residuals = refine(rule,args.steps)
    rule["nodes"], rule["weights"] = pts,w
    rule["status"] = "proposed"
    rule["method"] += (" Dyadic D2 Zernike Newton polishing (110-bit coordinates, 140-bit weights), "
                      "using exact integer residuals and numerical minimum-norm correction; "
                      "original Atlas-found candidate SHA256 "+old_sha+".")
    old_repro = rule.get("reproduce", {})
    command = shlex.join(["python","code/refine_disk_d2.py","--from-rule",str(args.from_rule),
                          "--out",str(args.out),"--steps",str(args.steps)])
    rule["reproduce"] = {"script":"code/refine_disk_d2.py","seed":old_repro.get("seed"),
                         "command": str(old_repro.get("command", ""))+" && "+command}
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/(rule["id"]+".json"),rule)
    print("Wrote candidate",rule["id"],"centre residual",residuals[-1],flush=True)

if __name__ == "__main__":
    main()
