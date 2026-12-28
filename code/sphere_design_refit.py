"""Refit an antipodal equal-weight spherical design from a published point set."""
import argparse
from pathlib import Path
import shlex
import time

import numpy as np
import sphere_grid_search as sg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--points-file", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Citation and URL for the starting design")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jitter", type=float, default=1e-5)
    parser.add_argument("--seconds", type=float, default=105)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    X = np.loadtxt(args.points_file)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) < 2 or len(X)%2:
        parser.error("expected a nonempty antipodal point file with three columns")
    W = np.full(len(X), sg.V/len(X))
    if args.degree < 1 or args.seconds <= 0 or args.jitter <= 0:
        parser.error("positive degree, seconds and jitter required")
    if np.max(abs(np.linalg.norm(X,axis=1)-1)) > 1e-9:
        parser.error("points must lie on the sphere")
    # Explicit, bounded memory allowance for fixed antipodal designs.
    sg.MAX_ELEMENTS = 7_000_000
    system = sg.System(args.degree, True, True)
    P, Q = sg.representatives(X,W,True)
    if system.K*(system.K+5*len(P))>sg.MAX_ELEMENTS:
        parser.error("fixed central system exceeds dense budget")
    v = system.pack(P,Q)
    v += args.jitter*np.random.default_rng(args.seed).normal(size=len(v))
    result = system.solve(v,time.monotonic()+args.seconds,maxeval=60)
    if result is None:
        print("No convergent refit")
        return
    X,W = system.nodes(result)
    if not sg.valid(args.degree,X,W,True):
        raise ValueError("refit fails independent moment check")
    args.out.mkdir(parents=True,exist_ok=True)
    rid = f"CA-S2-{args.degree:02d}-{len(W)}-PI-EQW"
    command = shlex.join(["python","code/sphere_design_refit.py","--degree",str(args.degree),"--points-file",str(args.points_file),"--source",args.source,"--seed",str(args.seed),"--jitter",str(args.jitter),"--seconds",str(args.seconds),"--out","DIR"])
    rule = dict(id=rid,domain="sphere",family="equal_weights",dimension=3,degree=args.degree,points=len(W),quality="PI",symmetry="central",origin="found",status="proposed",author="Cubature Atlas numerical search",source=args.source,method="Jittered published antipodal design; actual harmonic moment refit with fixed equal weights.",reproduce=dict(script="code/sphere_design_refit.py",seed=args.seed,command=command),nodes=X.tolist(),weights=W.tolist())
    sg.write_rule(args.out/(rid+".json"),rule)
    print("Accepted",rid)

if __name__=="__main__":
    main()
