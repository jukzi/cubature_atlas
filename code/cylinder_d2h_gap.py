"""Find cylinder rules with independent axial dihedral and horizontal reflections."""
import argparse
import itertools
from pathlib import Path
import shlex
import sys
import time
from types import SimpleNamespace

import numpy as np
import rotsolve as r
from round_volume_warm import verify
from rule_io import dumps_rule


def structures(degree, count, rng):
    all_struct = []
    for k in (2, 4, 6):
        basis = r.Basis("cylinder", degree, k, True, True)
        E = basis.E
        special = ["ringA", "ringB", "eqA", "eqB", "axis", "origin"]
        gsize = r.orbit_size("gen", k, True, True)
        limit = degree//2+1
        for c in itertools.product(*(range(limit+1) for _ in range(5)), range(2)):
            rest = count-sum(v*r.orbit_size(t, k, True, True) for v,t in zip(c,special))
            if rest < 0 or rest % gsize:
                continue
            counts = [("gen", rest//gsize)]+list(zip(special,c))
            U = sum(v*(sum(r.TYPES[t])+1) for t,v in counts)
            if E <= U <= E+12 and counts[0][1]+sum(c[:4]) > 0:
                all_struct.append((abs(U-E-3),rng.random(),k,counts,basis))
    return sorted(all_struct,key=lambda t:(t[0],t[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--min",type=int,required=True)
    parser.add_argument("--max",type=int,required=True)
    parser.add_argument("--seed",type=int,default=20261230)
    parser.add_argument("--seconds",type=float,default=120)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    deadline = time.monotonic()+args.seconds
    for n in range(args.min,args.max+1):
        arrangements = structures(args.degree,n,rng)
        print("count",n,"structures",len(arrangements),flush=True)
        for _,_,k,counts,basis in arrangements[:35]:
            if time.monotonic() >= deadline:
                return
            s = r.Structure("cylinder",k,True,True,counts)
            sol = r.solve(s,basis,False,min(3,deadline-time.monotonic()))
            if not sol:
                continue
            u,w,res = sol
            X,idx = s.nodes(u)
            W = np.array([w[i]*r.VOL["cylinder"] for i in idx])
            ok,mono,margin = verify("cylinder",args.degree,np.asarray(X),W)
            if not ok:
                continue
            print("cold fit",n,"before deletion",flush=True)
            opts = SimpleNamespace(seconds=3.,reduce_seconds=min(30.,max(0.,deadline-time.monotonic())),drops=10,check=False)
            ss,uu = r.reduce_rule("cylinder",s,basis,u,False,opts,args.min)
            if ss.N < s.N:
                xx,ii = ss.nodes(uu)
                ww = np.array([r.split(ss,uu,False)[j,3]**2*r.VOL["cylinder"] for j in ii])
                valid,mm,gm = verify("cylinder",args.degree,np.asarray(xx),ww)
                if valid:
                    print("reduced",ss.N,mm,gm,flush=True)
                    s,u,X,W,mono,margin,n,counts = ss,uu,xx,ww,mm,gm,ss.N,ss.counts
            rid = f"CA-Y3-{args.degree:02d}-{n}-PI-MSYM"
            rule = dict(id=rid,family="minimal_fully_symmetric",domain="cylinder",
                        dimension=3,degree=args.degree,points=n,quality="PI",
                        origin="found",status="proposed",author="ChatGPT (AI-assisted)",
                        method=f"Independent D{k} axial mirrors and horizontal reflection, invariant polynomial fit by rotsolve; orbit structure {counts}.",
                        reproduce=dict(script="code/cylinder_d2h_gap.py",seed=args.seed,
                                       command="python code/cylinder_d2h_gap.py "+shlex.join(sys.argv[1:])),
                        nodes=np.asarray(X).tolist(),weights=W.tolist(),residual_reported=mono)
            (args.out/(rid+".json")).write_text(dumps_rule(rule),encoding="utf-8")
            print("accepted",rid,"res",res,"mono",mono,"margin",margin,"k",k,"counts",counts,flush=True)
            return


if __name__ == "__main__":
    main()
