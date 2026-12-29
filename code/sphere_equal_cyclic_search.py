"""Fixed equal-weight sphere designs with C_m rotations and antipodal symmetry.

A generic representative (theta,phi) generates m rotations and their
antipodal images, each with the same exact stored mass. Only even-degree
harmonics with azimuthal frequency divisible by m survive. The reduced
system retains both real and imaginary parts; fix one global rotation.
No residual or quality tolerance changes: final points are independently
checked against every spherical harmonic and the atlas numerical moments.
"""
from search_memory import dense_element_budget
import argparse
import math
import shlex
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import sphere_grid_search as sg
from sphere_harmonic_kernels import real_rows
from rule_io import write_rule


class CyclicSystem:
    def __init__(self, degree, order, orbits, pole_pair=False):
        self.degree = degree
        self.order = order
        self.orbits = orbits
        self.poles = int(pole_pair)
        self.count = 2*order*orbits+2*self.poles
        self.weight = sg.V/self.count
        rows = []
        k = 0
        for l in range(0, degree+1, 2):
            if l:
                rows.append(k)
                for j in range(order, l+1, order):
                    rows.extend([k+2*j-1, k+2*j])
            k += 2*l+1
        if k*orbits + len(rows)*(2*orbits-1) > dense_element_budget(copies=6):
            raise ValueError("cyclic sphere system exceeds dense budget")
        self.rows = rows
        self.target = np.zeros(len(rows))
        if self.poles:
            self.target -= 2*self.weight*real_rows(
                degree, True, np.zeros(1), np.zeros(1))[0][rows, 0]

    def residual(self, v, jac=False):
        P = self.orbits
        t = v[:P]
        p = np.r_[0., v[P:]]/self.order
        F, Dt, Dp = real_rows(self.degree, True, t, p, jac)
        factor = 2*self.order*self.weight
        f = factor*F[self.rows].sum(axis=1)-self.target
        if jac:
            return f, factor*np.hstack([Dt[self.rows], Dp[self.rows, 1:]/self.order])
        return f

    def nodes(self, v):
        P, m = self.orbits, self.order
        t = np.arccos(np.clip(np.cos(v[:P]), -1., 1.))
        p = np.r_[0., v[P:]]/m
        t = np.repeat(t, m)
        p = np.repeat(p, m)+np.tile(np.arange(m)*2*np.pi/m, P)
        X = np.c_[np.sin(t)*np.cos(p), np.sin(t)*np.sin(p), np.cos(t)]
        X = np.r_[X, -X, [[0.,0.,1.],[0.,0.,-1.]]] if self.poles else np.r_[X,-X]
        return X, np.full(len(X), self.weight)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree",type=int,required=True)
    ap.add_argument("--cyclic-order",type=int,required=True)
    ap.add_argument("--orbits",type=int,required=True,
                    help="number of generic 2m-node antipodal rotational orbits")
    ap.add_argument("--pole-pair",action="store_true")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--seconds",type=float,default=90.)
    ap.add_argument("--max-starts",type=int,default=0,
                    help="optional number of starts (0: time budget only)")
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args(argv)
    if (args.degree < 1 or args.cyclic_order < 2 or args.orbits < 1
            or args.seconds <= 0 or args.max_starts < 0):
        ap.error("positive degree, orbit count and budget; rotational order >=2")
    system = CyclicSystem(args.degree,args.cyclic_order,args.orbits,args.pole_pair)
    P = args.orbits
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    best = math.inf
    bq = None
    start = time.monotonic()
    i = 0
    print("degree",args.degree,"N",system.count,"variables",2*P-1,
          "equations",len(system.rows),flush=True)
    while (time.monotonic()-start < args.seconds and
            (not args.max_starts or i < args.max_starts)):
        if i%4 == 0:
            z = (np.arange(P)+.5)/P
            q = np.r_[np.arccos(z),rng.uniform(-np.pi,np.pi,P-1)]
        elif i%4 == 1:
            z = (np.arange(P)+rng.uniform(.1,.9,P))/P
            q = np.r_[np.arccos(z),np.arange(1,P)*np.pi*(3-math.sqrt(5))
                      +rng.normal(0,.1,P-1)]
        elif i%4 == 2:
            z = (np.arange(P)+rng.uniform(.1,.9,P))/P
            q = np.r_[np.arccos(z),rng.uniform(-np.pi,np.pi,P-1)]
        else:
            q = bq+rng.choice([.08,.15,.25,.5,1.])*rng.normal(size=2*P-1)
        sol = least_squares(system.residual,q,
                            jac=lambda x:system.residual(x,True)[1],
                            method="lm" if len(system.rows)>=len(q) else "trf",
                            max_nfev=150,xtol=1e-14,ftol=1e-14,gtol=1e-14,x_scale="jac")
        norm = np.linalg.norm(sol.fun)
        if norm < best:
            best,bq = norm,sol.x.copy()
            print("trial",i,"best",norm,flush=True)
        if norm < 1e-12:
            X,W = system.nodes(sol.x)
            if sg.valid(args.degree,X,W,True):
                rid=f"CA-S2-{args.degree:02d}-{len(W)}-PI-EQW"
                command=["python","code/sphere_equal_cyclic_search.py","--degree",
                         str(args.degree),"--cyclic-order",str(args.cyclic_order),
                         "--orbits",str(P),"--seed",str(args.seed),"--seconds",
                         str(args.seconds),"--max-starts",str(i+1),"--out","DIR"]
                if args.pole_pair:
                    command += ["--pole-pair"]
                method=(f"{P} generic {2*args.cyclic_order}-node orbits under cyclic C{args.cyclic_order} rotations and antipodal inversion"
                        + (" with a pole pair" if args.pole_pair else "")
                        + "; exact uniform masses, analytical reduced harmonic moments, one rotational gauge fixed, independent all-moment check.")
                rule=dict(id=rid,domain="sphere",family="equal_weights",dimension=3,
                          degree=args.degree,points=len(X),quality="PI",origin="found",
                          status="proposed",author="Cubature Atlas numerical search",
                          method=method,reproduce=dict(script="code/sphere_equal_cyclic_search.py",
                                                       seed=args.seed,command=shlex.join(command)),
                          nodes=X.tolist(),weights=W.tolist())
                write_rule(args.out/(rid+".json"),rule)
                print("Accepted",rid,flush=True)
                break
        i += 1
    print("trials",i+1,"best",best,flush=True)


if __name__=="__main__":
    main()
