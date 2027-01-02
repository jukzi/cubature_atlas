"""Fully symmetric cube cubature with fixed theoretical weights and zero-coordinate strata."""
import argparse
import itertools
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import eval_legendre
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from rule_io import write_rule
import build_atlas as atlas

# Each tuple gives the parameter for each positive coordinate, -1 means zero.
TYPES = ((-1,-1,-1), (0,-1,-1), (0,0,-1), (0,0,0),
         (0,1,-1), (0,0,1), (0,1,2))
COUNTS = (1,6,12,8,24,24,48)
PARAMS = (0,1,1,1,2,2,3)
PERMS = tuple(itertools.permutations(range(3)))


def layouts(cap, equations):
    """Enumerate finite orbit structures, including every zero-coordinate stratum."""
    def walk(k, left, prefix, unknowns):
        if k == len(TYPES):
            if unknowns >= equations:
                yield tuple(prefix)
            return
        maximum=min(left//COUNTS[k],1) if k == 0 else left//COUNTS[k]
        for n in range(maximum+1):
            yield from walk(k+1,left-n*COUNTS[k],prefix+[n],unknowns+n*PARAMS[k])
    return walk(0,cap,[],0)


class System:
    def __init__(self, degree, layout):
        self.k = np.array([a for a in itertools.combinations_with_replacement(range(degree//2+1),3)
                           if 0 < sum(a) <= degree//2])*2
        self.orbits=[i for i,n in enumerate(layout) for _ in range(n)]
        self.count=np.array([COUNTS[i] for i in self.orbits])
        self.B=[]
        start=0
        for i in self.orbits:
            self.B.append([start+j if j >= 0 else -1 for j in TYPES[i]])
            start+=PARAMS[i]
        self.B=np.array(self.B)
        self.nvar=start
        self.mask=self.B>=0
        self.A=np.zeros((len(self.orbits),3,start))
        for i,j in zip(*np.where(self.mask)):
            self.A[i,j,self.B[i,j]]=1
        self.ki=np.array([self.k[:,p] for p in PERMS])
        self.size=int(self.count.sum())

    def xyz(self,t):
        th=np.where(self.mask,t[np.maximum(self.B,0)],np.pi/2)
        return np.where(self.mask,np.cos(th),0.)

    def resjac(self,t):
        x=self.xyz(t)
        s=np.sqrt(1-x*x)
        rho=np.prod(s,axis=1)
        w=self.count*rho
        w/=w.sum()
        # all permutations of the representative moment, with analytic derivatives
        F=np.zeros((len(w),len(self.k)))
        G=np.zeros((len(w),len(self.k),3))
        for q in self.ki:
            p=eval_legendre(q[None,:,:],x[:,None,:])
            # d/dtheta P_n(cos theta) = n*(x*P_n-P_{n-1})/sin theta
            dp=q[None,:,:]*(x[:,None,:]*p-eval_legendre(np.maximum(q-1,0)[None,:,:],x[:,None,:]))/s[:,None,:]
            F+=np.prod(p,axis=2)/6
            for j in range(3):
                G[:,:,j]+=dp[:,:,j]*p[:,:,(j+1)%3]*p[:,:,(j+2)%3]/6
        r=w@F
        jac=np.einsum("omn,onv,o->mv",G+(F-r[None,:])[:,:,None]*(x/s)[:,None,:],self.A,w)
        return r,jac

    def expand(self,t):
        out=[]
        for x in self.xyz(t):
            out.extend(sorted(set(tuple(x[list(p)]*np.array(g)) for p in PERMS for g in itertools.product((-1,1),repeat=3))))
        X=np.array(out)
        rho=np.prod(np.sqrt(1-X*X),axis=1)
        return X,8*rho/rho.sum()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--max-points",type=int,required=True)
    p.add_argument("--seconds",type=float,default=60)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not 3 <= a.degree <= 15 or a.max_points < 1 or a.seconds <= 0:
        p.error("degree must be 3–15, with positive count and budget")
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    m=sum(1 for i in itertools.combinations_with_replacement(range(a.degree//2+1),3) if 0<sum(i)<=a.degree//2)
    candidates=sorted(layouts(a.max_points,m),key=lambda l:(sum(n*k for n,k in zip(l,COUNTS)), -sum(n*k for n,k in zip(l,PARAMS))))
    if not candidates:
        print("No orbit layouts")
        return
    print(len(candidates),"layouts",m,"moments",flush=True)
    if a.degree >= 11:
        # Compact layouts are often overdetermined in individual mixed moments,
        # so first seek a valid near-cap incumbent, then try smaller structures.
        def priority(l):
            n=sum(i*j for i,j in zip(l,COUNTS))
            mixed=min(l[4],2)+min(l[5],3)+min(l[6],1)
            diversity=sum(bool(v) for v in l[1:])
            return -n, -mixed, -diversity, rng.random()
        candidates.sort(key=priority)
    best=a.max_points+1
    stats={}
    # round-robin randomized starts prevent spending all time on one impossible layout
    for attempt in range(20):
        if a.degree >= 11 and attempt:
            rng.shuffle(candidates)
        for l in candidates:
            if time.monotonic()>=end:
                print("Best failed residuals by N:",stats,flush=True)
                return
            s=System(a.degree,l)
            if s.size>=best:
                continue
            t=rng.uniform(.25,1.48,size=s.nvar)
            try:
                sol=least_squares(lambda t:s.resjac(t)[0],t,jac=lambda t:s.resjac(t)[1],
                                  bounds=(1e-4,np.pi/2-1e-4),max_nfev=100,ftol=1e-12,gtol=1e-14,xtol=1e-13)
            except ValueError:
                continue
            err=max(abs(sol.fun))
            stats[s.size]=min(stats.get(s.size,float("inf")),err)
            if err>1e-13:
                continue
            X,W=s.expand(sol.x)
            sep=cKDTree(X).query(X,k=2)[0][:,1].min()
            if len(W)!=s.size or sep<1e-5 or atlas.moment_residual("cube",a.degree,X,W)>atlas.RES_TOL:
                continue
            best=s.size
            rid=f"CA-C3-{a.degree:02d}-{best}-PI-STW"
            rule=dict(id=rid,domain="cube",degree=a.degree,dimension=3,points=best,
                      family="symmetric_theoretical_weights",quality="PI",symmetry="full",origin="found",
                      status="proposed",method=f"Full O_h zero-coordinate and repeated-coordinate orbit layout {l}; prescribed density weights, invariant even Legendre moment fit.",
                      reproduce=dict(script="code/cube_theoretical_orbit_layout.py",seed=a.seed,command=shlex.join(["python","code/cube_theoretical_orbit_layout.py",*sys.argv[1:]])),
                      nodes=X.tolist(),weights=W.tolist())
            a.out.mkdir(parents=True,exist_ok=True)
            write_rule(a.out/(rid+".json"),rule)
            print("Accepted",rid,"layout",l,"residual",err,"minsep",sep,"margin",atlas.margin("cube",X),flush=True)
    print("Best failed residuals by N:",stats,flush=True)


if __name__=="__main__":
    main()
