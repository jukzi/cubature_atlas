"""Warm antipodal fixed-weight shell fits by rotated source union and balanced thinning."""
import argparse
import math
import time
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve_triangular,cho_factor,cho_solve
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from round_equal_search import basis
from gap_search import _moment_arrays
from rule_io import load_rule,write_rule
import build_atlas as atlas

def project(X):
    r=np.linalg.norm(X,axis=1)
    return X*(np.clip(r,.5001,.9999)/r)[:,None]

class System:
    def __init__(self,n):
        E,_,R,ref=basis("shell",n)
        self.n=n;self.E=E
        A=solve_triangular(R.T,np.eye(len(E)),lower=True)
        self.A=A[1:,:]
        self.ref=ref
        self.M=len(E)-1
    def eval(self,X,jac=False):
        N=len(X)
        V,J=_moment_arrays(X,self.E,np.full(N,1/N),self.n,3,jac)
        R=self.A@(V.mean(axis=1)-self.ref)
        if jac:
            return R,self.A@J.reshape(len(self.E),-1)
        return R
    def columns(self,X):
        V,_=_moment_arrays(X,self.E,np.ones(len(X)),self.n,3,False)
        return self.A@(V-self.ref[:,None])

def thin(X,N,S,rng,noise=.05):
    F=S.columns(X)
    keep=np.ones(len(X),bool)
    total=F.sum(axis=1)
    norms=(F*F).sum(axis=0)
    while keep.sum()>N:
        g=norms-2*(total@F)+noise*norms.mean()*rng.random(len(X))
        g[~keep]=np.inf
        i=int(g.argmin());keep[i]=False;total-=F[:,i]
    return X[keep]

def solve(S,X,deadline,it=300):
    X=project(X)
    dam=1e-2
    best=math.inf
    eye=np.eye(S.M)
    for k in range(it):
        if time.monotonic()>deadline: break
        f,J=S.eval(X,True)
        err=float(np.linalg.norm(f))
        best=min(best,err)
        if err<2e-12:break
        H=J@J.T
        for _ in range(12):
            try:
                dy=J.T@cho_solve(cho_factor(H+dam*eye,check_finite=False),f,check_finite=False)
            except np.linalg.LinAlgError:
                dam*=5;continue
            Y=project(X-dy.reshape(X.shape))
            e=np.linalg.norm(S.eval(Y))
            if e<err:
                X=Y
                dam=max(1e-13,dam*.3)
                break
            dam*=5
        if dam>1e6:break
    err=float(np.linalg.norm(S.eval(X)))
    return X,min(best,err)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path,required=True)
    a.add_argument("--degree",type=int,default=11)
    a.add_argument("--points",nargs="+",type=int,default=[156,148,140,132])
    a.add_argument("--seed",type=int,default=4211)
    a.add_argument("--seconds",type=float,default=150)
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    source=load_rule(args.source)
    X=np.asarray(source["nodes"],float)
    assert np.max(np.abs(X[:len(X)//2]+X[len(X)//2:]))<1e-10
    base=X[:len(X)//2]
    rng=np.random.default_rng(args.seed)
    S=System(args.degree)
    D=System(source["degree"])
    deadline=time.monotonic()+args.seconds
    bestN=10**9;best=None
    aout=args.out;aout.mkdir(parents=True,exist_ok=True)
    for N in args.points:
        if N>=bestN or time.monotonic()>deadline:continue
        for attempt in range(4):
            if time.monotonic()>deadline:break
            if best is not None:
                start=thin(best,N//2,S,rng)
            elif source["degree"] >= args.degree and N <= len(X):
                start=thin(base,N//2,S,rng)
            else:
                start=np.r_[base,base@Rotation.random(random_state=rng).as_matrix()]
                if len(start)<N//2:
                    extra=rng.normal(size=(N//2-len(start),3))
                    extra=extra/np.linalg.norm(extra,axis=1)[:,None]*(.125+.875*rng.random(len(extra)))[:,None]**(1/3)
                    start=np.r_[start,extra]
                elif len(start)>N//2:
                    start=thin(start,N//2,D,rng)
                start,_=solve(D,start,min(deadline,time.monotonic()+2),it=100)
            Q,err=solve(S,start,min(deadline,time.monotonic()+22),it=450)
            # Final undamped minimum-norm correction, retaining a generous interior margin.
            for k in range(8):
                if err > 1e-4 or err < 1e-13: break
                f,J=S.eval(Q,True)
                step=np.linalg.lstsq(J,f,rcond=1e-12)[0].reshape(Q.shape)
                Y=Q-step
                rr=np.linalg.norm(Y,axis=1)
                ee=np.linalg.norm(S.eval(Y))
                if rr.min() <= .500001 or rr.max() >= .999999 or ee>=err: break
                Q,err=Y,ee
            P=np.r_[Q,-Q];W=np.full(N,atlas.VOL["shell"]/N)
            raw=atlas.moment_residual("shell",args.degree,P,W)
            print(N,attempt,err,raw,atlas.margin("shell",P),flush=True)
            if raw>3e-14 or err>1e-10 or pdist(P).min()<1e-6:continue
            rid=f"CA-H3-{args.degree:02}-{N}-PI-EQW"
            rule=dict(id=rid,domain="shell",dimension=3,degree=args.degree,points=N,quality="PI",
                      family="equal_weights",status="proposed",origin="found",author="OpenAI Codex (AI-assisted)",
                      method="Equal-mass antipodal union of independently rotated lower-degree rules, balanced thinning and moment continuation.",
                      reproduce=dict(script="code/shell_equal_margin.py",seed=args.seed,command="OPENBLAS_NUM_THREADS=1 python "+" ".join(sys.argv)),
                      nodes=P.tolist(),weights=W.tolist())
            write_rule(aout/(rid+".json"),rule)
            bestN=N;best=Q
            print("FOUND",rid,flush=True)
            break
if __name__=="__main__":main()
