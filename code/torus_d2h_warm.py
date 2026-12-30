"""Warm orbit elimination in the reflection-symmetric torus Fourier basis."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from round_equal_search import torus_basis
import build_atlas as atlas

def search(q, seed, seconds, out):
    rng = np.random.default_rng(seed)
    blocks = [b for b in torus_basis(q) if b[0]%2==0]
    M = sum(len(b[3]) for b in blocks)
    deadline=time.monotonic()+seconds
    orders=np.arange(q+1)
    # Exact meridian and azimuth product, offset from reflection planes.
    nu=(q+1)//4
    nv=(q+1)//2
    P=np.array([(np.pi*(i+0.5)/(2*nu),np.pi*(j+0.5)/nv,(2+np.cos(np.pi*(j+0.5)/nv))/(2*nu*nv)) for i in range(nu) for j in range(nv)])
    def evaluate(z,jac=False):
        u,v,w=np.split(z,3)
        theta=v[:,None]*orders
        co=np.cos(theta)
        si=np.sin(theta)
        res=[]
        js=[]
        for m,C,S,rhs in blocks:
            F=co@C+si@S
            D=(-si*orders)@C+(co*orders)@S
            f=np.cos(m*u)
            df=-m*np.sin(m*u)
            res.extend((F*f[:,None]).T@w-rhs)
            if jac:
                js.append(np.c_[(F*df[:,None]*w[:,None]).T,(D*f[:,None]*w[:,None]).T,(F*f[:,None]).T])
        return np.vstack(js) if jac else np.array(res)
    def fit(S):
        k=len(S)
        z=S.T.ravel()
        lb=np.r_[np.full(2*k,-np.inf),np.full(k,1e-10)]
        ub=np.r_[np.full(2*k,np.inf),np.ones(k)]
        sol=least_squares(evaluate,z,jac=lambda z:evaluate(z,True),bounds=(lb,ub),max_nfev=150,ftol=1e-13,gtol=1e-13,xtol=1e-13,tr_solver="exact")
        return np.linalg.norm(sol.fun),sol.x.reshape(3,-1).T
    def rows(P):
        A=[]
        for u,v,w in P:
            xyz=np.array([(2+np.cos(v))*np.cos(u),(2+np.cos(v))*np.sin(u),np.sin(v)])
            xyz[abs(xyz)<1e-13]=0
            points=np.unique(np.array([xyz*np.array(s) for s in itertools.product([-1,1],repeat=3)]),axis=0)
            A.extend([list(x)+[float(w)*8*math.pi**2/len(points)] for x in points])
        return np.array(A)
    def save(P):
        A=rows(P)
        N=len(A)
        res=atlas.moment_residual("torus",q,A[:,:3],A[:,3])
        sep=cKDTree(A[:,:3]).query(A[:,:3],k=2)[0][:,1].min()
        if len(A)!=8*len(P) or res>1e-11 or sep<1e-6 or A[:,3].min()<1e-7:
            return False
        ident=f"CA-Q3-{q:02d}-{N}-PI-MSYM"
        rule=dict(id=ident,family="minimal_fully_symmetric",domain="torus",dimension=3,degree=q,points=N,quality="PI",origin="found",author="OpenAI Dot (AI-assisted), commissioned and directed by Joerg Kubitz",status="candidate",numerical_check={"moment_residual":float(res)},method="D2h Fourier moment fit by warm generic-orbit deletion from exact midpoint angular product",reproduce=dict(script="code/torus_d2h_warm.py",seed=seed,command=f"python code/torus_d2h_warm.py --degree {q} --seed {seed} --seconds {seconds} --out {out}"),nodes=A.tolist())
        (out/(ident+".json")).write_text(json.dumps(rule,indent=1)+"\n")
        print("saved",ident,res,"minw",A[:,3].min(),"sep",sep,flush=True)
        return True
    print("start",len(P)*8,np.linalg.norm(evaluate(P.T.ravel())),flush=True)
    while len(P)>M//3-2 and time.monotonic()<deadline:
        # Fold all free angles back into the fundamental region for distance ranking.
        P[:,0]=np.arcsin(abs(np.sin(P[:,0])))
        P[:,1]=np.arccos(np.cos(P[:,1]))
        ds,nearest=cKDTree(P[:,:2]).query(P[:,:2],k=2)
        starts=list(dict.fromkeys([*np.argsort(P[:,2]),*np.argsort(ds[:,1]),*rng.permutation(len(P))]))
        best=1e9
        good=None
        for i in starts:
            if time.monotonic()>deadline:
                break
            S=P.copy()
            S[nearest[i,1],2]+=S[i,2]
            S=np.delete(S,i,axis=0)
            e,Y=fit(S)
            if e<best:
                best=e
                print("trial",len(S)*8,"removed",i,"res",e,flush=True)
            if e<1e-10 and save(Y):
                good=Y
                break
        if good is None:
            break
        P=good
    print("done",len(P)*8,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--seed",type=int,default=2015)
    p.add_argument("--seconds",type=int,default=70)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    search(a.degree,a.seed,a.seconds,a.out)
