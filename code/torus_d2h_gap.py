"""Positive D2h torus surface rules with Fourier moment fitting."""
import argparse
import itertools
import json
import math
from pathlib import Path
import time
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from round_equal_search import torus_basis
import build_atlas as atlas

def search(q, seed, seconds, out):
    rng = np.random.default_rng(seed)
    blocks = [b for b in torus_basis(q) if b[0]%2==0]
    M = sum(len(b[3]) for b in blocks)
    print("equations", M, flush=True)
    end = time.monotonic()+seconds
    layouts = []
    # Orbit types: generic, u=0, u=pi/2, v=0, v=pi, both fixed.
    for g in range(1, (M+2)//3+2):
        for p in range(0, 12):
            for a in range(0,5):
                dof = 3*g+2*p+a
                N = 8*g+4*p+2*a
                if M <= dof <= M+3 and N <= math.ceil(M/3)*8+8:
                    layouts.append((N,g,p,a))
    layouts.sort()
    report={}
    bestN=100000
    for attempt in range(10000):
        if time.monotonic() > end:
            break
        possible=[x for x in layouts if x[0]<bestN]
        if not possible:
            break
        # Initially emphasize the estimate; increasingly favor small layouts.
        if attempt<15:
            possible=[x for x in possible if x[0]>=math.ceil(M/3)*8-12]
        if not possible:
            continue
        N,g,p,a=possible[rng.integers(len(possible))]
        n=g+p+a
        typ=rng.integers(0,4,p)
        corners=rng.choice(4,size=a,replace=False)
        U=np.r_[np.full(g,np.nan),[0 if t==0 else np.pi/2 if t==1 else np.nan for t in typ],np.where(corners%2==0,0,np.pi/2)]
        V=np.r_[np.full(g,np.nan),[0 if t==2 else np.pi if t==3 else np.nan for t in typ],np.where(corners<2,0,np.pi)]
        iu=np.flatnonzero(np.isnan(U))
        iv=np.flatnonzero(np.isnan(V))
        nu=len(iu)
        nv=len(iv)
        orders=np.arange(q+1)
        # Randomized stratification to avoid clusters in the initial guess.
        u0=(rng.permutation(nu)+rng.uniform(.1,.9,nu))*np.pi/(2*nu)
        v0=(rng.permutation(nv)+rng.uniform(.1,.9,nv))*np.pi/nv
        p0=np.r_[u0,v0,np.full(n,1/np.sqrt(n))]
        def evaluate(z,jac=False):
            u=U.copy()
            v=V.copy()
            u[iu]=z[:nu]
            v[iv]=z[nu:nu+nv]
            h=z[nu+nv:]
            w=h*h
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
                    js.append(np.c_[(F[iu]*df[iu,None]*w[iu,None]).T,(D[iv]*f[iv,None]*w[iv,None]).T,(F*f[:,None]*(2*h[:,None])).T])
            return np.vstack(js) if jac else np.array(res)
        # LM gives an efficient isolated solve for square and tall systems.
        if len(p0)<=M:
            method="lm"
        else:
            method="trf"
        sol=least_squares(evaluate,p0,jac=lambda z:evaluate(z,True),method=method,max_nfev=220,ftol=1e-12,gtol=1e-12,xtol=1e-12)
        e=np.linalg.norm(sol.fun)
        if e<report.get(N,1e9):
            report[N]=e
            print("attempt",attempt,"N",N,"layout",g,p,a,"best",e,flush=True)
        if e>1e-11:
            continue
        z=sol.x
        U[iu]=z[:nu]
        V[iv]=z[nu:nu+nv]
        W=z[nu+nv:]**2
        rows=[]
        for u,v,w in zip(U,V,W):
            xyz=np.array([(2+np.cos(v))*np.cos(u),(2+np.cos(v))*np.sin(u),np.sin(v)])
            xyz[abs(xyz)<1e-12]=0
            points=np.unique(np.array([xyz*np.array(s) for s in itertools.product([-1,1],repeat=3)]),axis=0)
            rows.extend([list(x)+[float(w)*8*math.pi**2/len(points)] for x in points])
        A=np.array(rows)
        if len(A)!=N or A[:,3].min()<1e-8 or cKDTree(A[:,:3]).query(A[:,:3],k=2)[0][:,1].min()<1e-6:
            continue
        residual=atlas.moment_residual("torus",q,A[:,:3],A[:,3])
        print("candidate",N,"res",residual,"minw",A[:,3].min(),flush=True)
        if residual>1e-11:
            continue
        bestN=N
        ident=f"CA-Q3-{q:02d}-{N}-PI-MSYM"
        rule=dict(id=ident,family="minimal_fully_symmetric",domain="torus",dimension=3,degree=q,points=N,quality="PI",origin="found",author="OpenAI Codex (AI-assisted)",status="proposed",numerical_check={"moment_residual":float(residual)},method=f"D2h Fourier moment fit using {g} generic, {p} plane, and {a} axial orbits, with random stratified initial angles.",reproduce=dict(script="code/torus_d2h_gap.py",seed=seed,command=f"python code/torus_d2h_gap.py --degree {q} --seed {seed} --seconds {seconds} --out {out}"),nodes=A.tolist())
        (out/(ident+".json")).write_text(json.dumps(rule,indent=1)+"\n")
        print("saved",ident,flush=True)
    print("summary",report,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--seed",type=int,default=2011)
    p.add_argument("--seconds",type=int,default=100)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    search(a.degree,a.seed,a.seconds,a.out)
