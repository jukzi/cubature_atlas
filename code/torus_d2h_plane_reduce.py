"""Promote nearly boundary orbit angles to exact reflection planes."""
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

def search(path,q,seed,seconds,out):
    rng=np.random.default_rng(seed)
    old=json.loads(path.read_text())
    A=np.array(old["nodes"],dtype=float)
    P=[]
    for row in A:
        xyz=abs(row[:3])
        u=np.arctan2(xyz[1],xyz[0])
        v=np.arctan2(xyz[2],np.hypot(*xyz[:2])-2)
        p=np.array([u,v,row[3]/(8*math.pi**2)])
        if any(np.linalg.norm(p[:2]-s[:2])<1e-10 for s in P):
            continue
        multiplicity=2**sum(xyz>1e-12)
        p[2]*=multiplicity
        P.append(p)
    P=np.array(P)
    blocks=[b for b in torus_basis(q) if b[0]%2==0]
    M=sum(len(b[3]) for b in blocks)
    end=time.monotonic()+seconds
    orders=np.arange(q+1)
    def fit(S,fix):
        iu=np.flatnonzero(~fix[:,0])
        iv=np.flatnonzero(~fix[:,1])
        nu,nv=len(iu),len(iv)
        p0=np.r_[S[iu,0],S[iv,1],np.sqrt(S[:,2])]
        def eval(z,jac=False):
            u,v=S[:,:2].T.copy()
            u[iu]=z[:nu]
            v[iv]=z[nu:nu+nv]
            h=z[nu+nv:]
            w=h*h
            theta=v[:,None]*orders
            co=np.cos(theta)
            si=np.sin(theta)
            res=[]
            js=[]
            for m,C,S0,rhs in blocks:
                F=co@C+si@S0
                D=(-si*orders)@C+(co*orders)@S0
                f=np.cos(m*u)
                df=-m*np.sin(m*u)
                res.extend((F*f[:,None]).T@w-rhs)
                if jac:
                    js.append(np.c_[(F[iu]*df[iu,None]*w[iu,None]).T,(D[iv]*f[iv,None]*w[iv,None]).T,(F*f[:,None]*(2*h[:,None])).T])
            return np.vstack(js) if jac else np.array(res)
        sol=least_squares(eval,p0,jac=lambda z:eval(z,True),method="lm" if len(p0)<=M else "trf",max_nfev=250,ftol=1e-13,gtol=1e-13,xtol=1e-13)
        z=sol.x
        S[iu,0]=z[:nu]
        S[iv,1]=z[nu:nu+nv]
        S[:,2]=z[nu+nv:]**2
        return np.linalg.norm(sol.fun),S
    def save(S,fix):
        A=[]
        for u,v,w in S:
            xyz=np.array([(2+np.cos(v))*np.cos(u),(2+np.cos(v))*np.sin(u),np.sin(v)])
            xyz[abs(xyz)<1e-12]=0
            points=np.unique(np.array([xyz*np.array(s) for s in itertools.product([-1,1],repeat=3)]),axis=0)
            A.extend([list(x)+[float(w)*8*math.pi**2/len(points)] for x in points])
        A=np.array(A)
        N=len(A)
        expected=sum(2**(3-int(f[0])-int(f[1])) for f in fix)
        res=atlas.moment_residual("torus",q,A[:,:3],A[:,3])
        sep=cKDTree(A[:,:3]).query(A[:,:3],k=2)[0][:,1].min()
        if N!=expected or res>1e-11 or sep<1e-6 or A[:,3].min()<1e-7:
            return False
        ident=f"CA-Q3-{q:02d}-{N}-PI-MSYM"
        rule=dict(id=ident,family="minimal_fully_symmetric",domain="torus",dimension=3,degree=q,points=N,quality="PI",origin="found",author="OpenAI Dot (AI-assisted), commissioned and directed by Joerg Kubitz",status="candidate",numerical_check={"moment_residual":float(res)},method="D2h warm exact reflection-plane orbit reduction; "+old["method"],reproduce=dict(script="code/torus_d2h_plane_reduce.py",seed=[old["reproduce"]["seed"],seed],command=old["reproduce"]["command"]+f" && python code/torus_d2h_plane_reduce.py --from-rule {path} --degree {q} --seed {seed} --seconds {seconds} --out {out}"),nodes=A.tolist())
        (out/(ident+".json")).write_text(json.dumps(rule,indent=1)+"\n")
        print("saved",ident,res,"minw",A[:,3].min(),"sep",sep,flush=True)
        return True
    fix=np.isclose(P[:,:2],0,atol=1e-12)|np.isclose(P[:,:2],np.array([np.pi/2,np.pi]),atol=1e-12)
    while time.monotonic()<end:
        P[:,0]=np.arcsin(abs(np.sin(P[:,0])))
        P[:,1]=np.arccos(np.cos(P[:,1]))
        edge=np.array([np.pi/2,np.pi])
        distances=np.minimum(P[:,:2],edge-P[:,:2])
        distances[fix]=np.inf
        good=None
        best=1e9
        for idx in np.argsort(distances.ravel()):
            if time.monotonic()>end or np.isinf(distances.ravel()[idx]):
                break
            i,j=np.unravel_index(idx,fix.shape)
            S=P.copy()
            f=fix.copy()
            f[i,j]=True
            S[i,j]=0 if S[i,j]<edge[j]/2 else edge[j]
            err,R=fit(S,f)
            if err<best:
                best=err
                print("trial",i,j,"size",sum(2**(3-int(a)-int(b)) for a,b in f),"res",err,flush=True)
            if err<1e-10 and save(R,f):
                good=R,f
                break
        if good is None:
            break
        P,fix=good

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-rule",type=Path,required=True)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--seed",type=int,default=20151)
    p.add_argument("--seconds",type=int,default=70)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    search(a.from_rule,a.degree,a.seed,a.seconds,a.out)
