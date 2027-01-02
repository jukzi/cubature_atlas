"""Refit shell interior octahedral orbits with the existing spherical facets fixed."""
import argparse
import functools
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from shell_boundary_warm import radial, spherical_moment, exponents, directions, shape, counts, PERMS
from rule_io import load_rule, write_rule
from atlas_symmetry import rule_symmetry_key
from boundary_check import is_boundary_collocated
import build_atlas as atlas

@njit(cache=True)
def orbit_basis(S, t, E):
    K, M = len(S), len(E)
    V = np.zeros((M,K))
    G = np.zeros((M,K,4))
    for j in range(K):
        for i in range(M):
            d = E[i,0]+E[i,1]+E[i,2]
            for p in range(len(PERMS)):
                s = S[j, PERMS[p]]
                term = 1.
                for k in range(3):
                    term *= s[k]**E[i,k]
                V[i,j] += term * t[j]**d
                if d:
                    G[i,j,0] += d*term*t[j]**(d-1)
                for k in range(3):
                    if E[i,k]:
                        grad = E[i,k]*s[k]**(E[i,k]-1)
                        for l in range(3):
                            if l != k:
                                grad *= s[l]**E[i,l]
                        G[i,j,1+PERMS[p,k]] += grad*t[j]**d
    return V/6., G/6.

def classify(s):
    if s[1] < 1e-10:
        return 1
    if s[0] < 1e-10 and abs(s[1]-s[2]) < 1e-10:
        return 2
    if s[2]-s[0] < 1e-10:
        return 3
    if s[0] < 1e-10:
        return 4
    if min(abs(s[1]-s[0]), abs(s[2]-s[1])) < 1e-10:
        return 5
    return 6

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--degree", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--seconds", default=60, type=float)
    parser.add_argument("--out", required=True, type=Path)
    opt = parser.parse_args()
    src = load_rule(opt.source)
    E = np.array(exponents(opt.degree), dtype=np.int64)
    @functools.lru_cache(None)
    def moment(e):
        e = tuple(map(int, e))
        return float(radial(sum(e))*spherical_moment(e))
    target = np.array([moment(tuple(e)) for e in E])
    gram = np.array([[np.mean([moment(tuple(e+f[ix])) for ix in PERMS]) for f in E] for e in E])
    wh = np.linalg.solve(np.linalg.cholesky(gram), np.eye(len(E)))
    groups = {}
    for x,w in zip(src["nodes"],src["weights"]):
        t = np.dot(x,x)
        s = np.sort(np.asarray(x)**2/t)
        key = tuple(np.round(np.r_[t,s],11))
        if key not in groups:
            groups[key] = [t,s,0.,0]
        groups[key][2] += w/atlas.VOL["shell"]
        groups[key][3] += 1
    P = []
    for t,s,m,k in groups.values():
        typ = classify(s)
        assert k == counts[typ], (k, typ, s)
        boundary = abs(t-.25)<1e-10 or abs(t-1)<1e-10
        if boundary:
            t = .25 if abs(t-.25)<1e-10 else 1.
        if typ == 4:
            s = np.asarray(shape(typ, s[1]))
        elif typ == 5:
            aa = s[0] if abs(s[0]-s[1])<1e-10 else s[1]
            s = np.asarray(shape(typ, aa))
        elif typ < 4:
            s = np.asarray(shape(typ))
        P.append([t,*s,m,typ,boundary,k])
    P = np.asarray(P)
    orbit_basis(P[:,1:4],P[:,0],E)
    deadline=time.monotonic()+opt.seconds
    opt.out.mkdir(exist_ok=True,parents=True)

    def fit(S, stop):
        S=S.copy()
        idx=np.flatnonzero(S[:,6]==0)
        coeff=[]
        ang=[]
        for i in idx:
            typ=int(S[i,5])
            s=np.sort(S[i,1:4])
            if typ==4:
                ang.append(s[1])
                coeff.append((i,typ,1))
            elif typ==5:
                ang.append(s[0] if abs(s[0]-s[1])<1e-10 else s[1])
                coeff.append((i,typ,1))
            elif typ==6:
                ang.extend([s[0],s[1]/(1-s[0])])
                coeff.append((i,typ,2))
        nt=len(idx)
        na=len(ang)
        nn=len(S)
        q=np.r_[S[:,4],S[idx,0],ang]
        lo=np.r_[np.full(nn,1e-10),np.full(nt,.25000001),np.full(na,1e-6)]
        hi=np.r_[np.ones(nn),np.full(nt,.99999999),np.full(na,.499999)]
        def decode(q,jac=False):
            t=S[:,0].copy()
            t[idx]=q[nn:nn+nt]
            s=S[:,1:4].copy()
            angles=q[nn+nt:]
            pos=0
            ds=[]
            for i,typ,k in coeff:
                a=angles[pos]
                if typ==4:
                    s[i]=shape(typ,a)
                    ds.append((i,[1,-1,0]))
                elif typ==5:
                    s[i]=shape(typ,a)
                    ds.append((i,[1,1,-2]))
                else:
                    b=angles[pos+1]
                    s[i]=shape(typ,a,b)
                    ds.extend([(i,[1,-b,b-1]),(i,[0,1-a,a-1])])
                pos+=k
            return t,s,q[:nn],ds
        def ev(q,jac=False):
            t,s,m,ds=decode(q)
            V,G=orbit_basis(s,t,E)
            e=wh@(V@m-target)
            if jac:
                J=np.column_stack([V,G[:,idx,0]*m[idx]]+
                       [G[:,i,1:]@np.array(grad)*m[i] for i,grad in ds])
                return e,wh@J
            return e
        q=np.clip(q,lo+1e-11,hi-1e-11)
        e=ev(q)
        lam=1e-5
        for _ in range(350):
            if np.linalg.norm(e)<3e-13 or time.monotonic()>stop:
                break
            e,J=ev(q,True)
            H=J@J.T
            scale=max(np.mean(np.diag(H)),1e-12)
            di=np.diag_indices_from(H)
            for _ in range(12):
                h=H.copy()
                h[di]+=lam*scale
                try:
                    step=J.T@cho_solve(cho_factor(h,check_finite=False),e,check_finite=False)
                except np.linalg.LinAlgError:
                    lam*=5
                    continue
                q1=np.clip(q-step,lo+1e-11,hi-1e-11)
                e1=ev(q1)
                if np.linalg.norm(e1)<np.linalg.norm(e):
                    q,e=q1,e1
                    lam=max(1e-13,lam*.3)
                    break
                lam*=5
            else:
                break
        error=np.linalg.norm(e)
        print("fit",int(S[:,7].sum()),error,flush=True)
        if error>1e-10:
            return None
        t,s,m,_=decode(q)
        S[:,:5]=np.c_[t,s,m]
        return S
    def save(S):
        X=[]
        W=[]
        for t,x,y,z,m,typ,b,k in S:
            v=directions(np.array([x,y,z]))*math.sqrt(t)
            if len(v)!=k:
                return False
            X.extend(v)
            W.extend([m*atlas.VOL["shell"]/k]*len(v))
        X,W=np.asarray(X),np.asarray(W)
        n=len(X)
        rid=f"CA-H3-{opt.degree:02d}-{n}-PI-SBP"
        repro=src["reproduce"]
        rec=dict(id=rid,domain="shell",dimension=3,degree=opt.degree,points=n,
                 quality="PI",family="boundary_collocated",status="proposed",origin="found",
                 author="ChatGPT (AI-assisted)",
                 method="Full signed-permutation interior orbit elimination with fixed independent positive spherical trace supports. "+src["method"],
                 reproduce=dict(script="code/shell_boundary_reduce.py",
                    seed=repro.get("seed") if repro.get("seed") is not None else opt.seed,
                    command=repro["command"]+" && python code/shell_boundary_reduce.py "+shlex.join(sys.argv[1:])),
                 nodes=X.tolist(),weights=W.tolist())
        res=atlas.moment_residual("shell",opt.degree,X,W)
        sep=pdist(X).min()
        if res>atlas.RES_TOL or W.min()<=0 or sep<1e-5:
            return False
        if not is_boundary_collocated("shell",X,W,opt.degree,rule_symmetry_key(rec)):
            return False
        write_rule(opt.out/(rid+".json"),rec)
        print("ACCEPT",rid,res,W.min(),sep,flush=True)
        return True
    while time.monotonic()<deadline:
        idx=np.flatnonzero(P[:,6]==0)
        order=idx[np.argsort(P[idx,4]/P[idx,7])]
        success=False
        for i in order[:10]:
            Q=np.delete(P,i,axis=0)
            Q[:,4]/=Q[:,4].sum()
            new=fit(Q,min(deadline,time.monotonic()+10))
            if new is not None and save(new):
                P=new
                success=True
                break
        if not success:
            break

if __name__=="__main__":
    main()
