#!/usr/bin/env python3
"""Boundary-collocated rules on the unit disk with D2 symmetry (odd degrees).

m >= n+1 (m even) equally spaced nodes with one common weight lie on the boundary circle, so the boundary carries a
positive rule of degree n. The interior consists of D2 orbits (generic, x axis, y axis, centre). The even Zernike
moments are fitted by damped minimum-norm Newton steps with positive weights (logarithmic unknowns); orbit counts are
tried by increasing node number with four starts each.

    python code/disk_boundary_collocated_search.py 9 11 13 --out DIR
"""
import argparse
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist

from fixed_weight_design_search import disk_rows, write_rule


def solve(n,G,Ax,Ay,C,seed,maxit=150):
    m=n+1+((n+1)%2)
    neq=sum(l+1 for l in range(1,n+1))
    def even_idx():
        out=[];i=0
        # row order of d2.rows: by m, then k, cos before sin
        for mm in range(n+1):
            for k in range((n-mm)//2+1):
                if mm+2*k==0: continue
                if mm%2==0: out.append(i)
                i+=2 if mm else 1
        return out
    idx=np.array(even_idx(),dtype=int)
    ang=2*np.pi*np.arange(m)/m
    B=np.c_[np.cos(ang),np.sin(ang)]
    Fb=disk_rows(n,1,B,neq,False)[0][idx].sum(1)
    rng=np.random.default_rng(seed)
    i=np.arange(G)+0.5
    r=np.sqrt(i/max(G,1))*0.93; th=np.pi/2*((i*0.618+0.3)%1)*0.9+0.08
    ra=(np.arange(Ax)+0.6)/(Ax+0.4)*0.9; rb=(np.arange(Ay)+0.4)/(Ay+0.4)*0.9
    u=np.r_[np.arcsin(r),th,np.arcsin(ra),np.arcsin(rb)]
    if seed: u=u+rng.normal(0,0.12,u.shape)
    total=4*G+2*Ax+2*Ay+C+m
    mult=np.r_[np.full(G,4.),np.full(Ax,2.),np.full(Ay,2.),np.ones(C),m]
    v=np.full(len(mult),-np.log(total))
    if seed: v+=rng.normal(0,0.2,v.shape)
    no=G+Ax+Ay+C
    def ev(x,jac):
        u=x[:len(u0)]; w=np.exp(x[len(u0):])
        a=u[:G];t=u[G:2*G];b=u[2*G:2*G+Ax];c=u[2*G+Ax:]
        P=np.vstack((np.c_[np.sin(a)*np.cos(t),np.sin(a)*np.sin(t)],np.c_[np.sin(b),0*b],np.c_[0*c,np.sin(c)],np.zeros((C,2))))
        F,Dx,Dy=disk_rows(n,1,P,neq,jac); F=F[idx]
        V=np.hstack((F,Fb[:,None]/m))*mult
        res=V@w
        tot=mult@w-1
        R=np.r_[res,tot]
        if not jac: return R
        Dx=Dx[idx]*mult[:no];Dy=Dy[idx]*mult[:no]
        ca,sa,ct,st=np.cos(a),np.sin(a),np.cos(t),np.sin(t)
        Ja=(Dx[:,:G]*ca*ct+Dy[:,:G]*ca*st)*w[:G]
        Jt=(-Dx[:,:G]*sa*st+Dy[:,:G]*sa*ct)*w[:G]
        Jb=Dx[:,G:G+Ax]*np.cos(b)*w[G:G+Ax]
        Jc=Dy[:,G+Ax:G+Ax+Ay]*np.cos(c)*w[G+Ax:G+Ax+Ay]
        J=np.vstack((np.hstack((Ja,Jt,Jb,Jc,V*w)),np.r_[np.zeros(len(u)),mult*w]))
        return R,J
    u0=u
    x=np.r_[u,v]; lam=1e-3
    R=ev(x,False); cost=R@R; hist=[]
    for it in range(maxit):
        R,J=ev(x,True); Gm=J@J.T; d=np.mean(np.diag(Gm))
        while True:
            H=Gm+lam*d*np.eye(len(R))
            try: p=-J.T@cho_solve(cho_factor(H),R)
            except np.linalg.LinAlgError: lam*=10; continue
            step=min(1,0.5/max(np.abs(p).max(),1e-30))
            y=x+step*p; Rn=ev(y,False); cn=Rn@Rn
            if cn<cost: break
            lam*=8
            if lam>1e7: return None
        x,cost=y,cn; lam=max(lam/5,1e-12)
        if np.abs(Rn).max()<3e-15: break
        hist.append(cost)
        if len(hist)>30 and cost>hist[-25]*0.3 and cost>1e-18: return None
    if np.abs(ev(x,False)).max()>1e-13: return None
    u=x[:len(u0)];w=np.exp(x[len(u0):])
    a=u[:G];t=u[G:2*G];b=u[2*G:2*G+Ax];c=u[2*G+Ax:]
    X=[];W=[]
    for i in range(G):
        px,py=np.sin(a[i])*np.cos(t[i]),np.sin(a[i])*np.sin(t[i])
        for sx in(1,-1):
            for sy in (1,-1): X.append((sx*px,sy*py));W.append(w[i])
    for i in range(Ax):
        for s in(1,-1): X.append((s*np.sin(b[i]),0.));W.append(w[G+i])
    for i in range(Ay):
        for s in(1,-1): X.append((0.,s*np.sin(c[i])));W.append(w[G+Ax+i])
    if C: X.append((0.,0.));W.append(w[no-1])
    for k in range(m):
        p=np.cos(ang[k]),np.sin(ang[k])
        p=tuple(0.0 if abs(q)<1e-15 else q for q in p)
        X.append(p);W.append(w[-1])
    X=np.array(X);W=np.array(W)*np.pi
    if pdist(X).min()<0.3/len(X)**.5 or W.min()<1e-3*np.pi/len(X): return None
    return X,W
def search(n,budget=600):
    m=n+1+((n+1)%2)
    eq=sum(1 for mm in range(0,n+1,2) for k in range((n-mm)//2+1))  # includes constant
    cands=[]
    gmax=eq
    for G in range(0,gmax):
        for Ax in range(0,n//2+2):
            for Ay in range(0,n//2+2):
                for C in (0,1):
                    unk=3*G+2*Ax+2*Ay+C+1
                    if unk<eq-1 or unk>eq*1.3+4: continue
                    cands.append((4*G+2*Ax+2*Ay+C+m,abs(Ax-Ay),unk,G,Ax,Ay,C))
    cands.sort()
    t0=time.time()
    for N,_,unk,G,Ax,Ay,C in cands:
        for seed in (0,1,2,3):
            res=solve(n,G,Ax,Ay,C,seed)
            if res: return res,(G,Ax,Ay,C,seed)
            if time.time()-t0>budget: return None
    return None
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degrees", type=int, nargs="+")
    parser.add_argument("--budget", type=float, default=600.0, help="seconds per degree")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for degree in args.degrees:
        if degree % 2 == 0:
            parser.error("odd degrees only; an odd rule also covers the even degree below")
        result = search(degree, args.budget)
        if result is None:
            print(degree, "not found", flush=True)
            continue
        (X, W), (G, Ax, Ay, C, seed) = result
        ident = f"CA-B2-{degree:02d}-{len(X)}-PI-SBP"
        rule = dict(id=ident, family="boundary_collocated", domain="disk", dimension=2, degree=degree, points=len(X),
                    quality="PI", origin="found", status="proposed",
                    method=f"D2 orbits ({G} generic, {Ax}+{Ay} on the axes, centre {C}) inside an equally spaced boundary ring.",
                    reproduce=dict(script="code/disk_boundary_collocated_search.py", seed=seed,
                                   command="python code/disk_boundary_collocated_search.py " + shlex.join(sys.argv[1:])),
                    nodes=X.tolist(), weights=W.tolist())
        write_rule(args.out / (ident + ".json"), rule)
        print(degree, len(X), (G, Ax, Ay, C, seed), flush=True)


if __name__ == "__main__":
    main()
