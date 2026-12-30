#!/usr/bin/env python3
"""Boundary-collocated rules on the unit disk with D2 symmetry (odd degrees).

m >= n+1 (m even) equally spaced nodes with one common weight lie on the boundary circle, so the boundary carries a
positive rule of degree n. The interior consists of D2 orbits (generic, x axis, y axis, centre). The even Zernike
moments are fitted by damped minimum-norm Newton steps with positive weights (logarithmic unknowns). The first start
has about as many unknowns as equations, with the orbits spread evenly on the hemisphere over the disk by short-range
repulsion; if no such start solves, a generously sized one is used. Then orbits are removed one at a time, re-solving
from the previous solution (a generic orbit may also be traded for an axis orbit).

    python code/disk_boundary_collocated_search.py 9 11 13 --out DIR
"""
import argparse
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

from fixed_weight_design_search import disk_rows, write_rule


# state: dict kind->params ; g: (a,t) a=asin r ; ax, ay: a ; c: bool ; lw: log weights per orbit (+boundary last)
def setup(n):
    m=n+1+((n+1)%2)
    idx=[];i=0
    for mm in range(n+1):
        for k in range((n-mm)//2+1):
            if mm+2*k==0: continue
            if mm%2==0: idx.append(i)
            i+=2 if mm else 1
    idx=np.array(idx,dtype=int)
    ang=2*np.pi*np.arange(m)/m
    neq=sum(l+1 for l in range(1,n+1))
    Fb=disk_rows(n,1,np.c_[np.cos(ang),np.sin(ang)],neq,False)[0][idx].sum(1)
    return m,ang,neq,idx,Fb
def solve(n,S,env,maxit=80,patience=(15,12,0.2)):
    m,ang,neq,idx,Fb=env
    a,t,b,c,C,lw=S
    G,Ax,Ay=len(a),len(b),len(c)
    no=G+Ax+Ay+C
    mult=np.r_[np.full(G,4.),np.full(Ax,2.),np.full(Ay,2.),np.ones(C),m]
    x=np.r_[a,t,b,c,lw]
    cut=np.cumsum([G,G,Ax,Ay])
    def ev(x,jac):
        a,t,b,c,lw=np.split(x,cut); w=np.exp(lw)
        P=np.vstack((np.c_[np.sin(a)*np.cos(t),np.sin(a)*np.sin(t)],np.c_[np.sin(b),0*b],np.c_[0*c,np.sin(c)],np.zeros((C,2))))
        F,Dx,Dy=disk_rows(n,1,P,neq,jac); F=F[idx]
        V=np.hstack((F,Fb[:,None]/m))*mult
        R=np.r_[V@w,mult@w-1]
        if not jac: return R
        Dx=Dx[idx]*mult[:no];Dy=Dy[idx]*mult[:no]
        ca,sa,ct,st=np.cos(a),np.sin(a),np.cos(t),np.sin(t)
        J=np.vstack((np.hstack(((Dx[:,:G]*ca*ct+Dy[:,:G]*ca*st)*w[:G],(-Dx[:,:G]*sa*st+Dy[:,:G]*sa*ct)*w[:G],
            Dx[:,G:G+Ax]*np.cos(b)*w[G:G+Ax],Dy[:,G+Ax:G+Ax+Ay]*np.cos(c)*w[G+Ax:G+Ax+Ay],V*w)),np.r_[np.zeros(2*G+Ax+Ay),mult*w]))
        return R,J
    R=ev(x,False); cost=R@R; lam=1e-4; hist=[]
    for it in range(maxit):
        if np.abs(R).max()<4e-15: break
        R,J=ev(x,True); Gm=J@J.T; d=np.mean(np.diag(Gm))
        while True:
            H=Gm+lam*d*np.eye(len(R))
            try: p=-J.T@cho_solve(cho_factor(H,overwrite_a=True),R)
            except np.linalg.LinAlgError: lam*=10; continue
            step=min(1,0.5/max(np.abs(p).max(),1e-30))
            y=x+step*p; Rn=ev(y,False); cn=Rn@Rn
            if cn<cost: break
            lam*=8
            if lam>1e7: return None
        x,cost,R=y,cn,Rn; lam=max(lam/5,1e-13)
        hist.append(cost)
        if len(hist)>patience[0] and cost>hist[-patience[1]]*patience[2] and cost>1e-20: return None
    if np.abs(R).max()>2e-13: return None
    a,t,b,c,lw=np.split(x,cut)
    return [a,t,b,c,C,lw]
def nodes(S,env):
    m,ang=env[0],env[1]
    a,t,b,c,C,lw=S; w=np.exp(lw)*np.pi; G,Ax,Ay=len(a),len(b),len(c)
    X=[];W=[]
    for i in range(G):
        px,py=np.sin(a[i])*np.cos(t[i]),np.sin(a[i])*np.sin(t[i])
        for sx in(1,-1):
            for sy in (1,-1): X.append((sx*px,sy*py));W.append(w[i])
    for i in range(Ax):
        for s in(1,-1): X.append((s*np.sin(b[i]),0.));W.append(w[G+i])
    for i in range(Ay):
        for s in(1,-1): X.append((0.,s*np.sin(c[i])));W.append(w[G+Ax+i])
    if C: X.append((0.,0.));W.append(w[G+Ax+Ay])
    for k in range(m):
        p=(np.cos(ang[k]),np.sin(ang[k]))
        X.append(tuple(0.0 if abs(q)<1e-15 else q for q in p));W.append(w[-1])
    return np.array(X),np.array(W)
def good(S,env):
    X,W=nodes(S,env)
    return pdist(X).min()>0.15/len(X)**.5*1 and W.min()>1e-4*np.pi/len(X)
def start(n,env,factor,seed,ax=None,C=1):
    m=env[0]; eq=len(env[3])+1
    Ax=Ay=max(0,n//8) if ax is None else ax
    G=int(np.ceil((factor*eq-2*Ax-2*Ay-2)/3))
    G=max(G,1)
    i=np.arange(G)+0.5
    r=np.sin(np.pi/2*(i/G)**0.55)*(1-1.2/n)
    th=np.pi/2*((i*0.6180339887)%1)*0.94+0.047
    rng=np.random.default_rng(seed)
    a=np.arcsin(r); 
    if seed: a=a+rng.normal(0,0.3/n,G); th=th+rng.normal(0,0.3/n,G)
    rb=np.sin(np.pi/2*(np.arange(Ax)+0.6)/(Ax+0.7)); 
    total=4*G+2*Ax+2*Ay+1+m
    lw=np.full(G+Ax+Ay+C+1,-np.log(total))
    wr=np.maximum(np.cos(a),0.15); lw[:G]+=np.log(wr/wr.mean())
    return [a,th,np.arcsin(rb),np.arcsin(rb*0.98),C,lw]
def relaxed(n,G,Ax,env,seed,iters=600):
    """Start with G generic orbits and Ax orbits on each axis, spread evenly on the hemisphere z = sqrt(1-r^2):
    every point moves away from its neighbours, the mirror images and the boundary ring."""
    m,ang=env[0],env[1]; rng=np.random.default_rng(seed)
    h=np.sqrt(4*np.pi/(np.sqrt(3)*(4*G+4*Ax+1+m/2)))
    i=np.arange(G)+0.5
    z=1-i/G*0.96-0.02; ph=np.pi/2*((i*0.6180339887+rng.random())%1)
    P=np.c_[np.sqrt(1-z*z)*np.cos(ph),np.sqrt(1-z*z)*np.sin(ph),z]
    bx=(np.arange(Ax)+0.7)/(Ax+0.6)*np.pi/2; cy=bx*0.985
    ring=np.c_[np.cos(ang),np.sin(ang),0*ang]
    for it in range(iters):
        X=np.c_[np.sin(bx),0*bx,np.cos(bx)]; Y=np.c_[0*cy,np.sin(cy),np.cos(cy)]
        full=np.vstack([P*[sx,sy,1] for sx in (1,-1) for sy in (1,-1)]+[X,X*[-1,1,1],Y,Y*[1,-1,1],ring,[[0,0,1.0]]])
        Q=np.vstack((P,X,Y)); R=1.25*h
        F=np.zeros_like(Q)
        for k,near in enumerate(cKDTree(full).query_ball_point(Q,R)):
            D=Q[k]-full[near]; d=np.linalg.norm(D,axis=1); ok=d>1e-9
            F[k]=(D[ok]/d[ok,None]*((R-d[ok])/R)[:,None]).sum(0)
        Q=Q+0.25*h*(1-0.7*it/iters)*F; Q[:,2]=np.maximum(Q[:,2],0.3*h); Q/=np.linalg.norm(Q,axis=1)[:,None]
        P=Q[:G].copy(); P[:,:2]=np.maximum(np.abs(P[:,:2]),0.3*h); P/=np.linalg.norm(P,axis=1)[:,None]
        bx=np.sort(np.arctan2(np.abs(Q[G:G+Ax,0]),Q[G:G+Ax,2])); cy=np.sort(np.arctan2(np.abs(Q[G+Ax:,1]),Q[G+Ax:,2]))
    a=np.arccos(P[:,2]); t=np.arctan2(P[:,1],P[:,0])
    lw=np.full(G+2*Ax+2,-np.log(4*G+4*Ax+1+m))
    wr=np.maximum(np.cos(a),0.15); lw[:G]+=np.log(wr/wr.mean())
    return [a,t,bx,cy,1,lw]
def even_start(n,env,budget):
    """First solvable evenly spread start, from the smallest size upwards."""
    t0=time.time()
    for factor in (1.0,1.02,1.04,1.06,1.08,1.1,1.16):
        for Ax,seed in ((n//8,0),(n//8,1),(n//10,2),(n//6,3)):
            if time.time()-t0>budget: return None
            G=max(1,int(np.ceil((factor*(len(env[3])+1)-4*Ax-2)/3)))
            S=solve(n,relaxed(n,G,Ax,env,seed),env,400,(80,60,0.5))
            if S is not None and good(S,env): return S,seed
    return None
def removals(S,env):
    a,t,b,c,C,lw=S; G,Ax,Ay=len(a),len(b),len(c)
    X,W=nodes(S,env)
    D=cdist(X,X); np.fill_diagonal(D,np.inf); near=D.min(1)
    reps=[4*i for i in range(G)]+[4*G+2*i for i in range(Ax+Ay)]+([4*G+2*Ax+2*Ay] if C else [])
    score=np.exp(lw[:-1])*(1+0)
    order=list(np.argsort(score))[:12]+list(np.argsort(near[reps]))[:12]+list(range(len(reps)))[::max(1,len(reps)//40)]+list(range(G,len(reps)))
    seen=[]
    for k in order:
        if k not in seen: seen.append(int(k))
    def drop(S,k):
        a,t,b,c,C,lw=S
        lw=np.delete(lw,k)
        if k<G: a,t=np.delete(a,k),np.delete(t,k)
        elif k<G+Ax: b=np.delete(b,k-G)
        elif k<G+Ax+Ay: c=np.delete(c,k-G-Ax)
        else: C=0
        return [a,t,b,c,C,lw]
    for k in seen: yield drop(S,k)
    # trade a generic orbit for an axis orbit (2 nodes less)
    if G:
        for k in seen[:16]:
            if k<G:
                axis=abs(np.sin(t[k]))<0.71
                S2=drop(S,k); val=a[k]
                S2[2 if axis else 3]=np.r_[S2[2 if axis else 3],val]
                S2[5]=np.insert(S2[5],len(S2[0])+(len(S2[2])-1 if axis else len(S2[2])+len(S2[3])-1),lw[k])
                yield S2
def descend(n,S,env,t0,budget):
    while time.time()-t0<budget:
        for T in removals(S,env):
            T=solve(n,T,env,60)
            if T is not None and good(T,env): S=T; break
            if time.time()-t0>budget: break
        else: break
    return S
def search(n,budget):
    env=setup(n); t0=time.time(); best=None
    found=even_start(n,env,budget)
    if found:
        S,seed=found; S=descend(n,S,env,time.time(),budget)
        return nodes(S,env),(len(S[0]),len(S[2]),len(S[3]),S[4],seed)
    plans=[(f,seed,ax,C) for seed in (0,1,2,3) for f in (1.15,1.3) for ax in (n//8,n//5+1,max(1,n//12),n//4+1) for C in (1,0)]
    for f,seed,ax,C in plans:
        if best and time.time()-t0>budget: break
        if time.time()-t0>3*budget: break
        S=solve(n,start(n,env,f,seed,ax,C),env,150)
        if S is None or not good(S,env): continue
        S=descend(n,S,env,t0 if best is None else time.time(),budget if best is None else budget/4)
        X,W=nodes(S,env)
        if best is None or len(X)<len(best[0][0]): best=((X,W),(len(S[0]),len(S[2]),len(S[3]),S[4],seed))
    return best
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
