"""Cube rules with full octahedral symmetry (48) and theoretical weights (family theoretical_weights).

Unknowns are only the orbit angles; weights follow from w = 8 rho / sum rho, rho = prod sin(theta) (invariant under the group).
Orbit types: (a,b,c) 48 nodes, (u,u,v) 24 nodes, (a,a,a) 8 nodes. Equations: the invariant moments, the sym. products of even
Legendre polynomials (about d^3/72 of them), so the Jacobian is (moments x 3 orbits): degree 50 solves in seconds, degree 100 in minutes.
Start: even angle lattice (i+1/2) pi/m in the positive octant, orbits with the smallest rho removed down to a target node count that
grows by a step until the system converges.

Usage:  python code/theoretical_weights_oh.py DEGREE FRAC STEP [OUTDIR]
        FRAC: start node count = FRAC * ((d+1)/2)^3, STEP: relative growth per failed try (e.g. 0.95 0.02)
Use OMP_NUM_THREADS=1.
"""
import sys,time,itertools,json
import numpy as np
import os
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);sys.path.insert(0,os.path.join(HERE,'..','tools'))
from numpy.polynomial import legendre as L
d=int(sys.argv[1]);frac=float(sys.argv[2]);step=float(sys.argv[3])
H=d//2
T=np.array([t for t in itertools.combinations_with_replacement(range(H+1),3) if sum(t)<=H and sum(t)>0])  # sorted i<=j<=k
M=len(T)
perms=np.array(list(itertools.permutations(range(3))))
def leg(x):  # P_{2n}(x) and derivative, n=0..H ; x shape (...)
    sh=x.shape; x=x.ravel(); P=np.zeros((H+1,)+x.shape); D=np.zeros_like(P)
    p0=np.ones_like(x);p1=x.copy();dp0=np.zeros_like(x);dp1=np.ones_like(x)
    seq=[(p0,dp0),(p1,dp1)]
    for n in range(1,2*H):
        pn,dn=seq[-1];pm,dm=seq[-2]
        seq.append((((2*n+1)*x*pn-n*pm)/(n+1),((2*n+1)*(pn+x*dn)-n*dm)/(n+1)))
    for n in range(H+1):
        P[n]=seq[2*n][0];D[n]=seq[2*n][1]
    return P.reshape((H+1,)+sh),D.reshape((H+1,)+sh)
# orbit types: 0:(a,b,c) 48, 1:(u,u,v) 24, 2:(a,a,a) 8
NP=[3,2,1];CNT=[48,24,8]
def coords(th,typ):
    # th: (O,3) padded; returns theta per coordinate (O,3)
    t=th.copy()
    m1=typ==1;m2=typ==2
    t[m1,1]=th[m1,0];t[m1,2]=th[m1,1]
    t[m2,1]=th[m2,0];t[m2,2]=th[m2,0]
    return t
def resid(th,typ,jac=True):
    O=len(typ);tc=coords(th,typ);x=np.cos(tc)
    P,D=leg(x)           # (H+1,O,3)
    n=np.array(CNT)[typ].astype(float)
    rho=np.prod(np.sin(tc),1)
    F=np.zeros((O,M));dF=np.zeros((O,M,3))
    for pi in perms:
        a=T[:,pi[0]];b=T[:,pi[1]];c=T[:,pi[2]]
        pa=P[a,:,0].T;pb=P[b,:,1].T;pc=P[c,:,2].T
        F+=pa*pb*pc/6
        if jac:
            dF[:,:,0]+=D[a,:,0].T*pb*pc/6;dF[:,:,1]+=pa*D[b,:,1].T*pc/6;dF[:,:,2]+=pa*pb*D[c,:,2].T/6
    S=(n*rho).sum()
    r=(n*rho)@F/S*8
    if not jac:return r
    # d x_c/d theta_c = -sin
    dFt=dF*(-np.sin(tc))[:,None,:]     # dF/dtheta_c  (O,M,3)
    drho=rho[:,None]/np.tan(tc)        # d rho/d theta_c (O,3)
    # map coordinate derivatives to params
    dFp=np.zeros((O,M,3));drp=np.zeros((O,3))
    m0=typ==0;m1=typ==1;m2=typ==2
    dFp[m0]=dFt[m0];drp[m0]=drho[m0]
    dFp[m1,:,0]=dFt[m1,:,0]+dFt[m1,:,1];dFp[m1,:,1]=dFt[m1,:,2];drp[m1,0]=drho[m1,0]+drho[m1,1];drp[m1,1]=drho[m1,2]
    dFp[m2,:,0]=dFt[m2].sum(2);drp[m2,0]=drho[m2].sum(1)
    # r = 8 sum_o n_o rho_o F_o / S ; dr/dp = 8/S [ n rho dF + n drho F ] - r * (n drho)/S
    A=(n*rho)[:,None,None]*dFp+(n[:,None]*drp)[:,None,:]*F[:,:,None]
    A=A*8/S - r[None,:,None]*((n[:,None]*drp)/S)[:,None,:]
    # columns: params (O,3) flat, drop unused params
    return r,A
def start(m,target):
    g=(np.arange(m//2,m)+.5)*np.pi/m   # positive octant angles (theta<pi/2 -> x>0)... theta in (0,pi/2)
    g=(np.arange(m//2)+.5)*np.pi/m
    orb=[]
    for i,j,k in itertools.combinations_with_replacement(range(m//2),3):
        ty=0 if (i<j<k) else (2 if i==j==k else 1)
        if ty==1:
            if i==j: p=[g[i],g[k]]        # (u,u,v)
            else: p=[g[j],g[i]]           # j==k: (b,b,a)
        elif ty==0: p=[g[i],g[j],g[k]]
        else: p=[g[i]]
        orb.append((ty,p))
    rho=np.array([np.prod(np.sin([p[0]]*(3 if t==2 else 1) if t==2 else ([p[0],p[0],p[1]] if t==1 else p))) for t,p in orb])
    order=np.argsort(-rho,kind='stable');N=0;keep=[]
    for o in order:
        c=CNT[orb[o][0]]
        if N+c>target:continue
        keep.append(o);N+=c
    keep=sorted(keep)
    typ=np.array([orb[o][0] for o in keep]);th=np.zeros((len(keep),3))
    for q,o in enumerate(keep):th[q,:len(orb[o][1])]=orb[o][1]
    return th,typ,N
def lm(th,typ,it=60):
    O=len(typ);mask=(np.arange(3)[None,:]<np.array(NP)[typ][:,None]).ravel()
    p=th.ravel()[mask].copy()
    def full(p):
        t=np.zeros(O*3);t[mask]=p;return t.reshape(O,3)
    r,A=resid(full(p),typ);lam=1e-2
    for k in range(it):
        J=A.transpose(1,0,2).reshape(M,O*3)[:,mask]
        if np.abs(r).max()<1e-14:break
        G=J.T@J;g=J.T@r;ok=False
        for _ in range(20):
            s=np.linalg.solve(G+lam*(np.diag(np.diag(G))+1e-12*np.eye(len(p))),-g)
            pn=p+s
            if (pn<=0).any() or (pn>=np.pi/2+1e-9).any(): lam*=4;continue
            rn=resid(full(pn),typ,False)
            if rn@rn<r@r:
                p=pn;r,A=resid(full(p),typ);lam=max(lam/4,1e-14);ok=True;break
            lam*=4
        if not ok:break
    return full(p),r
def expand(th,typ):
    tc=coords(th,typ);x=np.cos(tc);pts=[]
    for xo in x:
        s=set()
        for pi in perms:
            for sg in itertools.product([-1,1],repeat=3):
                s.add(tuple(np.round(np.array([xo[pi[0]],xo[pi[1]],xo[pi[2]]])*sg,14)))
        pts+=list(s)
    return np.array(pts)
if __name__=="__main__":
    import theoretical_weights as tw
    m=int(2*np.ceil(((d+1)/2)*1.02/2))   # even lattice size
    target=int(((d+1)/2)**3*frac)
    while True:
        t0=time.time();th,typ,N=start(m,target)
        th,r=lm(th,typ)
        print("cube",d,"N",N,"orbits",len(typ),"M",M,"res",np.abs(r).max(),round(time.time()-t0),flush=True)
        if np.abs(r).max()<1e-13:
            X=expand(th,typ);g=np.prod(np.sqrt(1-X**2),1);w=8*g/g.sum()
            assert len(X)==N,(len(X),N)
            out=sys.argv[4] if len(sys.argv)>4 else "rules/theoretical_weights/cube"
            meth="Weights w_i = 8 rho_i / sum_j rho_j, rho = sqrt((1-x^2)(1-y^2)(1-z^2)) (not unknowns), full octahedral symmetry, only the orbit angles solved with Levenberg-Marquardt in the invariant moments (code/theoretical_weights_oh.py)"
            print(tw.write_rule(out,"cube",d,X,w,meth,"python code/theoretical_weights_oh.py %d %s %s %s"%(d,sys.argv[2],sys.argv[3],out)),flush=True);break
        target=int(target*(1+step))+1
