#!/usr/bin/env python3
"""Equal-weight and theoretical-weight rules on the unit sphere and the unit disk.

The weights are prescribed (sphere: equal, which is also the theoretical density; disk: equal or proportional to
sqrt(1 - r^2), the density of nodes spread evenly in angle coordinates), so only the nodes are unknown.  Damped minimum-norm Newton steps (Cholesky of J J^T) on the orthonormal
spherical harmonics or Zernike polynomials; disk nodes are the projection of points on a hemisphere and therefore never
leave the disk.  Odd degrees use antipodal pairs.  On the disk, nodes are removed one at a time from a solved rule
(closest first) and nearly coincident nodes are pushed apart and re-solved.

    python code/fixed_weight_design_search.py --domain sphere --weights equal 41 42 43 --out DIR
    python code/fixed_weight_design_search.py --domain disk --weights theoretical 22 23 --out DIR
"""
import argparse
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist
from scipy.special import eval_jacobi, roots_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import write_rule

try:
    import numba as nb
except ImportError:  # the kernels also run as plain (slow) Python
    class nb:
        @staticmethod
        def njit(**kwargs):
            return lambda function: function


@nb.njit(cache=True)
def sphere_rows(t,step,X,neq,jac):
    n=len(X)
    F=np.zeros((neq,n)); A=np.zeros((neq,n if jac else 0)); B=np.zeros((neq,n if jac else 0))
    P=np.zeros((t+1,t+1))
    for i in range(n):
        x,y,z=X[i]; s=np.sqrt(x*x+y*y); s=max(s,1e-12); ph=np.arctan2(y,x)
        P[0,0]=1.0
        for m in range(1,t+1):
            P[m,m]=P[m-1,m-1]*s*np.sqrt((2*m+1)/(2*m))
        for m in range(t):
            P[m+1,m]=z*np.sqrt(2*m+3.0)*P[m,m]
            for l in range(m+2,t+1):
                a=np.sqrt((4.0*l*l-1)/(l*l-m*m)); b=np.sqrt(((l-1.0)**2-m*m)/(4.0*(l-1)**2-1))
                P[l,m]=a*(z*P[l-1,m]-b*P[l-2,m])
        r=0
        for l in range(step,t+1,step):
            for m in range(l+1):
                fac=np.sqrt(2.0) if m else 1.0
                v=P[l,m]*fac
                c=np.cos(m*ph); sn=np.sin(m*ph)
                F[r,i]=v*c
                if jac:
                    prev=P[l-1,m] if m<l else 0.0
                    d=fac*(l*z*P[l,m]-np.sqrt((2*l+1.0)/(2*l-1.0)*(l*l-m*m))*prev)/s
                    A[r,i]=d*c; B[r,i]=-m*v*sn/s
                r+=1
                if m:
                    F[r,i]=v*sn
                    if jac:
                        A[r,i]=d*sn; B[r,i]=m*v*c/s
                    r+=1
    return F,A,B

def sphere_solve(t,M,seed=0,maxit=200,X=None):
    central=t%2==1; step=2 if central else 1
    top=t-1 if central else t
    neq=sum(2*l+1 for l in range(step,top+1,step))
    if X is None:
        i=np.arange(M)+0.5
        z=1-i/M if central else 1-2*i/M
        ph=i*np.pi*(3-5**0.5)
        X=np.c_[np.sqrt(1-z*z)*np.cos(ph),np.sqrt(1-z*z)*np.sin(ph),z]
        if seed:
            X=X+np.random.default_rng(seed).normal(0,0.3/M**0.5,X.shape)
            X/=np.linalg.norm(X,axis=1)[:,None]
    if neq==0: return X,0.0
    lam=1e-2
    def res(X): return sphere_rows(top,step,X,neq,False)[0].sum(1)/np.sqrt(M)
    r=res(X); c=r@r; hist=[]
    for it in range(maxit):
        F,A,B=sphere_rows(top,step,X,neq,True)
        J=np.hstack((A,B))/np.sqrt(M)
        G=J@J.T; d=np.mean(np.diag(G))
        while True:
            H=G.copy(); H[np.diag_indices_from(H)]+=lam*d
            try: p=-J.T@cho_solve(cho_factor(H,overwrite_a=True),r)
            except np.linalg.LinAlgError: lam*=10; continue
            a,b=p[:M],p[M:]
            x,y,z=X.T; s=np.maximum(np.hypot(x,y),1e-12); cp,sp=x/s,y/s
            Y=X+a[:,None]*np.c_[z*cp,z*sp,-s]+b[:,None]*np.c_[-sp,cp,np.zeros(M)]
            Y/=np.linalg.norm(Y,axis=1)[:,None]
            rn=res(Y); cn=rn@rn
            if cn<c: break
            lam*=8
            if lam>1e6: return X,np.abs(r).max()
        X,r,c=Y,rn,cn; lam=max(lam/5,1e-12)
        m=np.abs(r).max()
        if m<2e-14: break
        hist.append(c)
        if len(hist)>25 and c>hist[-20]*0.3 and m>1e-8: break
    return X,np.abs(r).max()


@nb.njit(cache=True)
def disk_rows(top,step,P,neq,jac):
    n=len(P)
    F=np.zeros((neq,n)); A=np.zeros((neq,n if jac else 0)); B=np.zeros((neq,n if jac else 0))
    for i in range(n):
        x,y=P[i]; t=2*(x*x+y*y)-1; z=x+1j*y
        idx=0
        zm1=0j; zm=1+0j
        for m in range(0,top+1):
            if m: zm1=zm; zm=zm*z
            K=(top-m)//2
            p0=1.0; d0=0.0; p1=(-m+(m+2)*t)/2.0; d1=(m+2)/2.0
            for k in range(K+1):
                if k==0: q,dq=p0,d0
                elif k==1: q,dq=p1,d1
                else:
                    # Jacobi (0,m) recurrence
                    c=2.0*k+m
                    a1=2.0*k*(k+m)*(c-2); a2=(c-1)*(-m*m); a3=(c-2)*(c-1)*c; a4=2.0*(k-1)*(k+m-1)*c
                    q=((a2+a3*t)*p1-a4*p0)/a1; dq=((a2+a3*t)*d1+a3*p1-a4*d0)/a1
                    p0,d0,p1,d1=p1,d1,q,dq
                l=m+2*k
                if l==0 or l%step: continue
                fac=np.sqrt((l+1.0)*(2 if m else 1))
                for part in range(2 if m else 1):
                    h=zm.real if part==0 else zm.imag
                    F[idx,i]=fac*q*h
                    if jac:
                        dx=m*(zm1.real if part==0 else zm1.imag) if m else 0.0
                        dy=m*(-zm1.imag if part==0 else zm1.real) if m else 0.0
                        A[idx,i]=fac*(dq*4*x*h+q*dx); B[idx,i]=fac*(dq*4*y*h+q*dy)
                    idx+=1
    return F,A,B

def info(deg):
    c=deg%2; top=deg-c; step=2 if c else 1
    return c,top,step,sum(l+1 for l in range(step,top+1,step))
def disk_solve(deg,M,seed=0,maxit=400,X=None,theo=False):
    central,top,step,neq=info(deg)
    if X is None:
        i=np.arange(M)+0.5; r=np.sqrt(1-(1-i/M)**2) if theo else np.sqrt(i/M); th=i*np.pi*(3-5**0.5)
        x=r*np.cos(th); y=r*np.sin(th)
        X=np.c_[x,y,np.sqrt(np.maximum(1-r*r,0))]
        if seed:
            X=X+np.random.default_rng(seed).normal(0,0.3/M**0.5,X.shape); X/=np.linalg.norm(X,axis=1)[:,None]
    if neq==0: return X,0.0
    def res(X):
        F=disk_rows(top,step,X[:,:2],neq,False)[0]
        if not theo: return F.sum(1)/np.sqrt(M)
        w=np.abs(X[:,2]); return F@w/w.sum()*np.sqrt(M)   # |z| = sqrt(1 - r^2)
    lam=1e-2; r=res(X); c=r@r; hist=[]
    for it in range(maxit):
        F,A,B=disk_rows(top,step,X[:,:2],neq,True)
        C=0.0
        if theo:
            # weights |z|/sum|z| depend on the third hemisphere coordinate
            w=np.abs(X[:,2]); S=w.sum()
            C=(F-(F@w/S)[:,None])*np.sign(X[:,2])/S*M
            A=A*w/S*M; B=B*w/S*M
        # tangent basis of the hemisphere parametrisation (nodes stay in the disk)
        a=np.where(np.abs(X[:,2:3])<0.9,[0,0,1.0],[1.0,0,0])
        e1=np.cross(a,X); e1/=np.linalg.norm(e1,axis=1)[:,None]; e2=np.cross(X,e1)
        J=np.hstack([A*e[:,0]+B*e[:,1]+C*e[:,2] for e in (e1,e2)])/np.sqrt(M)
        G=J@J.T; d=np.mean(np.diag(G))
        while True:
            H=G.copy(); H[np.diag_indices_from(H)]+=lam*d
            try: p=-J.T@cho_solve(cho_factor(H,overwrite_a=True),r)
            except np.linalg.LinAlgError: lam*=10; continue
            Y=X+p[:M,None]*e1+p[M:,None]*e2; Y/=np.linalg.norm(Y,axis=1)[:,None]
            rn=res(Y); cn=rn@rn
            if cn<c: break
            lam*=8
            if lam>1e6: return X,np.abs(r).max()
        X,r,c=Y,rn,cn; lam=max(lam/5,1e-12)
        m=np.abs(r).max()
        if m<2e-14: break
        hist.append(c)
        if len(hist)>40 and c>hist[-30]*0.3 and m>1e-9: break
    return X,np.abs(r).max()


def full(X, central):
    P = X[:, :2]
    return np.vstack((P, -P)) if central else P


def separation(X, central, theo):
    """Smallest node distance in units of the local mean spacing."""
    Q = full(X, central)
    D = cdist(Q, Q)
    np.fill_diagonal(D, np.inf)
    if not theo:
        return D.min() * len(Q) ** 0.5
    z = np.sqrt(np.maximum(1 - (Q ** 2).sum(1), 0))
    return (D / np.sqrt((z[:, None] + z[None]) / 2 / len(Q))).min()


def thin(degree, X, theo, budget):
    """Remove one node (pair) after the other and re-solve from the remaining ones."""
    central = info(degree)[0]
    start = time.time()
    while len(X) > 1 and time.time() - start < budget:
        M = len(X)
        D = cdist(X[:, :2], full(X, central))
        D[np.arange(M), np.arange(M)] = np.inf
        order = np.argsort(D.min(1))
        for k in list(order[:4]) + list(order[M // 2:M // 2 + 2]) + list(order[-2:]):
            Y, residual = disk_solve(degree, M - 1, X=np.delete(X, k, 0), maxit=150, theo=theo)
            if residual < 1e-12:
                X = Y
                break
        else:
            break
    return X


def spread(degree, X, theo, rounds=200):
    """Push nearly coincident nodes apart and re-solve, so that no node is stored twice."""
    central = info(degree)[0]
    for it in range(rounds):
        if separation(X, central, theo) > 0.2:
            break
        Q = full(X, central)
        M = len(X)
        D = X[:, None, :2] - Q[None]
        d = np.sqrt((D * D).sum(2))
        d[np.arange(M), np.arange(M)] = np.inf
        zq = np.sqrt(np.maximum(1 - (Q ** 2).sum(1), 0))
        local = (zq[:M][:, None] + zq[None]) / 2 if theo else np.ones_like(d)
        h = 0.5 * np.sqrt(local / len(Q))
        w = np.maximum(0, 1 - d / h)
        g = (D * (w * h / np.maximum(d, 1e-9))[:, :, None]).sum(1)
        g += np.random.default_rng(it).normal(0, 1, g.shape) * (w.max(1) > 0.9)[:, None] * 0.02 * h.mean()
        Y = X.copy()
        Y[:, :2] += 0.3 * g
        Y[:, 2] = np.sqrt(np.maximum(1 - (Y[:, :2] ** 2).sum(1), 0))
        Y /= np.linalg.norm(Y, axis=1)[:, None]
        Y, residual = disk_solve(degree, M, X=Y, maxit=60, theo=theo)
        if residual >= 1e-12:
            break
        X = Y
    return X


def lower_bound(degree):
    """Christoffel function at the largest radial Gauss node: a rough lower bound of the node count on the disk."""
    s = degree // 2
    t = (roots_legendre(max(1, (s + 1) // 2))[0].max() + 1) / 2
    return sum((n + 1) * (1 if m == 0 else 2) * t ** m * eval_jacobi((n - m) // 2, 0, m, 2 * t - 1) ** 2
               for n in range(s + 1) for m in range(n % 2, n + 1, 2))


def search_sphere(degree):
    central = degree % 2 == 1
    step = 2 if central else 1
    equations = sum(2 * n + 1 for n in range(step, degree - central + 1, step))
    base = (equations + 1) // 2
    for extra, seed in ((0, 0), (1, 0), (2, 0), (4, 0), (8, 1), (12, 2), (20, 3), (30, 4)):
        X, residual = sphere_solve(degree, base + extra, seed)
        if residual < 1e-12:
            points = np.vstack((X, -X)) if central else X
            if pdist(points).min() * len(points) ** 0.5 > 0.2:
                return points
    return None


def search_disk(degree, theo, budget):
    central, top, step, equations = info(degree)
    bound = lower_bound(degree)
    base = (equations * (2 if central else 1) + 1) // 2 + 4 if theo else max(int(1.12 * bound), int(1.15 * equations)) + 4
    for factor in ((1.08, 1.2, 1.35, 1.55, 1.8, 2.2) if theo else (1, 1.1, 1.22, 1.4, 1.6, 1.9, 2.5)):
        count = int(base * factor)
        M = count // 2 if central else count
        for seed in (0, 1):
            X, residual = disk_solve(degree, M, seed, theo=theo)
            if residual < 1e-12:
                break
        if residual < 1e-12:
            break
    else:
        return None
    X = spread(degree, thin(degree, X, theo, budget), theo)
    X, residual = disk_solve(degree, len(X), X=X, maxit=20, theo=theo)
    if residual >= 1e-12 or separation(X, central, theo) < 0.1:
        return None
    return full(X, central)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degrees", type=int, nargs="+")
    parser.add_argument("--domain", choices=("sphere", "disk"), required=True)
    parser.add_argument("--weights", choices=("equal", "theoretical"), default="equal")
    parser.add_argument("--budget", type=float, default=300.0, help="seconds of node removal per degree (disk)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    theo = args.weights == "theoretical"
    for degree in args.degrees:
        if args.domain == "sphere":
            X = search_sphere(degree)
        else:
            X = search_disk(degree, theo, args.budget)
        if X is None:
            print(degree, "not found", flush=True)
            continue
        if args.domain == "sphere":
            W = np.full(len(X), 4 * np.pi / len(X))
        else:
            rho = np.sqrt(np.maximum(1 - (X * X).sum(1), 0)) if theo else np.ones(len(X))
            W = np.pi * rho / rho.sum()
        tag = "TW" if theo else "EQW"
        prefix = "S2" if args.domain == "sphere" else "B2"
        ident = f"CA-{prefix}-{degree:02d}-{len(X)}-PI-{tag}"
        rule = dict(id=ident, family="theoretical_weights" if theo else "equal_weights", domain=args.domain,
                    dimension=X.shape[1], degree=degree, points=len(X), quality="PI", origin="found", status="proposed",
                    method="Damped minimum-norm Newton steps on all moments with prescribed weights, odd degrees as antipodal pairs.",
                    reproduce=dict(script="code/fixed_weight_design_search.py", seed=0,
                                   command="python code/fixed_weight_design_search.py " + shlex.join(sys.argv[1:])),
                    nodes=X.tolist(), weights=W.tolist())
        write_rule(args.out / (ident + ".json"), rule)
        print(degree, len(X), flush=True)


if __name__ == "__main__":
    main()
