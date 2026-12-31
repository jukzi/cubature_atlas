"""Warm antipodal box rules with prescribed density, releasing complete node pairs."""
import argparse
import itertools
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import build_atlas as atlas
from rule_io import load_rule, write_rule


class System:
    def __init__(self, dim, degree):
        self.dim = dim
        self.degree = degree
        self.exps = np.array([e for e in itertools.product(range(degree+1),repeat=dim)
                              if 0 < sum(e) <= degree and sum(e)%2==0])

    def evaluate(self, p, jac=False):
        x = np.cos(p)
        sin = np.sin(p)
        rho = sin.prod(axis=1)
        w = rho/rho.sum()
        d = self.degree
        P = np.ones((d+1,self.dim,len(p)))
        D = np.zeros_like(P)
        P[1] = x.T
        D[1] = -sin.T
        for k in range(2,d+1):
            P[k] = ((2*k-1)*x.T*P[k-1]-(k-1)*P[k-2])/k
            D[k] = ((2*k-1)*(x.T*D[k-1]-sin.T*P[k-1])-(k-1)*D[k-2])/k
        scale = np.sqrt(2*np.arange(d+1)+1)[:,None,None]
        P *= scale
        D *= scale
        factors = [P[e,j] for j,e in enumerate(self.exps.T)]
        y = np.prod(factors,axis=0)
        r = y@w
        if not jac:
            return x,w,r
        J = np.empty((len(r),len(p),self.dim))
        for j,e in enumerate(self.exps.T):
            col = D[e,j].copy()
            for k in range(self.dim):
                if k != j:
                    col *= factors[k]
            J[:,:,j] = w*(col+(y-r[:,None])*(x[:,j]/sin[:,j]))
        return r,J.reshape(len(r),-1)

    def fit(self,p,deadline):
        damping = 1e-3
        p = p.clip(.001,np.pi-.001)
        while time.monotonic() < deadline:
            r,J = self.evaluate(p,True)
            cost = r@r
            if max(abs(r)) < 2e-14:
                break
            scale = 1/np.maximum(np.linalg.norm(J,axis=0),.005)
            A = J*scale
            H = A@A.T
            diag = np.mean(np.diag(H))
            for _ in range(10):
                step = -scale*(A.T@cho_solve(cho_factor(H+damping*diag*np.eye(len(r))),r))
                q = (p+step.reshape(p.shape)*min(1.,.5/max(1e-100,abs(step).max()))).clip(.001,np.pi-.001)
                tr = self.evaluate(q)[2]
                if tr@tr < cost:
                    p = q
                    damping = max(1e-13,damping/4)
                    break
                damping *= 5
            else:
                break
        return p,max(abs(self.evaluate(p)[2]))

def compress(x):
    d,i = cKDTree(x).query(-x,k=1)
    if max(d)>1e-9 or len(x)%2 or len(set(i))!=len(x):
        raise ValueError("Source must have distinct antipodal pairs")
    return x[np.arange(len(x))<i]

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--from-rule",type=Path,required=True)
    a.add_argument("--degree",type=int,required=True)
    a.add_argument("--seconds",type=float,default=120)
    a.add_argument("--target",type=int,required=True)
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--out",type=Path,required=True)
    args = a.parse_args()
    src = load_rule(args.from_rule)
    X = np.array(src["nodes"])
    dom,dim = src["domain"],X.shape[1]
    if dom not in ("cube","tesseract") or src["degree"]<args.degree:
        a.error("Expected higher-degree cube or tesseract")
    S = System(dim,args.degree)
    p = np.arccos(compress(X))
    rng = np.random.default_rng(args.seed)
    stride = 8
    deadline = time.monotonic()+args.seconds
    while time.monotonic()<deadline and 2*len(p)>args.target and stride:
        x,w,_ = S.evaluate(p)
        d = cKDTree(np.vstack([x,-x])).query(x,k=2)[0][:,1]
        stride = min(stride,(2*len(p)-args.target+1)//2)
        accepted = False
        tried = set()
        for order in (np.argsort(w*d),np.argsort(w),np.argsort(d),rng.permutation(len(p))):
            if time.monotonic()>=deadline:
                break
            removed = tuple(sorted(order[:stride]))
            if removed in tried:
                continue
            tried.add(removed)
            q,err = S.fit(np.delete(p,order[:stride],axis=0),min(deadline,time.monotonic()+14))
            print("attempt",2*len(q),"max",err,flush=True)
            if err > 1e-12:
                continue
            x,w,_ = S.evaluate(q)
            X = np.vstack([x,-x])
            W = np.tile(w,2)*2**(dim-1)
            sep = cKDTree(X).query(X,k=2)[0][:,1].min()
            if sep<1e-5 or atlas.quality(W.min(),atlas.margin(dom,X))!="PI" or atlas.moment_residual(dom,args.degree,X,W)>atlas.RES_TOL or atlas.theoretical_weight_deviation(dom,X,W)>atlas.THEO_WEIGHT_TOL:
                print("reject separation",sep,flush=True)
                continue
            p = q
            rid = f"CA-{atlas.SYM[dom]}-{args.degree:02d}-{len(W)}-PI-TW"
            old = src.get("reproduce",{})
            cmd = "python "+shlex.join(sys.argv)
            r=dict(id=rid,domain=dom,dimension=dim,degree=args.degree,points=len(W),family="theoretical_weights",quality="PI",origin="found",status="proposed",method="Antipodal box Legendre moments with exact prescribed density, warm removal of complete antipodal pairs; "+src.get("method",""),reproduce=dict(script="code/box_density_warm.py",seed=old.get("seed",args.seed),command=old.get("command","")+" && "+cmd),nodes=X.tolist(),weights=W.tolist())
            args.out.mkdir(exist_ok=True,parents=True)
            write_rule(args.out/(rid+".json"),r)
            print("accepted",rid,"minsep",sep,flush=True)
            accepted = True
            break
        if not accepted:
            stride //= 2
if __name__ == "__main__":
    main()
