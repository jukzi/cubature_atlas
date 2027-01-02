"""Warm odd-degree descent and antipodal-pair removal for equal-weight box rules."""
import argparse
from pathlib import Path
import shlex
import time
import numpy as np
from scipy.spatial import cKDTree
import box_density_warm as base
from rule_io import load_rule, write_rule


class EqualSystem(base.System):
    """Reuse the damped Legendre row-space fit with exactly equal masses."""
    def __init__(self, dim, degree, centre):
        super().__init__(dim, degree)
        self.centre = centre
        vals = np.polynomial.legendre.legvander(0., degree).ravel()
        vals *= np.sqrt(2*np.arange(degree+1)+1)
        self.centremoments = np.prod(vals[self.exps], axis=1)

    def evaluate(self, p, jac=False):
        x = np.cos(p)
        sin = np.sin(p)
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
        w = np.full(len(p),2/(2*len(p)+self.centre))
        r = y@w + self.centre*self.centremoments/(2*len(p)+self.centre)
        if not jac:
            return x,w,r
        J = np.empty((len(r),len(p),self.dim))
        for j,e in enumerate(self.exps.T):
            col = D[e,j].copy()
            for k in range(self.dim):
                if k != j:
                    col *= factors[k]
            J[:,:,j] = w*col
        return r,J.reshape(len(r),-1)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--from-rule",type=Path,required=True)
    a.add_argument("--degree",type=int,required=True)
    a.add_argument("--target",type=int,required=True)
    a.add_argument("--seconds",type=float,default=120)
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--drop-centre",action="store_true")
    args = a.parse_args()
    src = load_rule(args.from_rule)
    X = np.asarray(src["nodes"])
    dom,dim = src["domain"],X.shape[1]
    near,pair = cKDTree(X).query(-X)
    if max(near)>1e-10 or len(set(pair))!=len(X) or src["degree"]<args.degree:
        a.error("Expected a distinct antipodal equal-weight rule of sufficient degree")
    centre = len(X)%2
    P = X[pair>np.arange(len(X))]
    p = np.arccos(P)
    S = EqualSystem(dim,args.degree,centre)
    rng = np.random.default_rng(args.seed)
    deadline = time.monotonic()+args.seconds
    if args.drop_centre:
        if not centre:
            a.error("The start must contain its centre")
        for mass in np.linspace(.9,0,10):
            S.centre = mass
            q,err = S.fit(p,min(deadline,time.monotonic()+7))
            print("centre mass",mass,"residual",err,flush=True)
            if err>1e-12:
                return
            p = q
        centre = 0
        S.centre = 0
        x,w,_ = S.evaluate(p)
        X = np.vstack([x,-x])
        W = np.full(len(X),2**dim/len(X))
        sep = cKDTree(X).query(X,k=2)[0][:,1].min()
        if sep<1e-4 or base.atlas.quality(W.min(),base.atlas.margin(dom,X))!="PI" or base.atlas.moment_residual(dom,args.degree,X,W)>base.atlas.RES_TOL:
            return
        rid=f"CA-{base.atlas.SYM[dom]}-{args.degree:02d}-{len(W)}-PI-EQW"
        old=src.get("reproduce",{})
        cmd=shlex.join(["python","code/box_equal_warm_degree.py","--from-rule",str(args.from_rule),"--degree",str(args.degree),"--seconds",str(args.seconds),"--target",str(args.target),"--seed",str(args.seed),"--out",str(args.out),"--drop-centre"])
        r=dict(id=rid,domain=dom,dimension=dim,degree=args.degree,points=len(W),family="equal_weights",quality="PI",origin="found",status="proposed",method="Warm antipodal equal-weight Legendre moment centre-mass fade; "+src.get("method",""),reproduce=dict(script="code/box_equal_warm_degree.py",seed=old.get("seed",args.seed),command=old.get("command","")+" && "+cmd),nodes=X.tolist(),weights=W.tolist())
        args.out.mkdir(parents=True,exist_ok=True)
        write_rule(args.out/(rid+".json"),r)
        print("accepted",rid,"minsep",sep,flush=True)
        return
    stride = 8
    while time.monotonic()<deadline and 2*len(p)+centre>args.target and stride:
        x,w,_ = S.evaluate(p)
        xyz = np.vstack([x,-x,np.zeros((centre,dim))])
        sep = cKDTree(xyz).query(x,k=2)[0][:,1]
        stride = min(stride,(2*len(p)+centre-args.target+1)//2)
        accepted = False
        tried = set()
        for order in (np.argsort(sep),np.argsort(np.prod(np.sin(p),axis=1)),rng.permutation(len(p))):
            if time.monotonic()>=deadline:
                break
            removed = tuple(sorted(order[:stride]))
            if removed in tried:
                continue
            tried.add(removed)
            q,err = S.fit(np.delete(p,order[:stride],axis=0),min(deadline,time.monotonic()+12))
            print("attempt",2*len(q)+centre,"max",err,flush=True)
            if err>1e-12:
                continue
            x,w,_ = S.evaluate(q)
            X = np.vstack([x,-x,np.zeros((centre,dim))])
            W = np.full(len(X),2**dim/len(X))
            sep = cKDTree(X).query(X,k=2)[0][:,1].min()
            if sep<1e-4 or base.atlas.quality(W.min(),base.atlas.margin(dom,X))!="PI" or base.atlas.moment_residual(dom,args.degree,X,W)>base.atlas.RES_TOL:
                print("reject separation",sep,flush=True)
                continue
            p = q
            rid = f"CA-{base.atlas.SYM[dom]}-{args.degree:02d}-{len(W)}-PI-EQW"
            old = src.get("reproduce",{})
            cmd = shlex.join(["python","code/box_equal_warm_degree.py","--from-rule",str(args.from_rule),"--degree",str(args.degree),"--seconds",str(args.seconds),"--target",str(args.target),"--seed",str(args.seed),"--out",str(args.out)])
            r = dict(id=rid,domain=dom,dimension=dim,degree=args.degree,points=len(W),family="equal_weights",quality="PI",origin="found",status="proposed",method="Warm antipodal equal-weight Legendre moment deletion; "+src.get("method",""),reproduce=dict(script="code/box_equal_warm_degree.py",seed=old.get("seed",args.seed),command=old.get("command","")+" && "+cmd),nodes=X.tolist(),weights=W.tolist())
            args.out.mkdir(parents=True,exist_ok=True)
            write_rule(args.out/(rid+".json"),r)
            print("accepted",rid,"minsep",sep,flush=True)
            accepted = True
            break
        if not accepted:
            stride //= 2


if __name__=="__main__":
    main()
