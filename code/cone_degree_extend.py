"""Cone degree extension by split nodes and moment homotopy."""
import argparse
import math
import os
import sys
import time
import shlex
from pathlib import Path
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[v]="1"
import numpy as np
from scipy.optimize import least_squares
from round_volume_warm import ConePolar as WarmConePolar, verify,fit as mapped_fit
from rule_io import load_rule,dumps_rule

class ConePolar(WarmConePolar):
    """Adapt shared cone polar solver to scipy's separate fun/Jac API."""
    def evaluate(self,p,jac=False):
        return super().evaluate(p,jac)[1 if jac else 0]
    def physical(self,p):
        x,w=self.expanded(p)
        return x,w*math.pi/3


def split(X,W,target,seed):
    rng=np.random.default_rng(seed)
    X=list(X.copy())
    W=list(W.copy())
    while len(X)<target:
        # Split heavy nodes, preferring interior points; keep first moment.
        candidates=np.argsort(W)[::-1]
        for j in candidates:
            x=X[j]
            marg=min(x[2]-np.linalg.norm(x[:2]),1-x[2],x[2])
            if marg>1e-5:
                break
        else:
            raise ValueError("no interior split point")
        v=rng.normal(size=3)
        v/=np.linalg.norm(v)
        delta=min(.03,.25*marg)
        X[j]=x+delta*v
        X.append(x-delta*v)
        W[j]*=.5
        W.append(W[j])
    return np.array(X),np.array(W)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--source",required=True)
    a.add_argument("--degree",type=int,required=True)
    a.add_argument("--points",type=int,required=True)
    a.add_argument("--seed",type=int,required=True)
    a.add_argument("--seconds",type=float,default=120)
    a.add_argument("--out",required=True)
    a.add_argument("--direct",action="store_true")
    a=a.parse_args()
    src=load_rule(a.source)
    if src["domain"]!="cone" or a.degree<=src["degree"] or a.points<=src["points"] or a.seconds<=0:
        raise ValueError("this degree extension requires a higher-degree, larger-node-count cone target")
    X=np.array(src["nodes"])
    W=np.array(src["weights"])
    W/=W.sum()
    X,W=split(X,W,a.points,a.seed)
    S=ConePolar(a.degree,X,W,1e-7)
    desired=S.target.copy()
    initial=S.evaluate(S.p)+desired
    p=S.p.copy()
    t=0.
    step=.25
    final=None
    deadline=time.monotonic()+a.seconds
    class Budget(Exception):pass
    def fun(p):
        if time.monotonic()>deadline:raise Budget
        return S.evaluate(p)
    if a.direct:
        S.target=desired
        X,W=S.physical(p)
        W/=math.pi/3
        x,w,norm,it=mapped_fit("cone",a.degree,X,W,np.ones(len(W),int),"none",deadline,1000,1e-7)
        print("direct mapped norm",norm,"iterations",it,flush=True)
        if x is None:
            return
        final=(x,w*(math.pi/3))
        t=1
    while t<1 and time.monotonic()<deadline:
        nxt=min(1.,t+step)
        S.target=(1-nxt)*initial+nxt*desired
        try:
            fit=least_squares(fun,p,jac=lambda z:S.evaluate(z,True),bounds=(S.lo,S.hi),x_scale="jac",gtol=1e-15,ftol=1e-15,xtol=1e-15,max_nfev=300)
        except Budget:
            break
        norm=np.linalg.norm(fit.fun)
        print("stage",nxt,"norm",norm,"iterations",fit.nfev,flush=True)
        if norm<(3e-13 if nxt==1 else 1e-8):
            p=fit.x
            t=nxt
            step=min(.35,step*1.5)
        else:
            step*=.5
            if step<.0078125:
                break
    if t<1:
        X,W=S.physical(p)
        x,w,norm,it=mapped_fit("cone",a.degree,X,W/(math.pi/3),np.ones(len(W),int),"none",deadline,1000,1e-7)
        print("final mapped polish",norm,it,flush=True)
        if x is None:
            print("no solution, reached",t,flush=True)
            return
        final=(x,w*(math.pi/3))
        t=1
    X,W=final if final is not None else S.physical(p)
    ok,mono,margin=verify("cone",a.degree,X,W)
    if not ok:
        print("rejected",mono,margin)
        return
    rid=f"CA-K3-{a.degree:02d}-{len(W)}-PI-MPC"
    prev=src.get("reproduce",{})
    d=dict(id=rid,family="minimal_pointcount_for_degree_n_PI",domain="cone",dimension=3,degree=a.degree,points=len(W),quality="PI",origin="found",method=f"Degree continuation from {src['id']} with mass-preserving split nodes, full Zernike-Jacobi moments and physical polar trust region. "+src.get("method",""),author="ChatGPT (AI-assisted)",status="numerical",reproduce=dict(script="code/cone_degree_extend.py",seed=prev.get("seed",a.seed),command=(prev.get("command","")+" && " if prev.get("command") else "")+"python code/cone_degree_extend.py "+shlex.join(sys.argv[1:])),nodes=X.tolist(),weights=W.tolist(),residual_reported=mono)
    out=Path(a.out)
    out.mkdir(exist_ok=True,parents=True)
    (out/(rid+".json")).write_text(dumps_rule(d))
    print("accepted",rid,norm,mono,margin,min(W),flush=True)
if __name__=="__main__":main()
