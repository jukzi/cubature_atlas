"""Warm full-symmetry release and balanced single deletion for equal-weight round rules."""
import argparse
from pathlib import Path
import math
import sys
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import build_atlas as a
import add_interpolation as interp
from rule_io import load_rule,write_rule
import ball_equal_free_search as ball
from disk_search import rows_of
from disk_moment_kernels import equal_rows

def basis(domain,q,X):
    if domain=="sphere3":
        H=interp.solid_harmonics(q,X)
        return np.column_stack([v for group in H for v in group])[...,1:]
    return interp.evaluation_matrix(domain,q,X)[...,1:]

def fit(X,domain,q,deadline):
    if domain=="ball":
        return ball.fit(ball.System(q),X,deadline,iters=350)
    if domain=="disk":
        p=np.r_[np.linalg.norm(X,axis=1),np.arctan2(X[:,1],X[:,0])]
        rows=rows_of(q,1)[1:]
        N=len(X)
        def eval_(p,j):
            # exact Zernike residuals and analytic polar Jacobian
            f=equal_rows(rows,p,False)/N
            if j:
                return f,equal_rows(rows,p,True)/N
            return f
        def project(p):
            p[:N]=np.clip(p[:N],1e-7,.99999)
            return p
        def unpack(p):
            return np.c_[p[:N]*np.cos(p[N:]),p[:N]*np.sin(p[N:])]
    else:
        p=X.copy()
        surface=domain=="sphere3"
        def project(p):
            r=np.linalg.norm(p,axis=1)
            return p/(r if surface else np.maximum(1,r/.99999))[:,None]
        def eval_(p,j):
            F=basis(domain,q,p)
            r=F.mean(axis=0)
            if not j:return r
            d=p.shape[1]; h=2e-6
            G=np.stack([(basis(domain,q,p+h*np.eye(d)[i])-basis(domain,q,p-h*np.eye(d)[i]))/(2*h) for i in range(d)],axis=-1)
            if surface:
                G-=np.einsum("nmd,nd->nm",G,p)[:,:,None]*p[:,None,:]
            return r,G.transpose(1,0,2).reshape(len(r),-1)/len(p)
        def unpack(p):return p
    r,J=eval_(p,True)
    loss=np.linalg.norm(r)
    damp=1e-6
    for it in range(400):
        if loss<1e-13 or time.monotonic()>deadline: break
        A=J@J.T
        diag=max(1e-15,np.trace(A)/len(A))
        for _ in range(12):
            try: g=J.T@cho_solve(cho_factor(A+damp*diag*np.eye(len(A))),r)
            except np.linalg.LinAlgError:
                damp*=5
                continue
            z=project(p-g.reshape(p.shape)*min(1,.4/max(.4,np.max(np.abs(g)))))
            v=eval_(z,False)
            new=np.linalg.norm(v)
            if np.isfinite(new) and new<loss:
                p=z
                loss=new
                r,J=eval_(p,True)
                damp=max(1e-14,damp*.3)
                break
            damp*=5
        else:break
        if it%50==0:print("step",it,loss,flush=True)
    return unpack(p),loss

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--seconds",type=int,default=90)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--counts",nargs="+",type=int,required=True)
    p.add_argument("--mode",choices=("balanced","nearest"),default="balanced")
    p.add_argument("--jitter",type=float,default=0.)
    args=p.parse_args()
    src=load_rule(args.source)
    domain=src["domain"]
    q=args.degree
    X=np.asarray(src["nodes"])
    deadline=time.monotonic()+args.seconds
    rng=np.random.default_rng(args.seed)
    if domain=="sphere3":X=X/np.linalg.norm(X,axis=1)[:,None]
    for target in args.counts:
        if target>len(X) or time.monotonic()>deadline:continue
        Y=X.copy()
        F=basis(domain,q,Y)
        total=F.sum(0)
        norm=(F*F).sum(1)
        keep=np.ones(len(Y),bool)
        while keep.sum()>target:
            score=norm-2*(F@total)+.03*norm.mean()*rng.random(len(Y))
            if args.mode=="nearest":
                ids=np.flatnonzero(keep)
                distances=cKDTree(Y[ids]).query(Y[ids],k=2)[0][:,1]
                score[ids]=distances*(1+.1*rng.random(len(ids)))
            score[~keep]=np.inf
            i=int(score.argmin())
            keep[i]=False
            total-=F[i]
        Y=Y[keep]
        if args.jitter:
            Y+=rng.normal(0,args.jitter,Y.shape)
            radius=np.linalg.norm(Y,axis=1)
            Y/= (radius if domain=="sphere3" else np.maximum(1,radius/.99999))[:,None]
        Y,e=fit(Y,domain,q,min(deadline,time.monotonic()+24))
        w=np.full(target,a.VOL[domain]/target)
        raw=a.moment_residual(domain,q,Y,w)
        sep=cKDTree(Y).query(Y,k=2)[0][:,1].min()
        print("result",target,e,raw,a.margin(domain,Y),sep,flush=True)
        if raw>1e-13 or a.quality(w.min(),a.margin(domain,Y))!="PI" or sep<1e-5:continue
        X=Y
        rid=f"CA-{a.SYM[domain]}-{q:02d}-{target}-PI-EQW"
        prev=src.get("reproduce",{})
        folder={"sphere3":"hypersphere"}.get(domain,domain)
        source_path=str(args.source)
        if source_path.startswith("source/"):
            source_path=f"rules/atlas/asym/equal_weights/{folder}/{args.source.name}"
        elif source_path.startswith("work/"):
            source_path=f"results/{args.source.name}"
        cmd=str(prev.get("command",""))+" && "+f"python code/round_equal_free_warm.py --source {source_path} --degree {q} --counts {' '.join(map(str,args.counts))} --seed {args.seed} --seconds {args.seconds} --mode {args.mode} --jitter {args.jitter} --out results"
        record=dict(id=rid,domain=domain,family="equal_weights",dimension=a.DIM[domain],degree=q,points=target,quality="PI",origin="found",status="proposed",method="Warm symmetry release, balanced moment-guided single-node deletion and unrestricted fixed-weight Newton refit; "+src["method"],reproduce=dict(script="code/round_equal_free_warm.py",seed=prev.get("seed",args.seed),command=cmd),nodes=X.tolist(),weights=w.tolist())
        args.out.mkdir(exist_ok=True,parents=True)
        write_rule(args.out/(rid+".json"),record)
if __name__=="__main__":main()
