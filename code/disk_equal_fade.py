"""Fade one equal mass over a sequence of Zernike refits before deleting its node."""
import argparse
from pathlib import Path
import time,sys
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from rule_io import load_rule,write_rule
import build_atlas as a
from disk_search import rows_of,radial
def fit(X,q,deadline,seed):
    rng=np.random.default_rng(seed)
    rows=rows_of(q,1)[1:]
    m=np.array([b for l,b in rows])
    scale=np.sqrt(np.array([l+1 for l,b in rows]))
    mask=m>0
    N=len(X)
    p=np.r_[np.linalg.norm(X,axis=1),np.arctan2(X[:,1],X[:,0])]
    def val(p,w,j):
        r,t=np.split(p,2)
        Z=np.exp(1j*m[:,None]*t)
        R,D=np.array([radial(l,b,r,True) for l,b in rows]).transpose(1,0,2)
        v=Z*R*scale[:,None]
        f=v@w
        f=np.r_[f.real,f.imag[mask]]
        if not j:return f
        G=np.c_[Z*D*scale[:,None]*w,1j*m[:,None]*v*w]
        return f,np.vstack([G.real,G.imag[mask]])
    def solve(p,w,limit):
        r,J=val(p,w,True)
        e=np.linalg.norm(r)
        damp=1e-7
        for j in range(limit):
            if time.monotonic()>deadline or e<3e-14:break
            H=J@J.T
            d=max(1e-15,np.trace(H)/len(H))
            for _ in range(10):
                step=J.T@cho_solve(cho_factor(H+damp*d*np.eye(len(H))),r)
                u=p-step*min(1,.3/max(.3,np.max(abs(step))))
                u[:N]=np.clip(u[:N],1e-8,.999999)
                f=val(u,w,False)
                en=np.linalg.norm(f)
                if en<e:
                    p=u
                    e=en
                    r,J=val(p,w,True)
                    damp=max(1e-14,damp*.3)
                    break
                damp*=4
            else:break
        return p,e
    order=np.argsort(np.linalg.norm(X,axis=1))[:16]
    for i in rng.permutation(order):
        if time.monotonic()>deadline:break
        pp=p.copy()
        sequence=[.8,.6,.4,.25,.12,.05,.01,0.]
        for alpha in sequence:
            w=np.ones(N)
            w[i]=alpha
            w/=w.sum()
            pp,e=solve(pp,w,120)
            print(i,alpha,e,flush=True)
            if e>1e-9:break
        if alpha==0 and e<1e-12:
            r,t=np.split(pp,2)
            Y=np.delete(np.c_[r*np.cos(t),r*np.sin(t)],i,axis=0)
            weights=np.full(N-1,np.pi/(N-1))
            if a.moment_residual("disk",q,Y,weights)<1e-13:
                sep=cKDTree(Y).query(Y,k=2)[0][:,1].min()
                print("solved",sep,flush=True)
                if sep>1e-5:return Y
                from round_equal_free_warm import fit as full_fit
                for sig in (.002,.006,.02):
                    if time.monotonic()>deadline:break
                    xx=Y+rng.normal(0,sig,Y.shape)
                    xx/=np.maximum(1,np.linalg.norm(xx,axis=1)/.99999)[:,None]
                    yy,err=full_fit(xx,"disk",q,min(deadline,time.monotonic()+9))
                    sep=cKDTree(yy).query(yy,k=2)[0][:,1].min()
                    print("jitter",sig,err,sep,flush=True)
                    if sep>1e-5 and a.moment_residual("disk",q,yy,weights)<1e-13:return yy
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--seconds",type=int,default=80)
    p.add_argument("--seed",type=int,default=301)
    p.add_argument("--out",type=Path,required=True)
    z=p.parse_args()
    src=load_rule(z.source)
    X=np.asarray(src["nodes"])
    Y=fit(X,z.degree,time.monotonic()+z.seconds,z.seed)
    if Y is None:return
    N=len(Y)
    rid=f"CA-B2-{z.degree:02d}-{N}-PI-EQW"
    source_path=f"rules/atlas/asym/equal_weights/disk/{z.source.name}" if z.source.parent.name=="source" else f"results/{z.source.name}"
    cmd=src["reproduce"]["command"]+f" && python code/disk_equal_fade.py --source {source_path} --degree {z.degree} --seconds {z.seconds} --seed {z.seed} --out results"
    write_rule(z.out/(rid+".json"),dict(id=rid,domain="disk",family="equal_weights",dimension=2,degree=z.degree,points=N,quality="PI",origin="found",status="proposed",method="Gradual single-mass fade through exact Zernike equations followed by deletion; "+src["method"],reproduce=dict(script="code/disk_equal_fade.py",seed=src["reproduce"].get("seed") or z.seed,command=cmd),nodes=Y.tolist(),weights=[np.pi/N]*N))
if __name__=="__main__":main()
