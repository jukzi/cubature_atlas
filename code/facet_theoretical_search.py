"""Prescribed theoretical-weight PI prism/pyramid fitting in orthogonal collapsed angles.

The node distribution is the normalized Lebesgue measure divided by the
prescribed density. Independent low-discrepancy starts, full fits and actual
warm deletion; no product rule is emitted.
"""
import argparse,math,shlex,sys,time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial import cKDTree
from scipy.stats import qmc
from cubature_atlas import Basis,VOL
from facet_weight_search import evaluate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import build_atlas as atlas
from rule_io import write_rule

def starter(dom,count,seed):
    u=qmc.Halton(3,scramble=True,seed=seed).random(count)
    # Duffy x=(1-v)u, y=v, z=2w-1.  dx dy dz / rho is proportional
    # to du/sqrt(u(1-u)) * dv/sqrt(v) * dw/sqrt(w(1-w)).
    angles=np.pi*u
    radial=1 if dom=="prism" else 2
    # Pyramid Duffy Jacobian and rho both have a factor (1-z)^2,
    # leaving arcsine in the first two angles, dz/sqrt(z) in height.
    angles[:,radial]=2*np.arcsin(u[:,radial])
    return angles.clip(.004,np.pi-.004)

def arrays(B,p,equal=False):
    X,rho,F=evaluate(B,p,equal);w=VOL[B.name]*rho/rho.sum()
    r=w@F-B.T
    return X,w,F,r,rho

def residual_jac(B,p,equal=False):
    X,w,F,r,rho=arrays(B,p,equal)
    J=np.empty((len(r),len(p),p.shape[1]))
    avg=w@F/VOL[B.name]
    for axis in range(p.shape[1]):
        q=p.astype(complex);q[:,axis]+=1e-25j
        _,g,V=evaluate(B,q,equal)
        J[:,:,axis]=(V.imag.T*w+(F.T-avg[:,None])*g.imag*VOL[B.name]/rho.sum())*1e25
    return r,J.reshape(len(r),-1)

def fit(B,p,deadline,iterations=220,equal=False):
    floor=.02 if B.name=="pyramid" else .003
    p=p.copy().clip(floor,np.pi-floor);lam=1e-3
    for _ in range(iterations):
        if time.monotonic()>=deadline:break
        r,J=residual_jac(B,p,equal);cost=r@r
        if max(abs(r))<2e-14:break
        scale=1/np.maximum(np.linalg.norm(J,axis=0),.005)
        A=J*scale;H=A@A.T;diag=np.mean(np.diag(H))
        for _ in range(10):
            try:step=-scale*(A.T@cho_solve(cho_factor(H+lam*diag*np.eye(len(r))),r))
            except np.linalg.LinAlgError:lam*=5;continue
            q=(p+step.reshape(p.shape)*min(1.,.5/max(1e-100,np.max(abs(step))))).clip(floor,np.pi-floor)
            tr=arrays(B,q,equal)[3]
            if tr@tr<cost:
                p=q;lam=max(1e-13,lam/4);break
            lam*=5
        else:break
    return p,float(max(abs(arrays(B,p,equal)[3])))

def valid(B,degree,p,equal=False):
    X,W,*_=arrays(B,p,equal)
    sep=cKDTree(X).query(X,k=2)[0][:,1].min();margin=atlas.margin(B.name,X)
    mono=atlas.moment_residual(B.name,degree,X,W);dev=0 if equal else atlas.theoretical_weight_deviation(B.name,X,W)
    if atlas.quality(W.min(),margin)!="PI" or sep<1e-5 or mono>atlas.RES_TOL or dev>atlas.THEO_WEIGHT_TOL:
        print("Rejected fitted geometry/density",len(W),"spacing",sep,"margin",margin,"mono",mono,"density",dev,flush=True)
        return None
    return X,W

def search(dom,degree,count,tries,seed,seconds):
    deadline=time.monotonic()+seconds
    B=Basis(dom,degree,check_ortho=False)
    p=None
    for i in range(tries):
        for j in range(2):
            q,err=fit(B,starter(dom,count,seed+i*2+j),min(deadline,time.monotonic()+12))
            print(dom,degree,"TW",count,"orthogonal max",err,flush=True)
            if err<=1e-12:
                if valid(B,degree,q) is not None:p=q;break
                X,*_=arrays(B,q)
                distances,neighbors=cKDTree(X).query(X,k=2)
                close=np.flatnonzero(distances[:,1]<1e-5)
                if len(close):
                    ids=np.unique(np.maximum(close,neighbors[close,1]))
                    # Vanishing-density clusters can be removed entirely;
                    # if all moments cannot be refitted, perturb and retry.
                    if 3*(len(q)-len(ids))>=len(B.T)-1:
                        trial,er=fit(B,np.delete(q,ids,axis=0),min(deadline,time.monotonic()+12))
                        if er<=1e-12 and valid(B,degree,trial) is not None:p=trial;break
                    q=q.copy()
                    q[ids]+=np.random.default_rng(seed+i*2+j).normal(0,.05,(len(ids),3))
                    q,err=fit(B,q,min(deadline,time.monotonic()+12))
                    if err<=1e-12 and valid(B,degree,q) is not None:p=q;break
            if time.monotonic()>=deadline:return
        if p is not None:break
        count=math.ceil(count*1.13)
    if p is None:return
    yield valid(B,degree,p)
    stride=max(1,len(p)//12)
    while stride and time.monotonic()<deadline and 3*(len(p)-stride)>=len(B.T)-1:
        prev=len(p);X,W,*_=arrays(B,p);spacing=cKDTree(X).query(X,k=2)[0][:,1]
        for order in (np.argsort(spacing),np.argsort(W),np.argsort(W*spacing)):
            if time.monotonic()>=deadline:return
            q,err=fit(B,np.delete(p,order[:stride],axis=0),min(deadline,time.monotonic()+12))
            print(dom,degree,"TW",len(q),"deletion max",err,flush=True)
            if err<=1e-12 and valid(B,degree,q) is not None:
                p=q;yield valid(B,degree,p);break
        if len(p)==prev:stride//=2

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--domain",choices=("prism","pyramid"),required=True);a.add_argument("--degree",type=int,required=True);a.add_argument("--target",type=int,required=True)
    a.add_argument("--tries",type=int,default=3);a.add_argument("--seed",type=int,default=42)
    a.add_argument("--seconds",type=float,default=120);a.add_argument("--out",type=Path,required=True)
    p=a.parse_args();p.out.mkdir(parents=True,exist_ok=True)
    for X,W in search(p.domain,p.degree,p.target,p.tries,p.seed,p.seconds):
        rid=f"CA-{atlas.SYM[p.domain]}-{p.degree:02d}-{len(W)}-PI-TW"
        d=dict(id=rid,domain=p.domain,degree=p.degree,dimension=3,points=len(W),family="theoretical_weights",
               quality="PI",origin="found",status="proposed",author="Cubature Atlas numerical search",
               method="Low-discrepancy inverse-density Duffy coordinates; orthonormal collapsed basis fixed theoretical weight fit and independent node deletion.",
               reproduce=dict(script="code/facet_theoretical_search.py",seed=p.seed,command="python "+shlex.join(sys.argv)),
               nodes=X.tolist(),weights=W.tolist())
        write_rule(p.out/(rid+".json"),d)
        print("Accepted",rid,flush=True)
if __name__=="__main__":main()
