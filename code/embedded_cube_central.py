"""Fit jointly embedded positive cube rules with inversion-symmetric pairs."""
import argparse
import itertools
from pathlib import Path
import shlex
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
import embedded_search as es
from rule_io import load_rule, write_rule


def basis(deg, x):
    exps = np.array([e for e in itertools.product(range(deg+1), repeat=3) if sum(e)<=deg and sum(e)%2==0])
    n = len(x)
    f = np.zeros((3,deg+1,n))
    df = np.zeros_like(f)
    f[:,0] = 1
    f[:,1] = x.T
    df[:,1] = 1
    for j in range(2,deg+1):
        f[:,j] = ((2*j-1)*x.T*f[:,j-1]-(j-1)*f[:,j-2])/j
        df[:,j] = ((2*j-1)*(f[:,j-1]+x.T*df[:,j-1])-(j-1)*df[:,j-2])/j
    scale = np.sqrt(2*np.arange(deg+1)+1)[None,:,None]
    f *= scale
    df *= scale
    a,b,c = (f[j,exps[:,j]] for j in range(3))
    da,db,dc = (df[j,exps[:,j]] for j in range(3))
    return a*b*c, np.stack((da*b*c,a*db*c,a*b*dc),axis=-1)


def representatives(rule):
    x = np.asarray(rule["nodes"])
    w = np.asarray(rule["weights"])
    d = cdist(x,-x)
    ids = d.argmin(axis=1)
    if d.min(axis=1).max() > 1e-8:
        raise ValueError("source is not centrally symmetric")
    reps = np.array([i for i,j in enumerate(ids) if i<j])
    mass = w[reps]+w[ids[reps]]
    p = (x[reps]-x[ids[reps]])/2
    return p,mass/8


def resize(x,w,n,rng):
    while len(w)>n:
        i = int(np.argmin(w))
        d = np.minimum(np.linalg.norm(x-x[i],axis=1),np.linalg.norm(x+x[i],axis=1))
        d[i]=np.inf
        w[int(d.argmin())] += w[i]
        x=np.delete(x,i,axis=0)
        w=np.delete(w,i)
    while len(w)<n:
        i=int(w.argmax())
        x=np.vstack((x,np.clip(x[i]+rng.normal(0,.15,3),-.99,.99)))
        w[i]/=2
        w=np.r_[w,w[i]]
    return x,w/w.sum()


def start(high,low,h,k,rng,perturb):
    x,w=resize(*[v.copy() for v in representatives(high)],h,rng)
    y,v=resize(*[v.copy() for v in representatives(low)],k,rng)
    D1=cdist(x,y)
    D2=cdist(x,-y)
    D=np.minimum(D1,D2)
    order=[]
    lo=[]
    for _ in range(k):
        i,j=np.unravel_index(D.argmin(),D.shape)
        order.append(i)
        lo.append(j)
        x[i]=(.65*x[i]+.35*(y[j] if D1[i,j]<D2[i,j] else -y[j]))
        D[i,:]=np.inf
        D[:,j]=np.inf
    order += [i for i in range(h) if i not in order]
    x=x[order]
    x=np.clip(x+rng.normal(0,perturb,x.shape),-.999,.999)
    return x,w[order],v[lo]


def fit(q,H,K,p,wh,wl,end):
    h,k=H//2,K//2
    hc,kc=H%2,K%2
    if kc and not hc:raise ValueError("lower center must be shared")
    hn,kn=h+hc,k+kc
    hoff=3*h
    loff=hoff+hn
    wh=np.r_[wh*(h/(h+hc)),1/(h+hc)] if hc else wh
    wl=np.r_[wl*(k/(k+kc)),1/(k+kc)] if kc else wl
    nlo=np.r_[np.arange(k),h] if kc else np.arange(k)
    z=np.r_[p.ravel(),wh*hn,wl*kn]
    last=(float("inf"),None)
    def calc(z,jac=False):
        nonlocal last
        if time.monotonic()>end:raise TimeoutError()
        x=z[:hoff].reshape(h,3)
        if hc:x=np.vstack((x,np.zeros(3)))
        W=z[hoff:loff]/hn
        w=z[loff:]/kn
        B,dB=basis(q,x)
        C,dC=basis(q-2,x[nlo])
        m=len(B)
        l=len(C)
        if not jac:
            r=np.r_[B@W,C@w]
            r[[0,m]]-=1
            rnorm=np.max(abs(r))
            if rnorm<last[0]:last=(rnorm,z.copy())
            return r
        J=np.zeros((m+l,len(z)))
        J[:m,:hoff]=(dB[:,:h]*W[None,:h,None]).reshape(m,hoff)
        J[:m,hoff:loff]=B/hn
        J[m:, :3*k]=(dC[:,:k]*w[None,:k,None]).reshape(l,3*k)
        J[m:,loff:]=C/kn
        return J
    try:
        least_squares(calc,z,jac=lambda z:calc(z,True),bounds=(np.r_[np.full(hoff,-.999999),np.full(hn+kn,1e-7)],np.r_[np.full(hoff,.999999),np.full(hn+kn,np.inf)]),max_nfev=1000,ftol=1e-13,gtol=1e-13,xtol=1e-13)
    except TimeoutError:
        pass
    r,z=last
    print(f"H{H} K{K}: residual {r:.3e}",flush=True)
    if z is None or r>1e-11:return None
    x=z[:hoff].reshape(h,3)
    W=z[hoff:loff]/hn
    w=z[loff:]/kn
    nodes=np.stack((x,-x),axis=1).reshape(2*h,3)
    weights=np.repeat(W[:h]*4,2)
    low_weights=np.repeat(w[:k]*4,2)
    if hc:
        nodes=np.insert(nodes,2*k if kc else len(nodes),np.zeros(3),axis=0)
        weights=np.insert(weights,2*k if kc else len(weights),8*W[-1])
    if kc:low_weights=np.r_[low_weights,8*w[-1]]
    res=es.pair_result(nodes,weights,low_weights,K)
    return res if es.valid_pair("cube",q,*res) else None


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--degree",type=int,required=True)
    a.add_argument("--high-source",type=Path,required=True)
    a.add_argument("--low-source",type=Path,required=True)
    a.add_argument("--layout",nargs="+",required=True)
    a.add_argument("--seed",type=int,default=125)
    a.add_argument("--seconds",type=int,default=90)
    a.add_argument("--out",type=Path,required=True)
    v=a.parse_args()
    high=load_rule(v.high_source)
    low=load_rule(v.low_source)
    rng=np.random.default_rng(v.seed)
    end=time.monotonic()+v.seconds
    v.out.mkdir(exist_ok=True,parents=True)
    cmd=shlex.join(["python","code/embedded_cube_central.py","--degree",str(v.degree),"--high-source",str(v.high_source),"--low-source",str(v.low_source),"--layout",*v.layout,"--seed",str(v.seed),"--seconds",str(v.seconds),"--out",str(v.out)])
    for layout in v.layout:
        H,K=map(int,layout.split("/"))
        for j in range(4):
            if time.monotonic()>=end:return
            p,w,l=start(high,low,H//2,K//2,rng,.03*j)
            r=fit(v.degree,H,K,p,w,l,min(end,time.monotonic()+5))
            if r is not None:
                obj=es.candidate_record("cube",v.degree,r,(v.high_source,high),cmd,v.seed)
                obj["method"]="Inversion-symmetric coupled orthogonal moment fit. "+obj["method"]
                obj["reproduce"]["script"]="code/embedded_cube_central.py"
                path=v.out/(obj["id"]+".json")
                write_rule(path,obj)
                print("FOUND",path,H,K,flush=True)
                break

if __name__=="__main__":
    main()
