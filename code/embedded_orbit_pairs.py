"""Fit embedded positive pairs in central or cyclic rotation orbits."""
import argparse
from pathlib import Path
import math
import time
import numpy as np
from scipy.optimize import least_squares
import embedded_search as es
from rule_io import write_rule, load_rule

def mask(dom, q, order=2):
    if dom=="torus":
        keep=[]
        for m in range(q+1):
            for parity in (0,1):
                k=(q-m-parity)//2
                if k>=0:
                    keep += [(m+parity)%2==0 if order==-2 else m%order==0]*((2*k+1)*(1 if m==0 else 2))
        return np.array(keep)
    if dom=="ball":
        return np.array([t%2==0 for t in range(q+1) for k in range(t//2+1) for _ in range(2*(t-2*k)+1)])
    return np.array([l%2==0 for l in range(q+1) for _ in range((2*l+1)*((q-l)//2+1))])

class OrbitFit:
    def __init__(self, dom, q, nh, nk, order, end):
        self.dom,self.q,self.order=dom,q,abs(order)
        self.central=order==-2
        self.n,self.k=nh//abs(order),nk//abs(order)
        assert nh%abs(order)==nk%abs(order)==0
        self.d=2 if dom=="torus" else 3
        self.hmask=mask(dom,q,order)
        self.lmask=mask(dom,q-2,order)
        self.end=end
    def basis(self, q, p, mask):
        a,b=es.moment_system(self.dom,q,p)
        return a[mask],b[mask]
    def solve(self,p,wh,wl,maxfev=300):
        n,k,d=self.n,self.k,self.d
        z=np.r_[p.ravel(),wh*n,wl*k]
        def fun(z,jac=False):
            if time.monotonic()>self.end:
                raise es.Deadline
            p=z[:n*d].reshape(n,d)
            w=z[n*d:n*d+n]/n
            v=z[-k:]/k
            a,b=self.basis(self.q,p,self.hmask)
            c,e=self.basis(self.q-2,p[:k],self.lmask)
            if not jac:
                nonlocal best, ans
                r=np.r_[a@w-b,c@v-e]
                err=np.max(abs(r))
                if err<best:
                    best,ans=err,z.copy()
                return r
            m=len(a)
            out=np.zeros((m+len(c),len(z)))
            out[:m,n*d:n*d+n]=a/n
            out[m:,-k:]=c/k
            h=1e-6
            for j in range(d):
                pp=p.copy();pm=p.copy()
                pp[:,j]+=h;pm[:,j]-=h
                A=(self.basis(self.q,pp,self.hmask)[0]-self.basis(self.q,pm,self.hmask)[0])/(2*h)
                C=(self.basis(self.q-2,pp[:k],self.lmask)[0]-self.basis(self.q-2,pm[:k],self.lmask)[0])/(2*h)
                out[:m,j:n*d:d]=A*w
                out[m:,j:k*d:d]=C*v
            return out
        best=float("inf");ans=None
        lo=np.zeros(len(z));hi=np.full(len(z),np.inf)
        if self.dom=="torus":
            lo[:n*d]=-20;hi[:n*d]=20
        else:
            lo[:n*d]=1e-5;hi[:n*d]=1-1e-5
        try:
            least_squares(fun,z,jac=lambda z:fun(z,True),bounds=(lo,hi),max_nfev=maxfev,ftol=1e-12,gtol=1e-12,xtol=1e-12)
        except es.Deadline:
            pass
        print("orbit",self.dom,self.q,"H/K",n*self.order,k*self.order,"res",best,flush=True)
        if best>es.atlas.RES_TOL:
            return None
        p=ans[:n*d].reshape(n,d)
        w=ans[n*d:n*d+n]/n
        v=ans[-k:]/k
        if self.dom=="torus":
            pp=np.repeat(p,self.order,axis=0)
            pp[:,0]+=np.tile(np.arange(self.order)/self.order,n)
            if self.central:
                pp[1::2,1]*=-1
            x=es.map_nodes(self.dom,pp)
        else:
            xx=es.map_nodes(self.dom,p)
            x=np.stack((xx,-xx),axis=1).reshape(-1,3)
        vol=es.atlas.VOL[self.dom]
        r=x,np.repeat(w,self.order)*vol/self.order,np.repeat(v,self.order)*vol/self.order
        return r if es.valid_pair(self.dom,self.q,*r) else None

def starts(a,rng):
    n,k=a.high//abs(a.order),a.low//abs(a.order)
    if a.from_rule:
        r=load_rule(a.from_rule)
        order=abs(a.order)
        xx=np.array(r["nodes"])[::order]
        p0=es.chart(a.domain,xx)
        w0=np.array(r["weights"])[::order]*order/es.atlas.VOL[a.domain]
        info=r["embedding"]
        k0=info["points"]//order
        v0=np.array([row[1] for row in info["weights"]])[::order]*order/es.atlas.VOL[a.domain]
        if n==len(w0) and k==k0:
            yield p0,w0,v0,(a.from_rule,r)
        elif n==len(w0)-1 and k==k0:
            for j in np.argsort(w0[k0:])+k0:
                p=np.delete(p0,j,axis=0);w=np.delete(w0,j)
                yield p,w/w.sum(),v0,(a.from_rule,r)
        elif n==len(w0) and k==k0-1:
            for j in np.argsort(v0):
                ix=[i for i in range(len(w0)) if i!=j]+[j]
                v=np.delete(v0,j)
                yield p0[ix],w0[ix],v/v.sum(),(a.from_rule,r)
    if a.domain=="torus":
        if a.order==-2:
            upper=list(es.candidate_sources(a.domain,a.degree,es.ROOT/"rules"))
            for i in range(1000):
                up=upper[i%len(upper)]
                x,w=up[2:4]
                p=es.chart("torus",x[x[:,2]>0])
                if len(p)<2:continue
                p,m=es.resize(p,np.ones(len(p))/len(p),n,rng)
                rng.shuffle(p)
                if i: p+=rng.normal(0,.01,p.shape)
                yield p,m,np.ones(k)/k,up[:2]
            return
        for i in range(1000):
            p=np.column_stack((rng.uniform(0,1/a.order,n), (np.arange(n)+rng.uniform(.1,.9,n))/n))
            rng.shuffle(p)
            yield p,np.ones(n)/n,np.ones(k)/k,None
    else:
        upper=list(es.candidate_sources(a.domain,a.degree,es.ROOT/"rules"))
        lower=list(es.candidate_sources(a.domain,a.degree-2,es.ROOT/"rules"))
        for i in range(1000):
            def reps(rule,N):
                x,w=rule[2:4]
                x=x[(x[:,2]>1e-9)|((abs(x[:,2])<=1e-9)&(x[:,1]>1e-9))|((abs(x[:,2])+abs(x[:,1])<=1e-9)&(x[:,0]>1e-9))]
                if len(x)==0:
                    return rng.uniform(.03,.97,(N,3)),np.ones(N)/N
                p=es.chart(a.domain,x)
                return es.resize(p,np.ones(len(p))/len(p),N,rng)
            up=upper[i%len(upper)];dn=lower[i%len(lower)]
            p,w=reps(up,n);l,v=reps(dn,k)
            if i%3==0:
                p[:k]=l
            elif i%3==1:
                p[:k]=np.clip(l+rng.normal(0,.05,l.shape),1e-5,1-1e-5)
            else:
                p=rng.uniform(.03,.97,(n,3))
            yield np.clip(p,2e-5,1-2e-5),w,v,up[:2]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=("ball","shell","torus"),required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--high",type=int,required=True)
    parser.add_argument("--low",type=int,required=True)
    parser.add_argument("--order",type=int,default=2)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--from-rule",type=Path)
    a=parser.parse_args()
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    for p,w,v,source in starts(a,rng):
        if time.monotonic()>end:
            break
        fit=OrbitFit(a.domain,a.degree,a.high,a.low,a.order,min(end,time.monotonic()+5))
        r=fit.solve(p,w,v)
        if r is not None:
            cmd=f"python code/embedded_orbit_pairs.py --domain {a.domain} --degree {a.degree} --high {a.high} --low {a.low} --order {a.order} --seed {a.seed} --seconds {a.seconds} --out results"
            if a.from_rule:
                cmd+=" --from-rule "+str(a.from_rule)
            rec=es.candidate_record(a.domain,a.degree,r,source,cmd,a.seed)
            rec["reproduce"]["script"]="code/embedded_orbit_pairs.py"
            rec["method"]="Central-pair or cyclic azimuth orbit joint moment fit. "+rec["method"]
            a.out.mkdir(parents=True,exist_ok=True)
            out=a.out/(rec["id"]+".json")
            write_rule(out,rec)
            print("FOUND",out,flush=True)
            break
if __name__=="__main__":
    main()
