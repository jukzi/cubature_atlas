"""Warm central union of two exact tesseract rules, reducing high-only pairs."""
import argparse
import itertools
from pathlib import Path
import shlex
import sys
import time
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist, pdist
import embedded_search as es
from rule_io import load_rule, write_rule


class Basis:
    def __init__(self,q):
        self.q=q
        self.exp=np.array([e for e in itertools.product(range(q+1),repeat=4) if sum(e)<=q and sum(e)%2==0])

    def evaluate(self,x,jac=False):
        q=self.q
        f=np.empty((4,q+1,len(x)))
        df=np.empty_like(f)
        f[:,0]=1
        f[:,1]=x.T
        df[:,0]=0
        df[:,1]=1
        for j in range(2,q+1):
            f[:,j]=((2*j-1)*x.T*f[:,j-1]-(j-1)*f[:,j-2])/j
            df[:,j]=((2*j-1)*(f[:,j-1]+x.T*df[:,j-1])-(j-1)*df[:,j-2])/j
        scale=np.sqrt(2*np.arange(q+1)+1)[None,:,None]
        f*=scale
        df*=scale
        b=f[np.arange(4)[:,None],self.exp.T]
        v=np.prod(b,axis=0)
        if not jac:
            return v
        dv=[]
        for k in range(4):
            p=b.copy()
            p[k]=df[k,self.exp[:,k]]
            dv.append(np.prod(p,axis=0))
        return v,np.stack(dv,axis=-1)


def representatives(rule):
    x=np.array(rule['nodes'])
    w=np.array(rule['weights'])/16
    i=cdist(x,-x).argmin(axis=1)
    reps=np.where(np.arange(len(i))<i)[0]
    cent=np.where(np.arange(len(i))==i)[0]
    assert np.max(abs(x+x[i]))<1e-10 and np.max(abs(w-w[i]))<1e-10
    return x[reps],w[reps]+w[i[reps]],float(w[cent].sum())


class Pair:
    def __init__(self,q,h,k,deadline):
        self.h=h
        self.k=k
        self.off=h*4
        self.lw=self.off+h+1
        self.deadline=deadline
        self.H=Basis(q)
        self.L=Basis(q-2)
        self.q=q

    def unpack(self,z):
        return z[:self.off].reshape(-1,4),z[self.off:self.lw]/(self.h+1),z[self.lw:]/self.k

    def pack(self,x,w,v):
        return np.r_[x.ravel(),w*(self.h+1),v*self.k]

    def calc(self,z,jac=False):
        x,w,v=self.unpack(z)
        a=self.H.evaluate(np.vstack((x,np.zeros(4))),jac)
        b=self.L.evaluate(x[:self.k],jac)
        if not jac:
            r=np.r_[a@w,b@v]
            r[0]-=1
            r[len(a)]-=1
            return r
        a,da=a
        b,db=b
        m=len(a)
        j=np.zeros((m+len(b),len(z)))
        j[:m,:self.off]=(da[:,:self.h]*w[None,:self.h,None]).reshape(m,self.off)
        j[:m,self.off:self.lw]=a/(self.h+1)
        j[m:,:self.k*4]=(db*v[None,:,None]).reshape(len(b),self.k*4)
        j[m:,self.lw:]=b/self.k
        return j

    def fit(self,x,w,v,tol=2e-13):
        z=self.pack(x,w,v)
        lo=np.r_[np.full(self.off,-.999995),np.full(self.h+1+self.k,1e-4)]
        hi=np.r_[np.full(self.off,.999995),np.full(self.h+1+self.k,np.inf)]
        z=np.clip(z,lo,hi)
        damp=1e-7
        best=(float('inf'),z.copy())
        while time.monotonic()<self.deadline:
            f=self.calc(z)
            err=np.max(abs(f))
            if err<best[0]:
                best=(err,z.copy())
            if err<tol:
                break
            j=self.calc(z,True)
            norm=np.sqrt(np.sum(j*j,axis=0))
            scale=1/np.maximum(norm,1e-4)
            g=j.T@f
            scale[((z<=lo+1e-10)&(g>0))|((z>=hi-1e-10)&(g<0))]=0
            A=j*scale
            gram=A@A.T
            diag=gram.diagonal().mean()
            accepted=False
            for _ in range(7):
                reg=gram.copy()
                reg.flat[::len(f)+1]+=max(1e-16,damp*diag)
                step=-scale*(A.T@solve(reg,f,assume_a='pos'))
                f2=f@f
                for fac in (1,.5,.25,.125,.0625):
                    trial=np.clip(z+fac*step,lo,hi)
                    ff=self.calc(trial)
                    if ff@ff<f2:
                        z=trial
                        damp=max(1e-13,damp*.25)
                        accepted=True
                        break
                if accepted:
                    break
                damp=min(1.,damp*10)
            if not accepted:
                break
        err,z=best
        print('H',2*self.h+1,'K',2*self.k,'res',err,flush=True)
        if err>es.atlas.RES_TOL:
            return None
        X,W,V=self.unpack(z)
        nodes=np.vstack((np.stack((X,-X),axis=1).reshape(-1,4),np.zeros(4)))
        weights=np.r_[np.repeat(8*W[:-1],2),16*W[-1]]
        lower=np.repeat(8*V,2)
        r=(nodes,weights,lower)
        if not es.valid_pair('tesseract',self.q,*r) or pdist(nodes).min()<.001:
            return None
        return X,W,V,r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upper',type=Path,required=True)
    p.add_argument('--lower',type=Path,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--target',type=int,default=155)
    p.add_argument('--polish',type=Path)
    p.add_argument('--seconds',type=int,default=110)
    p.add_argument('--seed',type=int,default=2304)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.polish is not None:
        r=load_rule(a.polish)
        x=np.array(r['nodes'])
        w=np.array(r['weights'])
        lower=np.array(r['embedding']['weights'])
        v=lower[:,1]
        x=x[:-1:2]
        w=np.r_[w[:-1:2]/8,w[-1]/16]
        v=v[::2]/8
        result=Pair(a.degree,len(x),len(v),time.monotonic()+a.seconds).fit(x,w,v,tol=2e-15)
        if result:
            raw=result[3]
            r['nodes']=raw[0].tolist()
            r['weights']=raw[1].tolist()
            r['embedding']['weights']=[[i,float(w)] for i,w in enumerate(raw[2])]
            r['method']='Final tightly converged damped Newton refinement. '+r['method']
            r['reproduce']['command']+=' && python code/embedded_tesseract_central_union.py '+shlex.join(sys.argv[1:])
            a.out.mkdir(parents=True,exist_ok=True)
            write_rule(a.out/a.polish.name,r)
        return
    u,l=load_rule(a.upper),load_rule(a.lower)
    H,W,c=representatives(u)
    L,V,cl=representatives(l)
    assert c>0 and cl==0
    x=np.vstack((L,H))
    w=np.r_[np.full(len(L),1e-6),W,c]
    w/=w.sum()
    end=time.monotonic()+a.seconds
    rng=np.random.default_rng(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    cmd='python code/embedded_tesseract_central_union.py '+shlex.join(sys.argv[1:])
    r=Pair(a.degree,len(x),len(L),min(end,time.monotonic()+25)).fit(x,w,V)
    while r:
        x,w,v,raw=r
        rec=es.candidate_record('tesseract',a.degree,raw,(a.upper,u),cmd,a.seed)
        rec['method']='Warm exact centrally symmetric union and successive high-only orbit removal, lower source '+l['id']+'. '+rec['method']
        rec['reproduce']['script']='code/embedded_tesseract_central_union.py'
        write_rule(a.out/(rec['id']+'.json'),rec)
        print('FOUND',rec['id'],'K',len(raw[2]),flush=True)
        if 2*len(x)+1<=a.target or time.monotonic()>end:
            return
        ids=np.arange(len(v),len(x))
        D=np.minimum(cdist(x[ids],x),cdist(x[ids],-x))
        D[np.arange(len(ids)),ids]=np.inf
        rank=ids[np.argsort(w[ids]*D.min(axis=1))]
        r=None
        for i in np.r_[rank[:4],rng.permutation(rank[4:])]:
            if time.monotonic()>end:
                break
            xx=np.delete(x,i,axis=0)
            ww=np.delete(w,i)
            j=np.argmin(np.minimum(np.linalg.norm(xx-x[i],axis=1),np.linalg.norm(xx+x[i],axis=1)))
            ww[j]+=w[i]
            r=Pair(a.degree,len(xx),len(v),min(end,time.monotonic()+12)).fit(xx,ww,v)
            if r:
                break

if __name__=='__main__':
    main()
