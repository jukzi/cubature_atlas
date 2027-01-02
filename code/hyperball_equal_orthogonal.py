"""Release cyclic equal-weight B4 rules to antipodal or unrestricted Cartesian refits."""
import argparse
import math
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import gammaln
from numba import njit
import ball_equal_free_search as base
import build_atlas as atlas
from rule_io import load_rule, write_rule


@njit(cache=True)
def table(t,s,n,lam):
    v=np.empty(n+1);dt=np.empty(n+1);ds=np.empty(n+1)
    v[0]=1;dt[0]=0;ds[0]=0
    if n:
        v[1]=2*lam*t;dt[1]=2*lam;ds[1]=0
    for k in range(1,n):
        a=2*(k+lam)/(k+1);b=(k+2*lam-1)/(k+1)
        v[k+1]=a*t*v[k]-b*s*v[k-1]
        dt[k+1]=a*(v[k]+t*dt[k])-b*s*dt[k-1]
        ds[k+1]=a*t*ds[k]-b*(v[k-1]+s*ds[k-1])
    return v,dt,ds


@njit(cache=True)
def kernel(X,q,rows,norm):
    M=len(rows);N=len(X)
    F=np.empty((M,N));J=np.empty((M,N,4))
    for p in range(N):
        x,y,z,w=X[p]
        av,at,ass=table(x,1-y*y-z*z-w*w,q,.5)
        bv=np.zeros((q+1,q+1));bt=np.zeros_like(bv);bs=np.zeros_like(bv)
        cv=np.zeros_like(bv);ct=np.zeros_like(bv);cs=np.zeros_like(bv)
        dv=np.zeros_like(bv);dt=np.zeros_like(bv)
        for i in range(q+1):
            v,t,s=table(y,1-z*z-w*w,q-i,i+1.)
            bv[i,:q-i+1]=v;bt[i,:q-i+1]=t;bs[i,:q-i+1]=s
            v,t,s=table(z,1-w*w,q-i,i+1.5)
            cv[i,:q-i+1]=v;ct[i,:q-i+1]=t;cs[i,:q-i+1]=s
            v,t,s=table(w,1.,q-i,i+2.)
            dv[i,:q-i+1]=v;dt[i,:q-i+1]=t
        for m in range(M):
            i,j,k,l=rows[m]
            a,b,c,d=av[i],bv[i,j],cv[i+j,k],dv[i+j+k,l]
            fac=norm[m]
            F[m,p]=fac*a*b*c*d
            J[m,p,0]=fac*at[i]*b*c*d
            J[m,p,1]=fac*(-2*y*ass[i]*b+a*bt[i,j])*c*d
            J[m,p,2]=fac*((-2*z*ass[i]*b-2*z*a*bs[i,j])*c+a*b*ct[i+j,k])*d
            J[m,p,3]=fac*((-2*w*ass[i]*b*c-2*w*a*bs[i,j]*c-2*w*a*b*cs[i+j,k])*d+a*b*c*dt[i+j+k,l])
    return F,J


class System(base.System):
    def __init__(self,q,central):
        self.degree=q
        self.rows=np.array([(i,j,k,l) for i in range(q+1) for j in range(q+1-i) for k in range(q+1-i-j) for l in range(q+1-i-j-k) if i+j+k+l and (not central or (i+j+k+l)%2==0)])
        def logh(m,l):
            return math.log(math.pi)+(1-2*l)*math.log(2)+gammaln(m+2*l)-gammaln(m+1)-math.log(m+l)-2*gammaln(l)
        self.norm=np.array([math.exp(.5*(math.log(math.pi**2/2)-logh(i,.5)-logh(j,i+1.)-logh(k,i+j+1.5)-logh(l,i+j+k+2.))) for i,j,k,l in self.rows])
    def values_grad(self,X):
        return kernel(X,self.degree,self.rows,self.norm)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--counts',nargs='+',type=int,required=True)
    p.add_argument('--seed',type=int,default=944)
    p.add_argument('--seconds',type=int,default=100)
    p.add_argument('--central',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    src=load_rule(args.source);X=np.asarray(src['nodes']);rng=np.random.default_rng(args.seed)
    sys=System(args.degree,args.central)
    if args.central:
        d,j=cKDTree(X).query(-X)
        if d.max()>1e-10:
            raise ValueError('Antipodal warm start required')
        X=X[np.arange(len(X))<j]
    stop=time.monotonic()+args.seconds
    for target in args.counts:
        if time.monotonic()>stop:
            break
        want=target//2 if args.central else target
        F,_=sys.values_grad(X)
        Y=X.copy();keep=np.ones(len(X),bool);total=F.sum(1);norm=(F*F).sum(0)
        while keep.sum()>want:
            score=norm-2*(F.T@total)+.02*norm.mean()*rng.random(len(Y))
            score[~keep]=np.inf
            i=int(score.argmin());keep[i]=False;total-=F[:,i]
        Y=Y[keep]
        Y,e=base.fit(sys,Y,min(stop,time.monotonic()+18),iters=400)
        Z=np.vstack([Y,-Y]) if args.central else Y
        W=np.full(len(Z),atlas.VOL['hyperball']/len(Z))
        sep=cKDTree(Z).query(Z,k=2)[0][:,1].min()
        err=atlas.moment_residual('hyperball',args.degree,Z,W)
        print('result',len(Z),e,err,'sep',sep,'margin',atlas.margin('hyperball',Z),flush=True)
        if err>1e-13 or e>1e-10 or sep<1e-5 or atlas.margin('hyperball',Z)<=0:
            continue
        X=Y
        rid=f'CA-B4-{args.degree:02d}-{len(Z)}-PI-EQW'
        previous=src['reproduce']
        source=f'results/{args.source.name}' if args.source.parent.name in ('work','release','results') else f'rules/atlas/asym/equal_weights/hyperball/{args.source.name}'
        script='code/hyperball_equal_orthogonal.py'
        command=previous['command']+f' && python {script} --source {source} --degree {args.degree} --counts '+ ' '.join(map(str,args.counts))+f' --seed {args.seed} --seconds {args.seconds} --out results'+(' --central' if args.central else '')
        record=dict(id=rid,domain='hyperball',family='equal_weights',dimension=4,degree=args.degree,points=len(Z),quality='PI',origin='found',status='proposed',author='Cubature Atlas numerical search',method='Release cyclic rotations, orthonormal Cartesian Gegenbauer moment refit and balanced nearest-node deletion; '+src['method'],reproduce=dict(script=script,seed=previous.get('seed',args.seed),command=command),nodes=Z.tolist(),weights=W.tolist())
        write_rule(args.out/(rid+'.json'),record)

if __name__=='__main__':main()
