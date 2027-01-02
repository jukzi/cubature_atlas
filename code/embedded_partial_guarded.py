"""Start from separate positive rules and merge physical nodes progressively."""
import argparse
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.linalg import solve as symmetric_solve

import embedded_search as es
from rule_io import load_rule, write_rule


class InteriorPair(es.PairSystem):
    """Use a small strictly positive weight and chart margin in the search."""
    def constraints(self):
        lo, hi = super().constraints()
        lo[self.offset:] = 1e-3
        lo[:self.offset] = 2e-6
        hi[:self.offset] = 1-2e-6
        return lo, hi

    def solve(self,p,wh,wl,max_evaluations=250):
        z=self.pack(p,wh,wl)
        lo,hi=self.constraints()
        z=np.maximum(z,lo+1e-9)
        z=np.minimum(z,hi-1e-9)
        return super().solve(*self.unpack(z),max_evaluations=max_evaluations)


class FastPair(InteriorPair):
    """Damped row-space Newton, with actual residual acceptance and box projection."""
    def start_points(self,x):
        return es.chart(self.domain,x)

    def finish_points(self,p):
        return es.map_nodes(self.domain,p)

    def project(self,z,lo,hi):
        return np.clip(z,lo,hi)

    def solve(self, p, wh, wl, max_evaluations=250):
        z=self.pack(p,wh,wl)
        lo,hi=self.constraints()
        z=np.maximum(z,lo+1e-9)
        z=np.minimum(z,hi-1e-9)
        z=self.project(z,lo,hi)
        best=float("inf")
        best_z=None
        damping=1e-7
        try:
            for _ in range(max_evaluations):
                f=self.evaluate(z)
                err=float(np.max(np.abs(f)))
                if err<best:
                    best,best_z=err,z.copy()
                if err<2e-13:
                    break
                j=self.evaluate(z,True)
                norm=np.sqrt(np.sum(j*j,axis=0))
                scale=np.minimum(10.,1./np.maximum(norm,1e-6))
                gradient=j.T@f
                blocked=((z<=lo+1e-9)&(gradient>0)) | ((z>=hi-1e-9)&(gradient<0))
                scale[blocked]=0
                A=j*scale
                gram=A@A.T
                diagonal=np.mean(gram.diagonal())
                accepted=False
                for attempt in range(8):
                    regular=gram.copy()
                    regular.flat[::len(f)+1]+=max(1e-15,damping*diagonal)
                    step=-(A.T@symmetric_solve(regular,f,assume_a="pos"))*scale
                    f2=np.dot(f,f)
                    for factor in (1.,.5,.25,.125,.0625):
                        trial=self.project(z+factor*step,lo,hi)
                        rr=self.evaluate(trial)
                        if np.dot(rr,rr)<f2:
                            z=trial
                            damping=max(1e-13,damping*.25)
                            accepted=True
                            break
                    if accepted:
                        break
                    damping=min(1.,damping*10)
                if not accepted:
                    break
        except es.Deadline:
            pass
        print(f"fast q{self.degree-2}/{self.degree} {self.k}/{self.n}, shared {self.shared}, evaluations {self.total}: residual {best:.3e}",flush=True)
        if best_z is None or best>es.atlas.RES_TOL:
            return None
        p,w,v=self.unpack(best_z)
        x=self.finish_points(p)
        V=es.atlas.VOL[self.domain]
        result=es.pair_result(x,w*V,v*V,self.shared)
        return result if es.valid_pair(self.domain,self.degree,*result) else None


class CartesianPair(FastPair):
    """Use Cartesian derivatives instead of bounded polar/simplex chart steps."""
    def start_points(self,x):
        return x

    def finish_points(self,p):
        return p

    def constraints(self):
        lo,hi=super().constraints()
        lo[:self.offset]=-2
        hi[:self.offset]=2
        return lo,hi

    def project(self,z,lo,hi):
        z=np.clip(z,lo,hi)
        x=z[:self.offset].reshape(self.total,self.d)
        eps=2e-6
        if self.domain=="cylinder":
            r=np.linalg.norm(x[:,:2],axis=1)
            x[:,:2]*=np.minimum(1.,(1-eps)/np.maximum(r,1e-20))[:,None]
            x[:,2]=np.clip(x[:,2],-1+eps,1-eps)
        elif self.domain=="shell":
            r=np.linalg.norm(x,axis=1)
            x*= (np.clip(r,.5+eps,1-eps)/np.maximum(r,1e-20))[:,None]
        elif self.domain in ("prism","pentatope"):
            count=2 if self.domain=="prism" else self.d
            y=x[:,:count]
            y[:]=np.maximum(y,eps)
            y*=np.minimum(1.,(1-eps)/np.sum(y,axis=1))[:,None]
            if self.domain=="prism":
                x[:,2]=np.clip(x[:,2],-1+eps,1-eps)
        else:
            raise ValueError("unsupported Cartesian domain")
        return z

    def basis(self,degree,x):
        b=es.interp.evaluation_matrix(self.domain,degree,x).T
        b*=np.sqrt(es.atlas.VOL[self.domain])
        rhs=np.zeros(len(b))
        rhs[0]=b[0,0]
        return b,rhs

    def evaluate(self,z,jac=False):
        if time.monotonic()>self.deadline:
            raise es.Deadline
        x,w,v=self.unpack(z)
        ah,rh=self.basis(self.degree,x[:self.n])
        al,rl=self.basis(self.degree-2,x[self.low_nodes])
        if not jac:
            return np.r_[ah@w-rh,al@v-rl]
        out=np.zeros((self.equations,self.unknowns))
        m=self.high_dim
        out[:m,self.offset:self.offset+self.n]=ah/self.n
        out[m:,-self.k:]=al/self.k
        h=2e-6
        for axis in range(self.d):
            plus=x.copy()
            minus=x.copy()
            plus[:,axis]+=h
            minus[:,axis]-=h
            A=(self.basis(self.degree,plus[:self.n])[0]-self.basis(self.degree,minus[:self.n])[0])/(2*h)
            B=(self.basis(self.degree-2,plus[self.low_nodes])[0]-self.basis(self.degree-2,minus[self.low_nodes])[0])/(2*h)
            out[:m,axis:self.n*self.d:self.d]=A*w
            out[m:,self.low_nodes*self.d+axis]=B*v
        return out


def attach(x,w,v,i,j,s):
    n=len(w)
    # Merge one high-only and one low-only node; lower weight stays independent.
    high=list(range(s))+[i]+[t for t in range(s,n) if t!=i]
    low=list(range(s))+[j]+[t for t in range(s,len(v)) if t!=j]
    xx=x[high+[n+t-s for t in low[s+1:]]].copy()
    xx[s]=(x[i]+x[n+j-s])/2
    return xx,w[high],v[low],s+1


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--upper',type=Path,required=True)
    a.add_argument('--lower',type=Path,required=True)
    a.add_argument('--degree',type=int,required=True)
    a.add_argument('--high',type=int,required=True)
    a.add_argument('--low',type=int,required=True)
    a.add_argument('--seconds',type=int,default=80)
    a.add_argument('--trial-seconds',type=int,default=12)
    a.add_argument('--seed',type=int,default=2026123112)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--fast',action='store_true')
    a.add_argument('--cartesian',action='store_true')
    a=a.parse_args()
    up,lo=load_rule(a.upper),load_rule(a.lower)
    dom=up['domain']
    D=es.atlas.VOL[dom]
    rng=np.random.default_rng(a.seed)
    end=time.monotonic()+a.seconds
    a.out.mkdir(exist_ok=True,parents=True)
    cmd='python code/embedded_partial_guarded.py '+shlex.join(sys.argv[1:])
    h,wh=es.resize(es.chart(dom,np.asarray(up['nodes'])),np.asarray(up['weights'])/D,a.high,rng,dom)
    l,wl=es.resize(es.chart(dom,np.asarray(lo['nodes'])),np.asarray(lo['weights'])/D,a.low,rng,dom)
    # Move resampled nodes away from chart endpoints.
    x=np.r_[es.map_nodes(dom,h),es.map_nodes(dom,l)]
    w,v=wh*D,wl*D
    s=0
    best=None
    while s<len(v) and time.monotonic()<end:
        n=len(w)
        dist=cdist(x[s:n],x[n:])
        ranking=np.argsort(dist.ravel())[:12]
        found=False
        for k in ranking:
            ii,jj=np.unravel_index(k,dist.shape)
            xx,ww,vv,ss=attach(x,w,v,ii+s,jj+s,s)
            try:
                pair=(CartesianPair if a.cartesian else FastPair if a.fast else InteriorPair)(dom,a.degree,len(ww),len(vv),
                    min(end,time.monotonic()+a.trial_seconds),extra=len(vv)-ss)
                initial=xx if a.cartesian else es.chart(dom,xx)
                r=pair.solve(initial,ww/ww.sum(),vv/vv.sum(),max_evaluations=600)
                if r:
                    # Rank check in scaled orthogonal coordinates as a conditioning safeguard.
                    X,W,V,S=es.pair_parts(r)
                    pair.deadline=end+2
                    jac=pair.evaluate(pair.pack(X if a.cartesian else es.chart(dom,X),W/D,V/D),True)
                    sing=np.linalg.svd(jac,compute_uv=False)
                    rel=sing[-1]/sing[0]
                    print('rank relative',rel,flush=True)
                    if rel<1e-7 or pdist(X).min()<.003:
                        print('reject rank',flush=True)
                        continue
                    x,w,v,s=X,W,V,S
                    rec=es.candidate_record(dom,a.degree,r,(a.upper,up),cmd,a.seed)
                    rec['method']='Successive nearest physical node coalescence with a positive search floor; lower source '+lo['id']+'. '+rec['method']
                    rec['reproduce']['script']='code/embedded_partial_guarded.py'
                    write_rule(a.out/(rec['id']+'.json'),rec)
                    print('FOUND',rec['id'],es.pair_cost(r),'shared',s,flush=True)
                    best=r
                    found=True
                    break
            except es.Deadline:
                pass
            if time.monotonic()>=end:
                break
        if not found:
            return

if __name__=='__main__':
    main()
