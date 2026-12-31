"""Stable orthogonal axial derivatives for joint embedded pairs."""
import argparse
from functools import lru_cache
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist, pdist

import embedded_search as es
from embedded_partial_merge import CartesianPair, attach
from rule_io import load_rule, write_rule


class Basis:
    def __init__(self, domain, n):
        from round_volume_warm import modes
        self.domain = domain
        self.degree = n
        self.mode = modes(n, 'none')
        # Prism has the same dimension as an unrestricted solid moment space.
        self.rhs = np.zeros(len(self.mode))
        self.rhs[0] = 1.

    def eval(self, x, jac=False):
        if self.domain == 'cylinder':
            from cylinder_tw_orthogonal import eval_basis
            F, G = eval_basis(x, self.mode, self.degree)
        elif self.domain == 'cone':
            from embedded_cone_basis import cone_basis
            F, G = cone_basis(x, self.mode, self.degree)
        elif self.domain == 'prism':
            from embedded_prism_basis import prism_basis
            F, G = prism_basis(x, self.degree)
        else:
            raise ValueError(self.domain)
        return (F, [G[:,:,i] for i in range(3)]) if jac else F


@lru_cache(maxsize=16)
def cached_basis(domain, degree):
    return Basis(domain, degree)


class AnalyticPair(CartesianPair):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.high = cached_basis(self.domain,self.degree)
        self.low = cached_basis(self.domain,self.degree-2)

    def evaluate(self,z,jac=False):
        if time.monotonic()>self.deadline:
            raise es.Deadline
        x,w,v=self.unpack(z)
        ah=self.high.eval(x[:self.n],jac)
        al=self.low.eval(x[self.low_nodes],jac)
        if not jac:
            return np.r_[ah@w-self.high.rhs,al@v-self.low.rhs]
        ah,dah=ah
        al,dal=al
        out=np.zeros((self.equations,self.unknowns))
        m=self.high_dim
        out[:m,self.offset:self.offset+self.n]=ah/self.n
        out[m:,-self.k:]=al/self.k
        for axis in range(self.d):
            out[:m,axis:self.n*self.d:self.d]=dah[axis]*w
            out[m:,self.low_nodes*self.d+axis]=dal[axis]*v
        return out

    def project(self,z,lo,hi):
        if self.domain!="cone":
            return super().project(z,lo,hi)
        z=np.clip(z,lo,hi)
        x=z[:self.offset].reshape(self.total,self.d)
        eps=2e-6
        x[:,2]=np.clip(x[:,2],2*eps,1-eps)
        r=np.linalg.norm(x[:,:2],axis=1)
        x[:,:2]*=np.minimum(1.,(x[:,2]-eps)/np.maximum(r,1e-20))[:,None]
        return z

    def constraints(self):
        lo,hi=super().constraints()
        lo[self.offset:]=.003
        return lo,hi


def resize(x,w,n,rng,domain):
    if n <= len(w):
        return es.resize(x,w,n,rng,domain)
    x, w = x.copy(), w.copy()
    while len(w) < n:
        pool = rng.random((300,x.shape[1]))
        xp=es.map_nodes(domain,x)
        cand=es.map_nodes(domain,pool)
        idx=np.argmax(cdist(cand,xp).min(axis=1))
        new_mass=.5/n
        x=np.vstack((x,pool[idx]))
        w=np.r_[w*(1-new_mass),new_mass]
    return x,w/w.sum()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upper',type=Path,required=True)
    parser.add_argument('--lower',type=Path,required=True)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--high',type=int,required=True)
    parser.add_argument('--low',type=int,required=True)
    parser.add_argument('--seconds',type=int,default=60)
    parser.add_argument('--trial-seconds',type=int,default=12)
    parser.add_argument('--seed',type=int,default=1311)
    parser.add_argument('--jitter',type=float,default=.035)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--existing',type=Path)
    args=parser.parse_args()
    up,lo=load_rule(args.upper),load_rule(args.lower)
    dom,q=up['domain'],args.degree
    volume=es.atlas.VOL[dom]
    rng=np.random.default_rng(args.seed)
    end=time.monotonic()+args.seconds
    args.out.mkdir(exist_ok=True,parents=True)
    cmd='python code/embedded_axial_orthogonal.py '+shlex.join(sys.argv[1:])
    def trial(t,end_trial):
        x,w,v,s=es.pair_parts(t)
        if len(v)>=len(w):
            return None
        pair=AnalyticPair(dom,q,len(w),len(v),min(end,end_trial),extra=len(v)-s)
        r=pair.solve(x,w/w.sum(),v/v.sum(),max_evaluations=900)
        if r is None:
            return None
        x,w,v,s=es.pair_parts(r)
        pair.deadline=end+2.
        j=pair.evaluate(pair.pack(x,w/volume,v/volume),True)
        sing=np.linalg.svd(j,compute_uv=False)
        rel=sing[-1]/sing[0]
        sep=pdist(x).min()
        print('rank relative',rel,'union separation',sep,flush=True)
        if rel<1e-10 or sep<.003:
            return None
        return r
    best=None
    for attempt in range(20):
        if time.monotonic()>=end:
            break
        if args.existing and attempt==0:
            ex=load_rule(args.existing)
            t=es.stored_start(dom,q,ex,1)
        else:
            h,wh=resize(es.chart(dom,np.asarray(up['nodes'])),np.asarray(up['weights'])/volume,args.high,rng,dom)
            l,wl=resize(es.chart(dom,np.asarray(lo['nodes'])),np.asarray(lo['weights'])/volume,args.low,rng,dom)
            x=np.r_[es.map_nodes(dom,h),es.map_nodes(dom,l)]
            w,v=wh*volume,wl*volume
            dist=cdist(x[:len(w)],x[len(w):])
            nearest=np.argsort(dist.ravel())[:12]
            a,b=np.unravel_index(rng.choice(nearest),dist.shape)
            xx,ww,vv,ss=attach(x,w,v,a,b,0)
            t=es.pair_result(xx,ww,vv,ss)
        if t is None:
            continue
        x,w,v,s=es.pair_parts(t)
        x=x+rng.normal(0,args.jitter,x.shape)
        t=es.pair_result(x,w,v,s)
        r=trial(t,time.monotonic()+args.trial_seconds)
        if r is not None:
            best=r
            break
    if best is None:
        return
    while time.monotonic()<end:
        rec=es.candidate_record(dom,q,best,(args.existing,load_rule(args.existing)) if args.existing else (args.upper,up),cmd,args.seed)
        rec['method']='Stable normalized Zernike-Jacobi orthogonal axial derivatives, independently jittered positive starts, then union deletion. '+rec['method']
        rec['reproduce']['script']='code/embedded_axial_orthogonal.py'
        fn=args.out/(rec['id']+'.json')
        write_rule(fn,rec)
        print('FOUND',fn,es.pair_cost(best),es.pair_parts(best)[3],flush=True)
        candidates=list(es.elimination_starts(best))
        oldcost=es.pair_cost(best)
        # Interleave lower-only deletions, physical merges and upper deletions.
        NX,NW,NV,NS=es.pair_parts(best)
        groups=[[],[],[],[]]
        for t in candidates:
            tx,tw,tv,ts=es.pair_parts(t)
            bucket=0 if ts>NS else 1 if len(tv)<len(NV) else 2 if len(tw)<len(NW) else 3
            groups[bucket].append(t)
        candidates=[]
        for i in range(max(map(len,groups))):
            for group in groups:
                if i<len(group):
                    candidates.append(group[i])
        found=False
        for t in candidates:
            if time.monotonic()>=end:
                break
            if es.pair_cost(t)>=oldcost:
                continue
            r=trial(t,time.monotonic()+min(8,args.trial_seconds))
            if r is not None:
                best=r
                found=True
                break
        if not found:
            return

if __name__=='__main__':
    main()
