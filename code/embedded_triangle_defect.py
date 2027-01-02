"""Triangle embedded fitting with a normalized next-degree Jacobi defect target."""
import math
import numpy as np
from scipy.special import eval_jacobi
import embedded_partial_guarded as ep
import embedded_search as es
from scipy.spatial.distance import cdist, pdist
from rule_io import load_rule, write_rule
import argparse, time, shlex, sys
from pathlib import Path


class DefectPair(ep.FastPair):
    def __init__(self,*args,target=1.1,**kwargs):
        super().__init__(*args,**kwargs)
        self.target=target
        self.nj=self.degree-1

    def evaluate(self,z,jac=False):
        base=super().evaluate(z,jac)
        p,w,v=self.unpack(z)
        t=2*p[self.low_nodes,0]-1
        q=math.sqrt(self.nj+1)*eval_jacobi(self.nj,1,0,t)
        if not jac:
            return np.r_[base,q@v-self.target]
        row=np.zeros(len(z))
        row[-self.k:]=q/self.k
        row[self.low_nodes*self.d]=v*math.sqrt(self.nj+1)*(self.nj+2)*eval_jacobi(self.nj-1,2,1,t)
        return np.vstack((base,row))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--upper',type=Path,required=True)
    a.add_argument('--lower',type=Path,required=True)
    a.add_argument('--degree',type=int,required=True)
    a.add_argument('--high',type=int,required=True)
    a.add_argument('--low',type=int,required=True)
    a.add_argument('--target',type=float,default=1.1)
    a.add_argument('--seconds',type=int,default=100)
    a.add_argument('--trial-seconds',type=int,default=10)
    a.add_argument('--seed',type=int,default=2302)
    a.add_argument('--out',type=Path,required=True)
    a=a.parse_args()
    u,l=load_rule(a.upper),load_rule(a.lower)
    rng=np.random.default_rng(a.seed)
    V=es.atlas.VOL['triangle']
    h,wh=es.resize(es.chart('triangle',np.array(u['nodes'])),np.array(u['weights'])/V,a.high,rng,'triangle')
    k,wl=es.resize(es.chart('triangle',np.array(l['nodes'])),np.array(l['weights'])/V,a.low,rng,'triangle')
    x=np.r_[es.map_nodes('triangle',h),es.map_nodes('triangle',k)]
    w,v=wh*V,wl*V
    prev=math.sqrt(a.degree)*eval_jacobi(a.degree-1,1,0,2*k[:,0]-1)@wl
    target=np.copysign(a.target,prev)
    print('initial defect',prev,'target',target,flush=True)
    end=time.monotonic()+a.seconds
    s=0
    a.out.mkdir(parents=True,exist_ok=True)
    cmd='python code/embedded_triangle_defect.py '+shlex.join(sys.argv[1:])
    while s<len(v) and time.monotonic()<end:
        dist=cdist(x[s:len(w)],x[len(w):])
        found=False
        for i in np.argsort(dist.ravel())[:12]:
            ii,jj=np.unravel_index(i,dist.shape)
            xx,ww,vv,ss=ep.attach(x,w,v,ii+s,jj+s,s)
            pair=DefectPair('triangle',a.degree,len(ww),len(vv),min(end,time.monotonic()+a.trial_seconds),extra=len(vv)-ss,target=target)
            r=pair.solve(es.chart('triangle',xx),ww/ww.sum(),vv/vv.sum(),max_evaluations=900)
            if r:
                X,W,L,S=es.pair_parts(r)
                pair.deadline=end+2
                J=pair.evaluate(pair.pack(es.chart('triangle',X),W/V,L/V),True)
                sing=np.linalg.svd(J,compute_uv=False)
                rel=sing[-1]/sing[0]
                print('relative singular value',rel,'separation',pdist(X).min(),flush=True)
                if rel<1e-7 or pdist(X).min()<.001:
                    continue
                x,w,v,s=X,W,L,S
                rec=es.candidate_record('triangle',a.degree,r,(a.upper,u),cmd,a.seed)
                rec['method']='Joint positive moment fit with prescribed normalized next-degree Jacobi defect (lower source '+l['id']+'). '+rec['method']
                rec['reproduce']['script']='code/embedded_triangle_defect.py'
                write_rule(a.out/(rec['id']+'.json'),rec)
                print('FOUND',rec['id'],es.pair_cost(r),'shared',s,flush=True)
                found=True
                break
            if time.monotonic()>end:
                break
        if not found:
            return

if __name__=='__main__':
    main()
