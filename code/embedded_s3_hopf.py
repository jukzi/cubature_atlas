"""Hopf circle product embedded warm pair with aligned polygons."""
import argparse,time,sys,shlex
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist,pdist
import embedded_search as es
from embedded_partial_guarded import FastPair,attach
from hopf_lift import lift
from rule_io import load_rule,write_rule
ap=argparse.ArgumentParser()
ap.add_argument('--seed',type=int,default=26012)
ap.add_argument('--seconds',type=int,default=65)
ap.add_argument('--out',type=Path,required=True)
a=ap.parse_args(); rng=np.random.default_rng(a.seed);end=time.monotonic()+a.seconds
d='sphere3';q=10;vol=es.atlas.VOL[d]
src=Path('rules/atlas/asym/PI/sphere/CA-S2-05-12-PI-MPC.json')
base=load_rule(src); b=dict(base); b['nodes']=np.c_[b['nodes'],b['weights']].tolist()
X,W=lift(b,10,12);Y,V=lift(b,8,9)
dist=cdist(Y,X);ij=dist.argmin(1); shared=np.flatnonzero(dist.min(1)<1e-12); rest=np.setdiff1d(np.arange(len(Y)),shared)
order=np.r_[ij[shared],np.setdiff1d(np.arange(len(X)),ij[shared])]
x=np.r_[X[order],Y[rest]];w=W[order];v=V[np.r_[shared,rest]];s=len(shared)
n,k=len(w),len(v)
print('product',n,k,s,len(x),es.valid_pair(d,q,x,w,v,s),flush=True)
def unit(x):return x/np.linalg.norm(x,axis=1)[:,None]
def solve(x,w,v,s,seconds):
 p=FastPair(d,q,len(w),len(v),min(end,time.monotonic()+seconds),extra=len(v)-s)
 r=p.solve(es.chart(d,x),w/vol,v/vol,max_evaluations=250)
 if r is None:return
 x,w,v,s=es.pair_parts(r);p.deadline=time.monotonic()+4
 j=p.evaluate(p.pack(es.chart(d,x),w/vol,v/vol),True)
 sv=np.linalg.svd(j,compute_uv=False)
 print('rank',sv[-1]/sv[0],'sep',pdist(x).min(),flush=True)
 if sv[-1]/sv[0]>1e-10 and pdist(x).min()>.003:return r
# release product symmetry to avoid structurally singular joint chart
r=solve(unit(x+rng.normal(0,.002,x.shape)),w,v,s,20)
a.out.mkdir(parents=True,exist_ok=True)
while r is not None and time.monotonic()<end:
 x,w,v,s=es.pair_parts(r)
 if len(x)<216:
  rec=es.candidate_record(d,q,r,None,'python code/embedded_s3_hopf.py '+shlex.join(sys.argv[1:]),a.seed)
  rec['method']='Aligned Hopf fiber polygons, joint symmetry release and nearest-overlap reduction. '+rec['method']+' Base rule: '+base['method']
  prev=base.get('reproduce',{})
  rec['reproduce']['command']=prev.get('command','')+' && '+f'python code/embedded_s3_hopf.py --seed {a.seed} --seconds {a.seconds} --out results'
  rec['reproduce']['seed']=[prev.get('seed',0),a.seed]
  rec['author']='ChatGPT'
  rec['reproduce']['script']='code/embedded_s3_hopf.py'
  write_rule(a.out/(rec['id']+'.json'),rec)
  print('FOUND',len(x),len(w),len(v),s,flush=True)
 dist=cdist(x[s:n],x[n:])
 r=None
 for i in np.argsort(dist.ravel())[:4]:
  j,l=np.unravel_index(i,dist.shape);xx,ww,vv,ss=attach(x,w,v,j+s,l+s,s)
  r=solve(unit(xx),ww,vv,ss,8)
  if r is not None:break
