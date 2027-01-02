"""Release spherical PI rules into compact jointly embedded fits."""
import argparse
from pathlib import Path
import time,sys,shlex
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist,pdist
import embedded_search as es
from embedded_partial_guarded import FastPair,attach
from rule_io import load_rule,write_rule
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--seed',type=int,default=25010)
ap.add_argument('--seconds',type=int,default=65)
ap.add_argument('--out',type=Path,required=True)
a=ap.parse_args()
rng=np.random.default_rng(a.seed)
a.out.mkdir(parents=True,exist_ok=True)
end=time.monotonic()+a.seconds
dom='sphere'; q=10; vol=es.atlas.VOL[dom]
up=Path('rules/atlas/asym/PI/sphere/CA-S2-11-48-PI-MPC.json')
low=Path('rules/atlas/asym/PI/sphere/CA-S2-08-28-PI-MPC.json')
u,l=load_rule(up),load_rule(low)
X,Y=np.array(u['nodes']),np.array(l['nodes'])
W,V=np.array(u['weights']),np.array(l['weights'])
best=None
for nh,nl in [(48,28),(48,30),(50,30),(50,32),(48,32),(47,30)]:
 for trial in range(3):
  if time.monotonic()>end:break
  xp,w=es.resize(es.chart(dom,X),W/vol,nh,rng,dom)
  yp,v=es.resize(es.chart(dom,Y),V/vol,nl,rng,dom)
  x,y=es.map_nodes(dom,xp),es.map_nodes(dom,yp)
  j,k=rng.integers(nh),rng.integers(nl)
  R=Rotation.align_vectors(x[j:j+1],y[k:k+1])[0]
  y=Rotation.from_rotvec(rng.uniform(0,2*np.pi)*x[j]).apply(R.apply(y))
  x,w,v,s=attach(np.vstack([x,y]),w*vol,v*vol,j,k,0)
  x+=rng.normal(0,.005,x.shape);x/=np.linalg.norm(x,axis=1)[:,None]
  pair=FastPair(dom,q,nh,nl,min(end,time.monotonic()+5),extra=nl-s)
  fit=pair.solve(es.chart(dom,x),w/vol,v/vol,max_evaluations=180)
  if fit is None:continue
  x,w,v,s=es.pair_parts(fit);pair.deadline=end+2
  jac=pair.evaluate(pair.pack(es.chart(dom,x),w/vol,v/vol),True)
  sv=np.linalg.svd(jac,compute_uv=False)
  print('rank',sv[-1]/sv[0],'sep',pdist(x).min(),flush=True)
  if sv[-1]/sv[0]<1e-10 or pdist(x).min()<.003:continue
  while time.monotonic()<end:
   x,w,v,s=es.pair_parts(fit)
   if best is None or es.pair_cost(fit)<best:
    best=es.pair_cost(fit)
    rec=es.candidate_record(dom,q,fit,(up,u),'python code/embedded_sphere_rankwarm.py '+shlex.join(sys.argv[1:]),a.seed)
    rec['method']='Rigid angular alignment, joint degree release with short damped Newton and actual support reduction. '+rec['method']
    rec['reproduce']['script']='code/embedded_sphere_rankwarm.py'
    write_rule(a.out/(rec['id']+'.json'),rec)
    print('FOUND',nh,nl,s,best,flush=True)
   d=cdist(x[s:nh],x[nh:])
   if d.size==0:break
   merged=False
   for idx in np.argsort(d.ravel())[:5]:
    i,j=np.unravel_index(idx,d.shape)
    xx,ww,vv,ss=attach(x,w,v,i+s,j+s,s)
    xx/=np.linalg.norm(xx,axis=1)[:,None]
    p=FastPair(dom,q,nh,nl,min(end,time.monotonic()+4),extra=nl-ss)
    r=p.solve(es.chart(dom,xx),ww/vol,vv/vol,180)
    if r is not None and pdist(r[0]).min()>.003:
     p.deadline=end+1
     jj=p.evaluate(p.pack(es.chart(dom,r[0]),r[1]/vol,r[2]/vol),True)
     vals=np.linalg.svd(jj,compute_uv=False)
     if vals[-1]/vals[0]>1e-10:
      fit=r;merged=True;break
   if not merged:break
