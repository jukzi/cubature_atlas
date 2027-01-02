import sys,time
from pathlib import Path
import numpy as np
from rule_io import load_rule,write_rule
import embedded_search as es
r=load_rule(sys.argv[1]); rng=np.random.default_rng(int(sys.argv[2])); out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
d,q=r['domain'],r['degree'];vol=es.atlas.VOL[d];x=np.array(r['nodes']);w=np.array(r['weights']); ind=np.array([i for i,_ in r['embedding']['weights']]);v=np.array([a for _,a in r['embedding']['weights']]);order=np.r_[ind,np.setdiff1d(np.arange(len(x)),ind)];x=x[order];w=w[order]
j=int(np.argmin(v))
perm=np.r_[np.delete(np.arange(len(v)),j),j,np.arange(len(v),len(x))]
x=x[perm];w=w[perm];v=np.delete(v,j);v*=vol/v.sum()
p=es.chart(d,x); end=time.monotonic()+20
if len(sys.argv)>4:
  n=int(sys.argv[4]); h,m=es.resize(p[len(v):],w[len(v):]/w[len(v):].sum(),n-len(v),rng); p=np.vstack([p[:len(v)],h]); w=np.r_[w[:len(v)],m*w[len(v):].sum()]; x=es.map_nodes(d,p)
class SafeSystem(es.PairSystem):
  def constraints(self):
    lo,hi=super().constraints()
    hi[:self.offset:self.d]=.9995
    lo[self.offset:]=.0002
    return lo,hi
w=np.maximum(w,.0002*vol/len(w)); v=np.maximum(v,.0002*vol/len(v))
for t in range(10):
  if time.monotonic()>end:break
  start=np.clip(p+rng.normal(0,.0001*(t+1),p.shape),1e-8,1-1e-8)
  start[:,0]=np.minimum(start[:,0],.9994)
  s=SafeSystem(d,q,len(x),len(v),min(end,time.monotonic()+8))
  res=s.solve(start,w/vol,v/vol,max_evaluations=400)
  if res:
    rr=es.candidate_record(d,q,res,None,'Refit warm embedded rule from seed '+str(r['reproduce']),int(sys.argv[2]));f=out/(str(t)+'-'+rr['id']+'.json');write_rule(f,rr);print(f,flush=True)
