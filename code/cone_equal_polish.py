"""Refine existing equal-weight cone rule retaining full polynomial moments."""
import argparse,sys,math
from pathlib import Path
import numpy as np
from cone_eqw_gap import collapsed, physical, fit
from scipy.spatial.distance import pdist
from round_volume_warm import verify
from rule_io import load_rule,write_rule
p=argparse.ArgumentParser()
p.add_argument('--from-rule',required=True)
p.add_argument('--seed',type=int,default=1730)
p.add_argument('--jitter',type=float,default=0)
p.add_argument('--out',required=True,type=Path)
a=p.parse_args()
r=load_rule(a.from_rule);n=r['degree'];X=np.array(r['nodes']);W=np.full(len(X),math.pi/3/len(X))
q=collapsed(X)
q+=np.random.default_rng(a.seed).normal(0,a.jitter,q.shape)
q,err,it=fit(q,n,30,margin=1e-5)
X=physical(q)
ok,mono,margin=verify('cone',n,X,W)
print(err,it,mono,margin,pdist(X).min(),flush=True)
if not (ok and err<1e-12 and mono<1e-13 and pdist(X).min()>1e-5):raise ValueError('fit failed')
r['nodes']=X.tolist();r['weights']=W.tolist();r['status']='proposed';r['method']='Fixed equal weights, collapsed-coordinate orthogonal moment polishing. '+r['method']
r['reproduce']=dict(script='code/cone_equal_polish.py',seed=a.seed,command=r['reproduce']['command']+' && python code/cone_equal_polish.py --from-rule '+a.from_rule+' --seed '+str(a.seed)+' --jitter '+str(a.jitter)+' --out results')
a.out.mkdir(parents=True,exist_ok=True)
write_rule(a.out/(r['id']+'.json'),r)
