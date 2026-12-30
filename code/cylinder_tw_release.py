"""Release antipodal symmetry and remove one node at a time from a cylinder TW warm rule."""
import argparse,time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist,squareform
from rule_io import load_rule,write_rule
import gap_search as g
import build_atlas as a
from cylinder_tw_warm import density

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--degree',type=int,required=True);ap.add_argument('--seed',type=int,default=1825);ap.add_argument('--seconds',type=int,default=80);ap.add_argument('--source',required=True);ap.add_argument('--out',type=Path,required=True);opt=ap.parse_args();opt.out.mkdir(exist_ok=True,parents=True);end=time.monotonic()+opt.seconds;rng=np.random.default_rng(opt.seed);X=np.array(load_rule(opt.source)['nodes'])
 while time.monotonic()<end:
  D=squareform(pdist(X));np.fill_diagonal(D,np.inf);ranking=np.argsort(density(X)*D.min(1))
  ok=False
  for i in ranking[:6]:
   Y=np.delete(X,i,axis=0)
   hit=g.search('cylinder',opt.degree,'TW',[len(Y)],opt.seed,1,None,central=False,starts=[(Y,density(Y))],deadline=min(end,time.monotonic()+15))
   if hit is None:continue
   Y,W=hit
   if a.margin('cylinder',Y)<=1e-7:continue
   rid=f'CA-Y3-{opt.degree:02d}-{len(Y)}-PI-TW'
   assert a.theoretical_weight_deviation('cylinder',Y,W)<a.THEO_WEIGHT_TOL
   rr=dict(id=rid,family='theoretical_weights',domain='cylinder',dimension=3,degree=opt.degree,points=len(Y),quality='PI',origin='found',author='OpenAI Codex (AI-assisted)',status='proposed',nodes=Y.tolist(),weights=W.tolist(),method='Release antipodal symmetry and remove single points, maintaining normalized sqrt((1-r²)(1-z²)) weights.',reproduce=dict(script='code/cylinder_tw_release.py',seed=opt.seed,command=f'python code/cylinder_tw_release.py --degree {opt.degree} --seed {opt.seed} --source {opt.source} --seconds {opt.seconds} --out results'))
   write_rule(opt.out/(rid+'.json'),rr);print('ACCEPT',rid,a.moment_residual('cylinder',opt.degree,Y,W),a.theoretical_weight_deviation('cylinder',Y,W),a.margin('cylinder',Y),pdist(Y).min(),flush=True)
   X=Y;ok=True;break
  if not ok:break
if __name__=='__main__':main()
