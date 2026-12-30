"""Warm central and then unrestricted ball TW point deletion with actual normalized sqrt(1-r^2) density."""
import argparse,sys,time
from pathlib import Path
import numpy as np
import gap_search as g
import build_atlas as a
from rule_io import load_rule,write_rule
from scipy.spatial.distance import pdist

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--degree',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--seconds',type=int,default=80);p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,required=True);p.add_argument('--source',type=Path);p.add_argument('--free-warm',action='store_true');z=p.parse_args(); rng=np.random.default_rng(z.seed);stop=time.monotonic()+z.seconds
 z.out.mkdir(parents=True,exist_ok=True); best=None
 def save(X,W):
  N=len(W);rid=f'CA-B3-{z.degree:02d}-{N}-PI-TW';dev=a.theoretical_weight_deviation('ball',X,W);err=a.moment_residual('ball',z.degree,X,W)
  assert dev<1e-13 and err<3e-14 and min(W)>0 and a.margin('ball',X)>0
  print('SAVE',rid,err,dev,'minsep',pdist(X).min(), 'margin',a.margin('ball',X),flush=True)
  cmd=f'python code/ball_tw_continue.py --degree {z.degree} --seed {z.seed} --start {z.start} --seconds {z.seconds} --out results'+(f' --source {z.source}' if z.source else '')+(' --free-warm' if z.free_warm else '')
  method='Normalized sqrt(1-r^2) theoretical weights; Gram-whitened warm continuation, deletion of central pairs and symmetry release'
  seed=z.seed
  if z.source:
   source=load_rule(z.source);method+=' '+source.get('method','')
   prior=source.get('reproduce',{})
   if prior.get('command'):cmd=prior['command']+' && '+cmd
   if prior.get('seed') is not None:seed=prior['seed']
  write_rule(z.out/(rid+'.json'),dict(id=rid,family='theoretical_weights',domain='ball',degree=z.degree,dimension=3,points=N,quality='PI',origin='found',status='proposed',author='Cubature Atlas numerical search',nodes=X.tolist(),weights=W.tolist(),method=method,reproduce=dict(script='code/ball_tw_continue.py',seed=seed,command=cmd)))
 if z.source:
  old=load_rule(z.source); X=np.asarray(old['nodes']);W=np.asarray(old['weights']);src=(X,W)
 else: src=None
 def fit(N,central,starts,secs=4,tries=3):
  return g.search('ball',z.degree,'TW',[N],int(rng.integers(1<<30)),tries,None,central,starts=starts,deadline=min(stop,time.monotonic()+secs))
 def pairs(X):
  out=[]; used=set()
  for i,t in enumerate(X):
   if i in used or np.linalg.norm(t)<1e-9:continue
   j=np.argmin(np.linalg.norm(X+t,axis=1));out.append(t);used|={i,j}
  return np.array(out)
 if z.free_warm and src:
  best=fit(len(src[1]),False,[src],5,1)
  if best: save(*best)
 for N in ([] if best else range(z.start,z.start+20,2)):
  if time.monotonic()>=stop:break
  starts=[]
  if src:
   x=pairs(src[0]); n=N//2
   if n>=len(x):
    E=rng.normal(size=(n-len(x),3));E/=np.linalg.norm(E,axis=1)[:,None];E*=rng.uniform(.45,.95,(len(E),1));x=np.vstack([x,E]);xx=np.vstack([x,-x]);starts=[(xx,np.ones(N)/N)]
  best=fit(N,True,starts,10,7)
  if best:save(*best);break
 if not best:return
 while not z.free_warm and time.monotonic()<stop:
  X,W=best;N=len(W);x=pairs(X);found=None
  if len(x)*2!=N:break
  for NN in [N-2,N-1]:
   if NN%2:continue
   order=np.argsort(np.linalg.norm(x,axis=1))[::-1];starts=[]
   for k in order:
    y=np.delete(x,k,0);y=np.vstack([y,-y]);starts.append((y,np.ones(NN)/NN))
   found=fit(NN,True,starts,12,len(starts))
   if found:break
  if not found:break
  best=found;save(*best)
 # Release central symmetry, delete the lightest or merge nearest two nodes.
 while time.monotonic()<stop:
  X,W=best;N=len(W); starts=[]
  for k in np.argsort(W)[:min(12,N)]: starts.append((np.delete(X,k,0),np.delete(W,k)))
  found=fit(N-1,False,starts,15,len(starts));
  if not found:break
  best=found;save(*best)
if __name__=='__main__':main()
