"""Batch orbit removal for full-symmetric prism rules: drop the lightest orbits, refit, adapt batch size."""
import argparse, os, sys, time, copy
from pathlib import Path
import numpy as np
os.environ.setdefault('PRISM_BLOCKED','1')
import prism_compact_extend as pce
import prism_orthogonal_search as o
import prism_full_reduce as full
from rule_io import load_rule, write_rule

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--from-rule',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=7200)
    p.add_argument('--fit-seconds',type=float,default=900)
    p.add_argument('--batch',type=float,default=0.03)
    a=p.parse_args()
    src=load_rule(a.from_rule);n=src['degree']
    rows=o.orbits(src['nodes'],src['weights'])
    sysm=pce.CompactSystem(n)
    end=time.monotonic()+a.seconds
    frac=a.batch;a.out.mkdir(parents=True,exist_ok=True)
    while time.monotonic()<end:
        N=len(rows);order=np.argsort(rows[:,4])
        k=max(1,int(round(frac*N)))
        trial=np.delete(rows,order[:k],0)
        var=sum(len(d)+1+z for d,z in o.directions(trial))
        if var<sysm.K:
            if k==1:break
            frac=max(frac/2,1/N);continue
        print(f"try remove {k} orbits: {pce.count(trial)} nodes, {len(trial)} orbits",flush=True)
        sol=pce.bounded_fit(sysm,trial,min(end,time.monotonic()+a.fit_seconds),"batch removal")
        if sol is None:
            if k==1:
                done=False
                for t in full.candidates(rows):
                    if pce.count(t)>=pce.count(rows):continue
                    var=sum(len(d)+1+z for d,z in o.directions(t))
                    if var<sysm.K:continue
                    sol=pce.bounded_fit(sysm,t,min(end,time.monotonic()+a.fit_seconds),"single candidate")
                    if sol is not None:done=True;break
                    if time.monotonic()>end:break
                if not done:break
                rows=sol
            else:
                frac=max(frac/2,1/N);continue
        else:
            rows=sol;frac=min(frac*1.4,0.06)
        X,W=o.expand(rows)
        r=copy.deepcopy(src);cnt=len(W)
        fam={"minimal_fully_symmetric":"MSYM"}.get(src.get('family'),"MSYM")
        r['id']=f"CA-W3-{n:02d}-{cnt}-PI-{fam}";r['points']=cnt
        r['nodes']=X.tolist();r['weights']=W.tolist();r['status']='proposed'
        r['method']=("Batch orbit removal (lightest orbits dropped, refit in compact D3h orthogonal basis) from "+src['id']+". "+src.get('method',''))[:2000]
        r.pop('proof',None)
        write_rule(a.out/(r['id']+'.tmp'),r);(a.out/(r['id']+'.tmp')).replace(a.out/(r['id']+'.json'))
        print("Accepted",r['id'],flush=True)
main()
