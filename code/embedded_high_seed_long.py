"""Embedded joint fits retaining higher-degree warm coordinates at initialization."""
import argparse, time, shlex, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, nnls
import embedded_search as es
from rule_io import load_rule,write_rule

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upper',required=True)
    p.add_argument('--lower',required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--high',type=int,required=True)
    p.add_argument('--low',type=int,nargs='+',required=True)
    p.add_argument('--seconds',type=int,default=50)
    p.add_argument('--trial-seconds',type=float,default=30)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    up=load_rule(a.upper)
    lo=load_rule(a.lower)
    dom=up['domain']
    v=es.atlas.VOL[dom]
    rng=np.random.default_rng(a.seed)
    deadline=time.monotonic()+a.seconds
    a.out.mkdir(exist_ok=True,parents=True)
    cmd='python code/embedded_high_seed_long.py '+shlex.join(sys.argv[1:])
    for k in a.low:
        for t in range(7):
            if time.monotonic()>=deadline:
                return
            ph,wh=es.resize(es.chart(dom,np.array(up['nodes'])),np.array(up['weights'])/v,a.high,rng)
            pl,wl=es.resize(es.chart(dom,np.array(lo['nodes'])),np.array(lo['weights'])/v,k,rng)
            if t%2:
                pl=np.clip(pl+rng.normal(0,.035,pl.shape),es.EPS,1-es.EPS)
            d=np.linalg.norm(ph[:,None,:]-pl[None,:,:],axis=2)
            ii,jj=linear_sum_assignment(d)
            order=list(ii)+[i for i in range(len(wh)) if i not in ii]
            ph,wh=ph[order],wh[order]
            wl=wl[jj]
            b,rhs=es.moment_system(dom,a.degree-2,ph[:k])
            wfit,err=nnls(b,rhs)
            wl=.3*wl+.7*(wfit+1e-8)/(wfit.sum()+k*1e-8)
            # Retain exact upper nodes initially, or perturb to release symmetry.
            if t>1:
                ph=np.clip(ph+rng.normal(0,.006*t,ph.shape),es.EPS,1-es.EPS)
            r=es.PairSystem(dom,a.degree,a.high,k,min(deadline,time.monotonic()+a.trial_seconds)).solve(ph,wh,wl,max_evaluations=550)
            if r:
                rec=es.candidate_record(dom,a.degree,r,(Path(a.upper),up),cmd,a.seed)
                rec['reproduce']['script']='code/embedded_high_seed_long.py'
                write_rule(a.out/(rec['id']+'.json'),rec)
                print('FOUND',rec['id'],k,flush=True)
                return
if __name__=='__main__':main()
