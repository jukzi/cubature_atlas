"""Alternate high and low support deletion with a shared-node certificate gate."""
import argparse,time,shlex,sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import embedded_search as es
from rule_io import load_rule,write_rule
from verify_embedding import certify
from embedding import replace_embedding_certificate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--seconds',type=int,default=50)
    p.add_argument('--seed',type=int,default=752)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    src=load_rule(a.source)
    dom,q=src['domain'],src['degree']
    r=es.stored_start(dom,q,src,1)
    if r is None: raise ValueError('missing stored pair')
    v=es.atlas.VOL[dom]
    deadline=time.monotonic()+a.seconds
    rng=np.random.default_rng(a.seed)
    cmd='python code/embedded_cert_prune.py '+shlex.join(sys.argv[1:])
    while time.monotonic()<deadline:
        x,h,l,s=es.pair_parts(r)
        # Try high-only removal first, ranked by local mass-distance cost.
        ids=np.arange(s,len(h))
        ds=cdist(x[ids],x)
        ds[np.arange(len(ids)),ids]=np.inf
        rank=ids[np.argsort(h[ids]*ds.min(axis=1))]
        rank=np.r_[rank[:3],rng.permutation(rank[3:])]
        starts=[]
        for i in rank[:5]:
            xx=np.delete(x,i,axis=0)
            ww=np.delete(h,i)
            ww[np.argmin(np.linalg.norm(xx-x[i],axis=1))]+=h[i]
            if len(ww)>len(l):
                starts.append(es.pair_result(xx,ww,l.copy(),s))
        for st in es.elimination_starts(r):
            xx,hh,ll,ss=es.pair_parts(st)
            if len(hh)==len(h) and len(xx)==len(x) and len(ll)<len(l):
                starts.append(st)
                if len(starts)>10:
                    break
        accepted=False
        for st in starts:
            if time.monotonic()>=deadline:
                break
            xx,hh,ll,ss=es.pair_parts(st)
            fit=es.PairSystem(dom,q,len(hh),len(ll),min(deadline,time.monotonic()+3.8)).solve(es.chart(dom,xx),hh/v,ll/v,max_evaluations=450)
            if fit is None: continue
            rec=es.candidate_record(dom,q,fit,(a.source,src),cmd,a.seed)
            rec['reproduce']['script']='code/embedded_cert_prune.py'
            test=a.out/('trial-'+rec['id']+'.json')
            write_rule(test,rec)
            c=certify(test,joint=True)
            print('joint proof',es.pair_cost(fit),c.get('proved'),c.get('dist'),flush=True)
            if not c.get('proved'):
                test.unlink()
                continue
            dest=a.out/(rec['id']+'.json')
            dest.write_text(replace_embedding_certificate(test.read_text(),c))
            test.unlink()
            r=fit
            print('FOUND',dest,es.pair_cost(r),flush=True)
            accepted=True
            break
        if not accepted: break

if __name__=='__main__':main()
