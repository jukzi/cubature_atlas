"""Remove small lower-rule weights while retaining the complete high support."""
import argparse
from pathlib import Path
import shlex
import sys
import time
import numpy as np
from scipy.spatial.distance import pdist
import embedded_search as es
from embedded_hyperball_rank_reduce import BallPair
from rule_io import load_rule,write_rule


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=5403)
    parser.add_argument('--seconds',type=int,default=120)
    args=parser.parse_args()
    source=load_rule(args.source)
    degree=source['degree']
    x,w,v,s=es.pair_parts(es.stored_start('hyperball',degree,source))
    if s!=len(v): parser.error('requires fully shared start')
    vol=es.atlas.VOL['hyperball']; rng=np.random.default_rng(args.seed);deadline=time.monotonic()+args.seconds
    n=len(w)
    args.out.mkdir(exist_ok=True,parents=True)
    while len(v)>1 and time.monotonic()<deadline:
        success=False
        for trial,i in enumerate(np.argsort(v)[:8]):
            if time.monotonic()>deadline: break
            order=[j for j in range(len(v)) if j!=i]+[int(i)]+list(range(len(v),n))
            xx=x[order].copy();ww=w[order].copy();vv=np.delete(v,i)
            xx+=rng.normal(0,.0001*(trial+1),xx.shape)
            pair=BallPair('hyperball',degree,n,len(vv),min(deadline,time.monotonic()+10))
            res=pair.solve(xx,ww/ww.sum(),vv/vv.sum(),max_evaluations=900)
            if res is None:continue
            xx,ww,vv,ss=es.pair_parts(res);pair.deadline=deadline+5
            sv=np.linalg.svd(pair.evaluate(pair.pack(xx,ww/vol,vv/vol),True),compute_uv=False)
            print('relative singular value',sv[-1]/sv[0], 'sep',pdist(xx).min(),flush=True)
            if sv[-1]/sv[0]<1e-8 or pdist(xx).min()<.001:continue
            x,w,v=xx,ww,vv
            rec=es.candidate_record('hyperball',degree,res,(args.source,source),'python code/embedded_hyperball_prune_low.py '+shlex.join(sys.argv[1:]),args.seed)
            rec['method']='Successive smallest lower-weight removal and joint Cartesian orthogonal fit. '+rec['method']
            rec['reproduce']['script']='code/embedded_hyperball_prune_low.py'
            dest=args.out/str(len(v))
            dest.mkdir(exist_ok=True)
            write_rule(dest/(rec['id']+'.json'),rec)
            success=True
            break
        if not success:break


if __name__=='__main__':main()
