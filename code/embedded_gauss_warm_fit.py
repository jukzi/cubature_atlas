#!/usr/bin/env python3
"""Target a specific Gaussian embedded pair count with reproducible warm starts."""
import argparse
from pathlib import Path
import shlex
import time
import numpy as np
import embedded_search as es


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain', choices=sorted(es.GAUSSIAN), required=True)
    p.add_argument('--degree', type=int, required=True)
    p.add_argument('--high', type=int, required=True)
    p.add_argument('--low', type=int, required=True)
    p.add_argument('--seed', type=int, default=327)
    p.add_argument('--seconds', type=float, default=8)
    p.add_argument('--tries', type=int, default=10)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    higher = list(es.candidate_sources(args.domain,args.degree,es.ROOT/'rules'))
    lower = list(es.candidate_sources(args.domain,args.degree-2,es.ROOT/'rules'))
    args.out.mkdir(parents=True,exist_ok=True)
    cmd = shlex.join(['python','code/embedded_gauss_warm_fit.py','--domain',args.domain,'--degree',str(args.degree),'--high',str(args.high),'--low',str(args.low),'--seed',str(args.seed),'--seconds',str(args.seconds),'--tries',str(args.tries),'--out','results'])
    for t in range(args.tries):
        up = higher[t%len(higher)] if higher else None
        dn = lower[(t//max(1,len(higher)))%len(lower)] if lower else None
        x,wh,wl = es.warm_pair(args.domain,args.high,args.low,args.low,rng,up,dn)
        x += rng.normal(0,.1+0.03*t,x.shape)
        system = es.PairSystem(args.domain,args.degree,args.high,args.low,time.monotonic()+args.seconds)
        result = system.solve(x,wh,wl,max_evaluations=900)
        if result is None:
            continue
        record = es.candidate_record(args.domain,args.degree,result,up[:2] if up else None,cmd,args.seed)
        record['reproduce']['script'] = 'code/embedded_gauss_warm_fit.py'
        destination = args.out / f'trial-{t}'
        destination.mkdir(exist_ok=True)
        es.write_rule(destination/(record['id']+'.json'),record)


if __name__ == '__main__':
    main()
