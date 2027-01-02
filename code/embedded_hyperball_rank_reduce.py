"""Activate additional shared low-rule support and reduce a joint hyperball pair."""
import argparse
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.spatial.distance import pdist

import embedded_search as es
from embedded_partial_merge import CartesianPair
from hyperball_equal_orthogonal import System
from rule_io import load_rule, write_rule


class BallPair(CartesianPair):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.high = System(self.degree, False)
        self.low = System(self.degree-2, False)

    def evaluate(self, z, jac=False):
        if time.monotonic() > self.deadline:
            raise es.Deadline
        x, w, v = self.unpack(z)
        ah, dh = self.high.values_grad(x[:self.n])
        al, dl = self.low.values_grad(x[self.low_nodes])
        ah = np.r_[np.ones((1,self.n)),ah]
        al = np.r_[np.ones((1,self.k)),al]
        if not jac:
            out = np.r_[ah@w,al@v]
            out[0] -= 1
            out[self.high_dim] -= 1
            return out
        out = np.zeros((self.equations,self.unknowns))
        m = self.high_dim
        out[:m,self.offset:self.offset+self.n] = ah/self.n
        out[m:,-self.k:] = al/self.k
        for axis in range(self.d):
            out[1:m,axis:self.n*self.d:self.d] = dh[:,:,axis]*w
            out[m+1:,self.low_nodes*self.d+axis] = dl[:,:,axis]*v
        return out

    def project(self,z,lo,hi):
        z = np.clip(z,lo,hi)
        x = z[:self.offset].reshape(self.total,self.d)
        r = np.linalg.norm(x,axis=1)
        x *= np.minimum(1.,.9995/np.maximum(r,1e-20))[:,None]
        return z

    def constraints(self):
        lo,hi = super().constraints()
        lo[self.offset:] = .0002
        return lo,hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--target',type=int,required=True)
    parser.add_argument('--seed',type=int,default=5401)
    parser.add_argument('--seconds',type=int,default=240)
    parser.add_argument('--add',type=int,nargs='+',default=[16,18,14,20,10,24])
    args = parser.parse_args()
    source = load_rule(args.source)
    degree = source['degree']
    start = es.stored_start('hyperball',degree,source)
    if start is None:
        parser.error('source must contain a valid positive hyperball embedding')
    x,w,v,s = es.pair_parts(start)
    vol = es.atlas.VOL['hyperball']
    rng = np.random.default_rng(args.seed)
    deadline = time.monotonic()+args.seconds
    # Compile before starting time-limited fits.
    System(degree,False).values_grad(x[:1])
    System(degree-2,False).values_grad(x[:1])
    for trial in range(1000):
        if time.monotonic()>deadline:
            break
        remaining = list(range(len(w)))
        abandon = len(w)-args.target
        if abandon<0 or abandon>=len(remaining):
            parser.error('target must leave some high-only nodes')
        # Weight-ordered deletions exploit the smallest high moment contributions.
        options = sorted(remaining,key=lambda j:w[j])
        if trial<10:
            deleted = [options[trial%len(options)]] if abandon==1 else options[:abandon]
        else:
            deleted = rng.choice(remaining,abandon,replace=False)
        remaining = [j for j in remaining if j not in deleted]
        oldshared = [j for j in range(s) if j not in deleted]
        available = [j for j in remaining if j not in oldshared]
        add = args.add[trial%len(args.add)]
        cap = min(add,len(available)-1,args.target-1-len(oldshared)-(len(v)-s))
        if cap<0:
            continue
        chosen = list(rng.choice(available,size=cap,replace=False))
        order = oldshared+chosen+[j for j in available if j not in chosen]
        xx = np.r_[x[order],x[len(w):]]
        ww = w[order].copy()
        vv = np.r_[v[oldshared],np.full(len(chosen),.002*vol),v[s:]]
        vv /= vv.sum()
        xx += rng.normal(0,(.0005,.002,.006,.02)[trial%4],xx.shape)
        extra = len(v)-s
        pair = BallPair('hyperball',degree,len(ww),len(vv),
                        min(deadline,time.monotonic()+25),extra=extra)
        result = pair.solve(xx,ww/ww.sum(),vv,max_evaluations=900)
        if result is None:
            continue
        xx,ww,vv,ss = es.pair_parts(result)
        pair.deadline=deadline+5
        sv=np.linalg.svd(pair.evaluate(pair.pack(xx,ww/vol,vv/vol),True),compute_uv=False)
        print('relative singular value',sv[-1]/sv[0],'union separation',pdist(xx).min(),flush=True)
        if sv[-1]/sv[0]<1e-8 or pdist(xx).min()<.001:
            continue
        command='python code/embedded_hyperball_rank_reduce.py '+shlex.join(sys.argv[1:])
        rec=es.candidate_record('hyperball',degree,result,(args.source,source),command,args.seed)
        rec['method']='Joint Cartesian Gegenbauer moment refit with added shared lower support and node deletion. '+rec['method']
        rec['reproduce']['script']='code/embedded_hyperball_rank_reduce.py'
        args.out.mkdir(exist_ok=True,parents=True)
        write_rule(args.out/(rec['id']+'.json'),rec)
        return


if __name__=='__main__':
    main()
