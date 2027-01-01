"""Warm degree continuation for regular, mirrored equal-weight cylinder rings."""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from cylinder_theoretical_warm import unpack
from cylinder_equal_rings import expand, fit
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule, rule_symmetry_key
from rule_io import load_rule, write_rule

def replicate_layout(initial, low, high, best_N, tries, rng):
    """Replicate stratified ring sites; avoid coincident copies in z=0."""
    X,O,H,A = (v.copy() for v in initial)
    phase = np.rint(A*O/np.pi).astype(int)%2
    # Preserve the high-order source polygons at every degree lift.
    if tries%7 != 0:
        O = np.where(O == 1, 1, np.where(O > low, high, low))
    A = phase*np.pi/O
    # Stratified ring replication retains the existing moment distribution.
    N = int(np.sum(O*np.where(H,1,2)))
    range_low = min(best_N-1, math.ceil(N*1.35))
    range_high = min(best_N-1, math.ceil(N*1.95))
    target = rng.integers(range_low, max(range_low+1,range_high+1))
    pools = rng.permutation(len(O))
    cursor = 0
    while N < target and cursor < 3*len(O):
        i = pools[cursor%len(pools)]
        cursor += 1
        m, plane = O[i], H[i]
        if m == 1:
            continue
        source_plane = plane
        if plane:
            plane = False
        add = int(m)*(1 if plane else 2)
        if N+add >= best_N:
            continue
        point = X[i].copy()
        point += rng.normal(0,.065,2)
        if source_plane:
            point[1] = rng.uniform(.04,.18)
        if plane:
            point[1] = 0
        if m == 1:
            point[0] = 0
        X = np.vstack([X,point])
        O = np.r_[O,m]
        H = np.r_[H,plane]
        A = np.r_[A,((1-int(round(A[i]*m/np.pi))%2)*np.pi/m if m>1 else 0)]
        N += add
    X[:,0] = np.where(O>1, np.clip(X[:,0],.001,.999),0)
    X[:,1] = np.where(~H, np.clip(X[:,1],.001,.999),0)
    return X,O,H,A


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--degree', required=True, type=int)
    parser.add_argument('--max-points', required=True, type=int)
    parser.add_argument('--seconds', default=120, type=int)
    parser.add_argument('--seed', default=50013, type=int)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    src = load_rule(args.source)
    initial = unpack(args.source)
    rng = np.random.default_rng(args.seed)
    p = args.degree
    end = time.monotonic() + args.seconds
    best_N = args.max_points + 1
    best = None
    least = np.inf
    tries = 0
    low = 2*(p//4+1)
    high = 2*(p//2+1)
    while time.monotonic() < end:
        tries += 1
        if best is not None and tries%5:
            X,O,H,A = (v.copy() for v in best)
            i = rng.integers(len(O))
            if O[i] > low and rng.random() < .4:
                O[i] = low
                A[i] = rng.integers(2)*np.pi/low
            elif not H[i] and rng.random() < .3:
                H[i] = True
                X[i,1] = 0
            else:
                X,O,H,A = (np.delete(v,i,axis=0) for v in (X,O,H,A))
        else:
            X,O,H,A = replicate_layout(initial, low, high, best_N, tries, rng)
        N = int(np.sum(O*np.where(H,1,2)))
        if N >= best_N or len(O)<2 or np.sum((O==1)&H)>1:
            continue
        if best is None and (tries%3 == 1):
            # Lower-degree retargeting smooths the changed ring multiplicities.
            Y,e = fit(p-2,O,H,A,rng,min(end,time.monotonic()+3),X)
            if Y is not None:
                X = Y
        X,e = fit(p,O,H,A,rng,min(end,time.monotonic()+8),X)
        if e < least:
            least=e
            print('best residual',p,N,e,tries,flush=True)
        if X is None or e>2e-11:
            continue
        pts=expand(X,O,H,A)
        W=np.full(N,2*np.pi/N)
        ok,mono,margin=verify('cylinder',p,pts,W)
        sep=cKDTree(pts).query(pts,k=2)[0][:,1].min()
        rid=f'CA-Y3-{p:02d}-{N}-PI-SEQW'
        r=dict(id=rid,domain='cylinder',family='symmetric_equal_weights',dimension=3,degree=p,points=N,quality='PI',origin='found',status='proposed',author='ChatGPT (AI-assisted)',method=f'Warm stratified replication and degree lift of mirrored equal-weight polygon rings from {args.source.name}; orbit deletion, exact angular cancellation, orders {O.tolist()}, midplane {H.tolist()}; '+src['method'],reproduce=dict(script='code/cylinder_equal_warm.py',seed=src.get('reproduce',{}).get('seed') if src.get('reproduce',{}).get('seed') is not None else args.seed,command=src.get('reproduce',{}).get('command','')+' && python code/cylinder_equal_warm.py '+shlex.join(sys.argv[1:])),nodes=pts.tolist(),weights=W.tolist())
        if not(ok and mono<1e-13 and sep>0.003 and margin>1e-7 and best_symmetric_rule(r)):
            continue
        best=(X,O,H,A)
        best_N=N
        r.pop('_symkey', None)
        write_rule(args.out/(rid+'.json'),r)
        print('ACCEPT',rid,e,mono,margin,sep,rule_symmetry_key(r),flush=True)
    print('done',p,'tries',tries,'best',best_N,'residual',least,flush=True)

if __name__=='__main__':
    main()
