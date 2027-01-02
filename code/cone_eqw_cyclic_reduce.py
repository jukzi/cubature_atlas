"""Warm cyclic cone equal-mass orbit continuation and deletion."""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from cone_equal_mixed import fit, expand
from cone_eqw_gap import evaluate, project, collapsed, physical, start
from round_volume_warm import modes, verify
from rule_io import load_rule, write_rule


def representatives(X, order):
    tree = cKDTree(X)
    angle = 2*np.pi/order
    c,s = np.cos(angle),np.sin(angle)
    Q = X.copy()
    Q[:,:2] = X[:,:2] @ np.array([[c,s],[-s,c]])
    d,idx = tree.query(Q)
    if d.max() > 1e-8:
        raise ValueError('not a cyclic rule')
    seen = set()
    regular = []
    axis = []
    for i in range(len(X)):
        if i in seen:
            continue
        j = i
        orb = []
        while j not in orb:
            orb.append(j)
            j = idx[j]
        seen.update(orb)
        if len(orb)==1:
            if np.linalg.norm(X[i,:2]) > 1e-10:
                raise ValueError('nonaxial singleton')
            axis.append(X[i])
        elif len(orb)==order:
            regular.append(X[i])
        else:
            raise ValueError('non-generic cyclic orbit')
    if not axis:
        raise ValueError('no axial singleton')
    return collapsed(np.vstack([regular,axis])),len(axis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--group',type=int,default=3)
    parser.add_argument('--source',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--seconds',type=int,default=120)
    parser.add_argument('--batch',type=int,default=10)
    parser.add_argument('--add-orbits',type=int,default=0)
    parser.add_argument('--out',type=Path,required=True)
    a = parser.parse_args()
    src = load_rule(a.source)
    k = a.group
    P,ax = representatives(np.asarray(src['nodes']),k)
    rng = np.random.default_rng(a.seed)
    if a.add_orbits:
        Q = start(2048,rng)
        for _ in range(a.add_orbits):
            X = expand(P,k,ax)
            d = cKDTree(X).query(physical(Q))[0]
            idx = np.argmax(d)
            P = np.vstack((P[:-ax],Q[idx],P[-ax:]))
    mode = modes(a.degree,'none')[1:]
    evaluate(start(2,rng),a.degree,mode[:2],True)
    stop = time.monotonic()+a.seconds
    a.out.mkdir(parents=True,exist_ok=True)

    def save(p,err):
        X = expand(p,k,ax)
        W = np.full(len(X),math.pi/3/len(X))
        ok,mono,margin = verify('cone',a.degree,X,W)
        sep = cKDTree(X).query(X,k=2)[0][:,1].min()
        if not (ok and mono<1e-13 and sep>1e-5 and margin>1e-7):
            print('stock reject',len(X),err,mono,margin,sep,flush=True)
            return False
        rid=f'CA-K3-{a.degree:02d}-{len(X)}-PI-EQW'
        old=src.get('reproduce',{})
        chain=old.get('command','')
        cmd='python code/cone_eqw_cyclic_reduce.py '+shlex.join(sys.argv[1:])
        rec=dict(id=rid,domain='cone',dimension=3,degree=a.degree,points=len(X),family='equal_weights',quality='PI',origin='found',status='proposed',author='ChatGPT (AI-assisted)',method='Warm cyclic cone equal-mass orbit continuation and nearest-neighbour orbit deletion, with axial singleton heights refitted. '+src.get('method',''),reproduce=dict(script='code/cone_eqw_cyclic_reduce.py',seed=old.get('seed') if old.get('seed') is not None else a.seed,command=chain+' && '+cmd if chain else cmd),nodes=X.tolist(),weights=W.tolist())
        write_rule(a.out/(rid+'.json'),rec)
        print('ACCEPT',rid,err,mono,margin,sep,flush=True)
        return True

    if a.degree>src['degree'] or a.add_orbits:
        q,err=fit(P,a.degree,k,min(stop-time.monotonic(),40),ax)
        print('lift',len(expand(q,k,ax)),err,flush=True)
        if err>1e-11 or not save(q,err):
            return
        P=q
    batch=a.batch
    while time.monotonic()<stop:
        X=expand(P,k,ax)
        m=len(P)-ax
        sep=cKDTree(X).query(X[:m],k=2)[0][:,1]
        good=False
        for order in (np.argsort(sep),rng.permutation(m),np.argsort(np.linalg.norm(P[:m,:2],axis=1))):
            if time.monotonic()>=stop:
                break
            q,err=fit(np.delete(P,order[:batch],axis=0),a.degree,k,min(stop-time.monotonic(),20),ax)
            print('attempt',len(expand(q,k,ax)),'batch',batch,'norm',err,flush=True)
            if err<1e-11 and save(q,err):
                P=q
                good=True
                break
        if not good:
            if batch==1:
                break
            batch=max(1,batch//2)


if __name__=='__main__':
    main()
