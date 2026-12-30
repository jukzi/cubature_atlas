"""Demote an axial pair of a D2h cylinder rule to its centre point."""
import argparse
import math
import shlex
import sys
from pathlib import Path
import numpy as np
import rotsolve as r
from round_volume_warm import verify
from rule_io import load_rule, dumps_rule


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    prior = load_rule(a.source)
    X = np.asarray(prior['nodes'])
    W = np.asarray(prior['weights'])
    counts = [('gen',5),('ringA',2),('ringB',2),('axis',2),('origin',0)]
    old = r.Structure('cylinder',2,True,True,counts)
    basis = r.Basis('cylinder',prior['degree'],2,True,True)
    offsets = np.r_[0,np.cumsum(old.size.astype(int))[:-1]]
    U = np.zeros((len(offsets),4))
    for i, j in enumerate(offsets):
        x,y,z = X[j]
        U[i] = [math.asin(np.hypot(x,y)),math.asin(abs(z)),math.atan2(y,x),math.sqrt(W[j]/(2*math.pi))]
    axis = [i for i,t in enumerate(old.orbits) if t=='axis']
    i = min(axis,key=lambda k:abs(U[k,1]))
    # The pair weight is preserved at the single origin node.
    newcounts = [(t,n-(1 if t=='axis' else 0)+(1 if t=='origin' else 0)) for t,n in counts]
    s = r.Structure('cylinder',2,True,True,newcounts)
    Q = np.vstack([np.delete(U,i,axis=0),[0,0,0,math.sqrt(2)*U[i,3]]])
    x0 = np.concatenate([Q[s.ir,0],Q[s.iz,1],Q[s.it,2],Q[:,3]])
    sol = r.solve(s,basis,False,15.,x0)
    if sol is None:
        print('demotion unsuccessful')
        return
    u,w,res = sol
    nodes,idx = s.nodes(u)
    weights = np.asarray([w[k]*r.VOL['cylinder'] for k in idx])
    ok,mono,margin = verify('cylinder',prior['degree'],np.asarray(nodes),weights)
    if not ok:
        print('rejected',mono,margin)
        return
    rid = f'CA-Y3-{prior["degree"]:02d}-{s.N}-PI-MSYM'
    rec = dict(prior)
    prev = prior['reproduce']
    rec.update(id=rid,points=s.N,status='proposed',method=f'Demotion of the nearly coincident axial pair to the center followed by invariant moment refit; final orbit structure {newcounts}. '+prior['method'],reproduce=dict(script='code/cylinder_d2h_demote.py',seed=prev.get('seed'),command=prev['command']+' && python code/cylinder_d2h_demote.py '+shlex.join(sys.argv[1:])),nodes=nodes,weights=weights.tolist(),residual_reported=mono)
    out=Path(a.out)
    out.mkdir(exist_ok=True,parents=True)
    (out/(rid+'.json')).write_text(dumps_rule(rec))
    print('accepted',rid,'res',res,'mono',mono,'margin',margin,'minw',weights.min(),flush=True)


if __name__=='__main__':
    main()
