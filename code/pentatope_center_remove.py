#!/usr/bin/env python3
"""Replay the S5 center-orbit deletion for the published degree-15 rule."""
import argparse
import json
from pathlib import Path
import numpy as np
from pentatope_orbit_search import (PARTITIONS, SIZES, Problem, Pentatope,
    _invariant, _invariant_fast, least_squares, margin, moment_residual,
    cKDTree, dumps_rule)

def source_orbits(path):
    groups = {}
    for row in json.loads(path.read_text())['nodes']:
        x = np.sort(np.r_[row[:4], 1-sum(row[:4])])
        k = tuple(np.round(x, 10))
        if k not in groups:
            groups[k] = [x, 0., 0]
        groups[k][1] += row[4]*24
        groups[k][2] += 1
    result = []
    for x, w, n in groups.values():
        spl = np.split(x, np.where(np.diff(x)>1e-8)[0]+1)
        mult = np.array([len(g) for g in spl])
        o = np.argsort(-mult, kind='stable')
        mult = mult[o]
        means = np.array([g.mean() for g in spl])[o]
        i = PARTITIONS.index(tuple(mult))
        if n != SIZES[i]:
            raise ValueError("incomplete orbit")
        q = means*mult
        result.append((i, np.r_[w, np.log(q[:-1]/q[-1])]))
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-rule', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--family', choices=('minimal_fully_symmetric','minimal_pointcount_for_degree_n_PI'), default='minimal_fully_symmetric')
    args = p.parse_args()
    source = json.loads(args.from_rule.read_text())
    d = source['degree']
    if (d != 15 or source['domain'] != 'pentatope' or source['points'] != 781
            or source['id'] != 'CA-T4-15-781-PI-CH'):
        p.error('requires the published 781-point Chuluunbaatar degree-15 pentatope rule')
    orbits = source_orbits(args.from_rule)
    if sum(i==0 for i,x in orbits) != 1:
        p.error('requires one centroid orbit')
    orbits = [(i,x) for i,x in orbits if i!=0]
    basis = Pentatope(d)
    problem = Problem(d, [i for i,x in orbits], basis)
    target = np.array([float(i)*24 for i in basis.integrals])
    E = np.array(basis.exps,dtype=np.int64)
    rng = np.random.default_rng(413)
    # Reproduce the whitening sample in the seventh-stage batch.
    for _ in range(6):
        rng.dirichlet(np.ones(5)*.8,4000)
    kernel = _invariant_fast or _invariant
    V = np.array([kernel(lam,E)[0]/target for lam in rng.dirichlet(np.ones(5)*.8,4000)])
    _,s,vt = np.linalg.svd(V,full_matrices=False)
    A = (vt/s[:,None])*np.sqrt(len(V))
    def fun(x):
        return A@problem.evaluate(x)[0]
    def jac(x):
        return A@problem.evaluate(x)[1]
    fit = least_squares(fun,np.concatenate([x for i,x in orbits]),jac=jac,
        bounds=problem.bounds(),x_scale='jac',max_nfev=220,ftol=1e-12,gtol=1e-12,xtol=1e-12)
    X,W = problem.expand(fit.x)
    n = len(W)
    if (n != source['points']-1 or W.min()<=0 or margin('pentatope',X)<=1e-10
        or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-7 or moment_residual('pentatope',d,X,W)>1e-11):
        raise RuntimeError('invalid reduced candidate')
    tag = 'MSYM' if args.family=='minimal_fully_symmetric' else 'MPC'
    rid = f'CA-T4-{d:02d}-{n}-PI-{tag}'
    source_path = 'rules/literature/4d/chuluunbaatar_2022/pentatope/CA-T4-15-781-PI-CH.json'
    rule = dict(id=rid,family=args.family,domain='pentatope',dimension=4,
        degree=d,points=n,quality='PI',symmetry='full',origin='found',
        status='proposed',author='OpenAI (AI-assisted)',
        method='Full S5 orbit elimination and nonlinear refit, initialized from '+source_path+'; whitened invariant moment system and analytic Jacobian.',
        reproduce=dict(script='code/pentatope_center_remove.py',seed=413,command='python code/pentatope_center_remove.py --from-rule '+source_path+' --family '+args.family+' --out results'),
        nodes=X.tolist(),weights=W.tolist())
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/(rid+'.json')).write_text(dumps_rule(rule))
    print(rid, 'whitened residual', np.linalg.norm(fit.fun,np.inf))
if __name__=='__main__':
    main()
