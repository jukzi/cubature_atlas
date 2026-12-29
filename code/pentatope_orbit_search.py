#!/usr/bin/env python3
"""Positive interior S5 cubature search for the unit pentatope.

Each orbit is defined by a partition of five barycentric slots. Softmax
coordinates preserve the simplex and multiplicities exactly; a free positive
orbit mass is fitted along with the coordinates. The full moment system
reduces to products of elementary symmetric polynomials e2..e5. Exact targets
are computed once by verify_4d.Pentatope, and analytical derivatives are
compiled with Numba using atlas_kernels.compiled. The independent stock proof
is intentionally unchanged.
"""
import argparse
import itertools
import math
import shlex
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from atlas_kernels import compiled
from verify_4d import Pentatope
from build_atlas import moment_residual, margin
from rule_io import dumps_rule

PARTITIONS = ((5,), (4,1), (3,2), (3,1,1), (2,2,1), (2,1,1,1), (1,1,1,1,1))
SIZES = tuple(math.factorial(5)//math.prod(math.factorial(x) for x in p) for p in PARTITIONS)


def structures(points, equations, max_layouts=5000):
    found = []
    visited = 0
    def walk(k, remaining, types):
        nonlocal visited
        visited += 1
        if visited > 200000 or len(found) >= max_layouts:
            return
        if k == len(SIZES):
            if remaining == 0 and sum(len(PARTITIONS[i]) for i in types) >= equations:
                found.append(tuple(types))
            return
        cap = min(remaining//SIZES[k], 1) if k == 0 else remaining//SIZES[k]
        for count in range(cap+1):
            if visited > 200000 or len(found) >= max_layouts:
                break
            walk(k+1, remaining-count*SIZES[k], types+[k]*count)
    walk(0, points, [])
    return sorted(found, key=lambda ids: (sum(len(PARTITIONS[i]) for i in ids)-equations, -sum(PARTITIONS[i][0]==1 for i in ids), len(ids), ids))


def _invariant(lam, exps):
    # Elementary symmetric polynomials e_k and their gradients.
    e = np.zeros(6)
    e[0] = 1.
    for x in lam:
        for k in range(5, 0, -1):
            e[k] += e[k-1]*x
    de = np.zeros((5, 6))
    for c in range(5):
        de[c,1] = 1.
        for k in range(2, 6):
            de[c,k] = e[k-1]-lam[c]*de[c,k-1]
    values = np.ones(len(exps))
    grad = np.zeros((len(exps), 5))
    for j in range(len(exps)):
        for k in range(4):
            values[j] *= e[k+2]**exps[j,k]
        for k in range(4):
            a = exps[j,k]
            if a:
                f = a*e[k+2]**(a-1)
                for h in range(4):
                    if h != k:
                        f *= e[h+2]**exps[j,h]
                for c in range(5):
                    grad[j,c] += f*de[c,k+2]
    return values, grad


_invariant_fast = compiled(_invariant)


def decode(logits, mult):
    y = np.r_[logits, 0.]
    y -= y.max()
    mass = np.exp(y)
    mass /= mass.sum()
    lam = np.repeat(mass / mult, mult)
    # chain rule d(lambda_i)/d(log mass_j/mass_last)
    j = np.eye(len(mult))[:,:-1] - mass[:-1]
    dl = np.repeat((mass/mult)[:,None]*j, mult, axis=0)
    return lam, dl


class Problem:
    def __init__(self, degree, ids, basis):
        self.degree = degree
        self.ids = ids
        self.mult = [np.array(PARTITIONS[i]) for i in ids]
        self.offset = np.r_[0,np.cumsum([len(x) for x in self.mult])]
        self.target = np.array([float(i)*24 for i in basis.integrals])
        self.exps = np.asarray(basis.exps,dtype=np.int64)
        self.last = None

    def evaluate(self, x):
        if self.last is not None and np.array_equal(self.last,x):
            return self.res, self.jac
        self.last = x.copy()
        total = np.zeros_like(self.target)
        jac = np.zeros((len(total),len(x)))
        kernel = _invariant_fast or _invariant
        for i, mult in enumerate(self.mult):
            a,b = self.offset[i:i+2]
            lam, dl = decode(x[a+1:b],mult)
            v,g = kernel(lam,self.exps)
            total += x[a]*v
            jac[:,a] = v
            jac[:,a+1:b] = (x[a]*g)@dl
        self.res = (total-self.target)/self.target
        self.jac = jac/self.target[:,None]
        return self.res,self.jac

    def initial(self, rng):
        vals = []
        mass = rng.dirichlet(np.full(len(self.ids),2.))
        for m,w in zip(self.mult,mass):
            q = rng.dirichlet(m.astype(float)*rng.uniform(.4,2.0))
            vals += [w,*np.log(q[:-1]/q[-1])]
        return np.array(vals)

    def bounds(self):
        lo = np.full(self.offset[-1], -22.)
        hi = np.full(self.offset[-1], 22.)
        lo[self.offset[:-1]] = 1e-12
        hi[self.offset[:-1]] = 2.
        return lo,hi

    def expand(self,x):
        pts, weights = [],[]
        for i,mult in enumerate(self.mult):
            a,b = self.offset[i:i+2]
            lam,_ = decode(x[a+1:b],mult)
            for p in sorted(set(itertools.permutations(lam))):
                pts.append(p[:4])
                weights.append(x[a]/(24*SIZES[self.ids[i]]))
        return np.array(pts),np.array(weights)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degree', type=int, required=True)
    p.add_argument('--points', type=int, required=True)
    p.add_argument('--family', choices=('minimal_fully_symmetric','minimal_pointcount_for_degree_n_PI'),default='minimal_fully_symmetric')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--starts', type=int, default=12)
    p.add_argument('--max-nfev', type=int, default=800)
    p.add_argument('--max-structures', type=int, default=60)
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args(argv)
    if a.degree < 1 or a.points < 1:
        p.error("degree and points must be positive")
    if a.degree > 16:
        p.error("Use four_d_warm_search.py with a proved source for higher degrees; this is the small cold-enumeration route.")
    basis=Pentatope(a.degree)
    rng=np.random.default_rng(a.seed)
    best=float('inf')
    layouts=structures(a.points,len(basis.exps))[:a.max_structures]
    print(f'{len(layouts)} orbit structures, {len(basis.exps)} invariant equations', flush=True)
    for k,ids in enumerate(layouts):
        problem=Problem(a.degree,ids,basis)
        for j in range(a.starts):
            x0=problem.initial(rng)
            r=least_squares(lambda x:problem.evaluate(x)[0],x0,jac=lambda x:problem.evaluate(x)[1],bounds=problem.bounds(),x_scale='jac',max_nfev=a.max_nfev,ftol=1e-13,gtol=1e-13,xtol=1e-13)
            err=np.linalg.norm(r.fun,np.inf)
            if err < best:
                best=err
                print(f'layout={k} start={j} residual={best:.4e}',flush=True)
            if err>1e-10:
                continue
            X,W=problem.expand(r.x)
            if len(W)!=a.points or W.min()<=0 or margin('pentatope',X)<=1e-10:
                continue
            if len(W)>1 and cKDTree(X).query(X,k=2)[0][:,1].min()<1e-7:
                continue
            if moment_residual('pentatope',a.degree,X,W)>1e-11:
                continue
            tag='MSYM' if a.family=='minimal_fully_symmetric' else 'MPC'
            rid=f'CA-T4-{a.degree:02d}-{a.points}-PI-{tag}'
            rule=dict(id=rid,family=a.family,domain='pentatope',dimension=4,degree=a.degree,points=a.points,quality='PI',symmetry='full',origin='found',status='proposed',author='OpenAI (AI-assisted)',method='Full S5 orbit variable-mass nonlinear least squares; exact elementary symmetric moment targets, analytic Jacobian.',reproduce=dict(script='code/pentatope_orbit_search.py',seed=a.seed,command=shlex.join(['python','code/pentatope_orbit_search.py','--degree',str(a.degree),'--points',str(a.points),'--family',a.family,'--seed',str(a.seed),'--starts',str(a.starts),'--max-nfev',str(a.max_nfev),'--max-structures',str(a.max_structures),'--out','results'])),nodes=X.tolist(),weights=W.tolist())
            a.out.mkdir(parents=True,exist_ok=True)
            (a.out/(rid+'.json')).write_text(dumps_rule(rule))
            print('FOUND',rid,flush=True)
            return 0
    return 1

if __name__=='__main__':
    sys.exit(main())
