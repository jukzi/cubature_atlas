"""D2-symmetric positive unisolvent complete-polynomial rules on the cone."""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / 'tools').exists():
    ROOT = ROOT / 'r34-base'
sys.path.insert(0, str(ROOT / 'tools'))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import write_rule


def layout(q):
    """Match the four exact parity-character ranks of polynomials.

    D2 consists of independent signs in x and y. A generic orbit carries
    each of the four parity characters once. An x-axis/y-axis plane orbit
    carries the even-even and x-odd/y-odd characters respectively. A
    z-axis singleton only carries even-even. For equivariant invertible
    interpolation the point evaluation representation must have the same
    multiplicity of each character as P_q.
    """
    ee, oe, eo, oo = [
        sum(1 for i, j, _ in interp.indices(q, 3) if i % 2 == a and j % 2 == b)
        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))
    ]
    return ee - oe - eo + oo, oe - oo, eo - oo, oo


class OrbitLayout:
    def __init__(self, q):
        self.counts = layout(q)
        self.types = np.repeat(np.arange(4), self.counts)
        self.sizes = np.array([1, 2, 2, 4])[self.types]
        self.offsets = np.r_[0, np.cumsum(self.sizes)]
        self.parameters = np.r_[0, np.cumsum(np.array([1, 2, 2, 3])[self.types])]
        self.n = int(sum(self.sizes))
        self.volume = atlas.VOL['cone']
        self.q = q
        self.target = np.zeros(self.n)
        self.target[0] = 1 / math.sqrt(self.volume)
        assert self.n == interp.space_dimension('cone', q)

    def nodes(self, v):
        points = np.empty((self.n, 3))
        for t, i, j, a, b in zip(self.types, self.offsets[:-1], self.offsets[1:],
                                 self.parameters[:-1], self.parameters[1:]):
            p = expit(v[a:b])
            z = .001 + .998*p[0]
            r = z*(.001 + .998*p[1]) if t else 0
            if t == 0:
                points[i:j] = [[0, 0, z]]
            elif t == 1:
                points[i:j] = [[r, 0, z], [-r, 0, z]]
            elif t == 2:
                points[i:j] = [[0, r, z], [0, -r, z]]
            else:
                theta = math.pi/2*(.001 + .998*p[2])
                x, y = r*math.cos(theta), r*math.sin(theta)
                points[i:j] = [[x, y, z], [x, -y, z], [-x, y, z], [-x, -y, z]]
        return points

    def residual(self, v):
        k = self.parameters[-1]
        A = interp.evaluation_matrix('cone', self.q, self.nodes(v[:k]))
        mean = np.add.reduceat(A, self.offsets[:-1], axis=0)/self.sizes[:,None]
        return (np.exp(v[k:]) @ mean-self.target)*math.sqrt(self.volume)

    def unpack(self, v):
        k = self.parameters[-1]
        x = self.nodes(v[:k])
        w = np.repeat(np.exp(v[k:])*self.volume/self.sizes, self.sizes)
        return x, w

    def polish_weights(self, x, fallback):
        # The invariant basis dimension equals the orbit count. At a
        # complete-rank point set, the orbit-mass equations are full rank.
        A = interp.evaluation_matrix('cone', self.q, x)
        mean = np.add.reduceat(A, self.offsets[:-1], axis=0)/self.sizes[:,None]
        mass, _, rank, _ = np.linalg.lstsq(mean.T, self.target, rcond=None)
        if rank != len(self.sizes) or min(mass) <= 0:
            return fallback
        return np.repeat(mass*self.volume/self.sizes, self.sizes)


def search(q, seed, seconds, out):
    rng = np.random.default_rng(seed)
    end = time.monotonic()+seconds
    model = OrbitLayout(q)
    print('degree', q, 'count', model.n, 'layout', model.counts, flush=True)
    best = math.inf
    best_res = math.inf
    def fun(v):
        if time.monotonic() >= end:
            raise TimeoutError
        return model.residual(v)
    while time.monotonic() < end:
        v = np.r_[rng.uniform(-1.6, 1.6, model.parameters[-1]), np.log(model.sizes/model.n)]
        try:
            fit = least_squares(fun, v, bounds=(-12, 12), max_nfev=250,
                                ftol=3e-13, gtol=3e-13, xtol=3e-13)
        except TimeoutError:
            break
        except (ValueError, np.linalg.LinAlgError):
            continue
        error = float(np.max(np.abs(fit.fun)))
        best_res = min(best_res, error)
        if error > 1e-11:
            continue
        x,w = model.unpack(fit.x)
        w = model.polish_weights(x, w)
        if atlas.margin('cone', x) < 1e-6 or w.min() <= 1e-10 or cKDTree(x).query(x,k=2)[0][:,1].min() < 1e-5:
            continue
        if not atlas.best_symmetric_rule(dict(domain='cone',nodes=x,weights=w)):
            continue
        if atlas.moment_residual('cone',q,x,w) > atlas.RES_TOL:
            continue
        metric = interp.interpolation_metrics('cone',x,interp.memory_budget())
        if metric['degree'] != q or metric['condition'] >= best:
            continue
        best = metric['condition']
        path = 'code/cone_symmetric_interpolation.py'
        command = f'python {path} --degree {q} --seed {seed} --seconds {seconds} --out results'
        rule = dict(id=f'CA-K3-{q:02d}-{model.n}-PI-SINTP', family='symmetric_interpolation',
                    domain='cone', dimension=3, degree=q, points=model.n, quality='PI',
                    symmetry=atlas.rule_symmetry_key(dict(domain='cone',nodes=x,weights=w)),
                    status='proposed', origin='found', author='Cubature Atlas numerical search',
                    method='D2 parity-character orbit counts; positive normalized cone orthogonal moment fit and invariant linear mass re-solve; independent complete rank measurement.',
                    reproduce=dict(script=path, seed=seed, command=command),
                    interpolation=metric,nodes=x.tolist(),weights=w.tolist())
        write_rule(out/(rule['id']+'.json'),rule)
        print('FOUND',rule['id'],'condition',best,'res',error,'minw',w.min(),'margin',atlas.margin('cone',x),flush=True)
        if best < 100:
            break
    print('best_res',best_res,'best_condition',best,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--seed',type=int,default=3402)
    parser.add_argument('--seconds',type=int,default=60)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    search(args.degree,args.seed,args.seconds,args.out)


if __name__ == '__main__':
    main()
