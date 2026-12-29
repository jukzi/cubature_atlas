"""Warm, full-symmetry degree elevation and orbit reduction in four dimensions.

The small legacy enumeration solvers remain useful at low degrees. Above
their old degree limits, reconstruct a proven S5/B4 rule, add or delete whole
orbits under the requested node cap, and fit the invariant moment system.
A candidate is emitted only after the usual full monomial and quality checks.
"""
import argparse
from collections import Counter
from fractions import Fraction
import itertools
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_kernels import compiled
from build_atlas import margin, moment_residual
from rule_io import load_rule, write_rule
from atlas_symmetry import rule_symmetry_key
from verify_4d import detect_orbits
from search_memory import dense_element_budget
from pentatope_orbit_search import PARTITIONS, SIZES, decode
from tesseract_search import templates, expansion


def equation_count(domain, degree):
    # Both invariant rings have freely generated degrees (B4: 2,4,6,8;
    # S5 barycentrics after fixing their sum: 2,3,4,5). Count without
    # constructing the basis, even for grades too large for available RAM.
    counts = [1]+[0]*degree
    for k in ((2,4,6,8) if domain=="tesseract" else (2,3,4,5)):
        for n in range(k,degree+1):
            counts[n] += counts[n-k]
    return sum(counts)


def invariant_exponents(domain, degree):
    if domain == "tesseract":
        return [tuple(reversed(a)) for a in itertools.combinations_with_replacement(range(0, degree+1, 2), 4)
                if sum(a) <= degree]
    # Homogeneous barycentric monomials through exactly the target degree
    # span all lower degrees since the barycentrics sum to one. One
    # representative per permutation orbit is sufficient for full S5.
    return [(a,b,c,d,degree-a-b-c-d)
            for a in range(degree,-1,-1)
            for b in range(min(a,degree-a),-1,-1)
            for c in range(min(b,degree-a-b),-1,-1)
            for d in range(min(c,degree-a-b-c),-1,-1)
            if 0<=degree-a-b-c-d<=d]


def simplex_moments(E, scale, rows, offsets, sizes, multiplicities, x, degree):
    """Normalized homogeneous Bernstein moments and analytic log-mass Jacobian."""
    res = -np.ones(len(E))
    J = np.zeros((len(E), len(x)))
    for i in range(len(sizes)):
        start, stop = offsets[i], offsets[i+1]
        k = stop-start
        logits = np.zeros(k)
        logits[:k-1] = x[start+1:stop]
        logits -= np.max(logits)
        mass = np.exp(logits)
        mass /= mass.sum()
        pw = np.ones((k,degree+1))
        for c in range(k):
            lam = mass[c]/multiplicities[i,c]
            for j in range(1,degree+1):
                pw[c,j] = pw[c,j-1]*lam
        for t in range(sizes[i]):
            p = rows[i,t]
            for j in range(len(E)):
                value = scale[j]
                for c in range(5):
                    value *= pw[p[c],E[j,c]]
                value /= sizes[i]
                res[j] += x[start]*value
                J[j,start] += value
                # d log(lambda_c)/d logit_l = delta_cl - mass_l.
                # This evaluates derivatives without division by small
                # barycentric coordinates or subtraction of huge powers.
                for l in range(k-1):
                    power = 0
                    for c in range(5):
                        if p[c]==l:
                            power += E[j,c]
                    J[j,start+1+l] += x[start]*value*(power-degree*mass[l])
    return res,J


_simplex_fast = compiled(simplex_moments)


class SimplexProblem:
    def __init__(self, degree, cfg, exps):
        self.degree = degree
        self.cfg = cfg
        self.mult = [np.asarray(PARTITIONS[i],dtype=np.int64) for i in cfg]
        self.offset = np.r_[0,np.cumsum([len(x) for x in self.mult])]
        self.E = np.asarray(exps,dtype=np.int64)
        # Exact Dirichlet moment divided by volume. Scaling the homogeneous
        # monomial by its reciprocal gives the normalized Bernstein basis.
        num = math.factorial(degree+4)
        self.scale = np.array([float(Fraction(num,24*math.prod(math.factorial(k) for k in a))) for a in exps])
        patterns = [np.array(sorted(set(itertools.permutations(
            np.repeat(np.arange(len(m)),m)))),dtype=np.int64) for m in self.mult]
        self.sizes = np.array([len(p) for p in patterns],dtype=np.int64)
        self.rows = np.zeros((len(cfg),max(self.sizes),5),dtype=np.int64)
        self.multiplicities = np.zeros((len(cfg),5),dtype=np.int64)
        for i,p in enumerate(patterns):
            self.rows[i,:len(p)] = p
            self.multiplicities[i,:len(self.mult[i])] = self.mult[i]
        self.last = None

    def evaluate(self,x):
        if self.last is None or not np.array_equal(self.last,x):
            self.last = x.copy()
            self.res,self.jac = (_simplex_fast or simplex_moments)(
                self.E,self.scale,self.rows,self.offset,self.sizes,self.multiplicities,x,self.degree)
        return self.res,self.jac

    def bounds(self):
        lo = np.full(self.offset[-1],-22.)
        hi = np.full(self.offset[-1],22.)
        lo[self.offset[:-1]] = 1e-12
        hi[self.offset[:-1]] = 2.
        return lo,hi

    def expand(self,x):
        X,W = [],[]
        for i,mult in enumerate(self.mult):
            a,b = self.offset[i:i+2]
            lam,_ = decode(x[a+1:b],mult)
            for p in sorted(set(itertools.permutations(lam))):
                X.append(p[:4])
                W.append(x[a]/(24*SIZES[self.cfg[i]]))
        return np.array(X),np.array(W)


def box_moments(E, rows, offsets, sizes, v, degree):
    res = np.zeros(len(E))
    res[0] = -1.
    J = np.zeros((len(E), len(v)))
    for i in range(len(sizes)):
        start, stop = offsets[i], offsets[i+1]
        k = stop-start-1
        table = np.empty((k+1, degree+1))
        grad = np.empty_like(table)
        for c in range(k+1):
            x = 0. if c == 0 else v[start+c]
            table[c, 0], grad[c, 0] = 1., 0.
            table[c, 1], grad[c, 1] = x, 1.
            for j in range(1, degree):
                table[c, j+1] = ((2*j+1)*x*table[c, j]-j*table[c, j-1])/(j+1)
                grad[c, j+1] = ((2*j+1)*(table[c, j]+x*grad[c, j])-j*grad[c, j-1])/(j+1)
            for j in range(degree+1):
                scale = math.sqrt(2*j+1)
                table[c, j] *= scale
                grad[c, j] *= scale
        for t in range(sizes[i]):
            p = rows[i, t]
            for j in range(len(E)):
                value = 1.
                for c in range(4):
                    value *= table[p[c], E[j,c]]
                res[j] += v[start]*value/sizes[i]
                J[j,start] += value/sizes[i]
                for c in range(4):
                    if p[c] == 0:
                        continue
                    d = grad[p[c], E[j,c]]
                    for other in range(4):
                        if other != c:
                            d *= table[p[other], E[j,other]]
                    J[j,start+p[c]] += v[start]*d/sizes[i]
    return res, J


_box_fast = compiled(box_moments)


class BoxProblem:
    def __init__(self, degree, cfg, exps):
        self.degree = degree
        self.cfg = cfg
        self.E = np.asarray(exps, dtype=np.int64)
        self.offset = np.cumsum([0]+[k+1 for _, k, _, _ in cfg])
        self.sizes = np.array([len(p) for _, _, _, p in cfg], dtype=np.int64)
        self.rows = np.zeros((len(cfg), max(self.sizes), 4), dtype=np.int64)
        for i, (_, _, _, p) in enumerate(cfg):
            self.rows[i,:len(p)] = p
        self.last = None

    def evaluate(self, x):
        if self.last is None or not np.array_equal(self.last, x):
            self.last = x.copy()
            self.res, self.jac = (_box_fast or box_moments)(
                self.E, self.rows, self.offset, self.sizes, x, self.degree)
        return self.res, self.jac

    def bounds(self):
        lo = np.full(self.offset[-1], 1e-8)
        hi = np.full(self.offset[-1], 1-1e-8)
        lo[self.offset[:-1]] = 1e-13
        hi[self.offset[:-1]] = 2.
        return lo, hi

    def expand(self, x):
        return expansion(self.cfg, x)


class TimeLimit(Exception):
    pass


def source_orbits(rule):
    dom = rule["domain"]
    X = np.asarray(rule["nodes"], dtype=float)
    W = np.asarray(rule["weights"], dtype=float)
    Xq = [[Fraction(str(v)) for v in row] for row in X]
    orbits, why = detect_orbits(dom, X, W, Xq)
    if orbits is None:
        raise ValueError(f"source is not a full symmetric orbit rule: {why}")
    cfg, blocks = [], []
    box_templates = {item[2]: item for item in templates()}
    for orb, vals, w, group in orbits:
        if dom == "tesseract":
            t = tuple(sorted(v+1 for v in orb.template))
            item = box_templates[t]
            cfg.append(item)
            blocks.append(np.r_[float(w)*len(group)/16, np.clip(np.asarray(vals,dtype=float),1e-7,1-1e-7)])
        else:
            mult = tuple(orb.mult)
            last = (1-sum(m*v for m,v in zip(mult[:-1], vals)))/mult[-1]
            pairs = sorted(zip(mult, [*vals,last]), key=lambda a:(-a[0], float(a[1])))
            partition = tuple(m for m,_ in pairs)
            cfg.append(PARTITIONS.index(partition))
            mass = np.maximum(1e-12, [float(m*v) for m,v in pairs])
            mass /= mass.sum()
            blocks.append(np.r_[float(w)*len(group)*24, np.clip(np.log(mass[:-1]/mass[-1]),-21.9,21.9)])
    return cfg, blocks


def orbit_size(domain, item):
    return item[0] if domain == "tesseract" else SIZES[item]


def orbit_dof(domain, item):
    return item[1]+1 if domain == "tesseract" else len(PARTITIONS[item])


def random_block(domain, item, rng):
    if domain == "tesseract":
        return np.r_[1., rng.uniform(.04,.96,item[1])]
    m = np.asarray(PARTITIONS[item])
    q = rng.dirichlet(m.astype(float)*rng.uniform(.4,2.0))
    return np.r_[1., np.clip(np.log(q[:-1]/q[-1]),-21.9,21.9)]


def layout(domain, original, original_blocks, equations, cap, rng, attempt):
    cfg = list(original)
    blocks = [b.copy() for b in original_blocks]
    total = sum(orbit_size(domain, item) for item in cfg)
    # A same/higher degree source at or above the cap must actually lose
    # nodes. Prefer low-mass orbits, with randomized alternatives.
    while total > cap:
        costs = np.array([b[0]/orbit_size(domain,item) for item,b in zip(cfg,blocks)])
        order = np.argsort(costs)
        j = int(order[rng.integers(min(len(order),1+attempt))])
        total -= orbit_size(domain,cfg[j])
        cfg.pop(j)
        blocks.pop(j)
    old_count = len(cfg)
    # Give the nonlinear fit additional free coordinates, using several
    # orbit sizes rather than enumerating millions of exact layouts.
    types = templates() if domain == "tesseract" else list(range(len(PARTITIONS)))
    desired = equations + max(8, equations//4)
    dof = sum(orbit_dof(domain,item) for item in cfg)
    while dof < desired:
        choices = [item for item in types if orbit_size(domain,item) <= cap-total
                   and not (orbit_size(domain,item)==1 and any(orbit_size(domain,q)==1 for q in cfg))]
        if not choices:
            break
        # Bias toward generic coordinates, but mix orbit shapes and counts.
        score = np.array([(orbit_dof(domain,item)/orbit_size(domain,item))**1.25
                          * orbit_dof(domain,item)**2 for item in choices])
        item = choices[int(rng.choice(len(choices),p=score/score.sum()))]
        total += orbit_size(domain,item)
        dof += orbit_dof(domain,item)
        cfg.append(item)
        blocks.append(random_block(domain,item,rng))
    if dof < equations or not blocks:
        return None
    if len(blocks) > old_count:
        added = len(blocks)-old_count
        new_mass = (min(.025, max(.002, .001*added)) if domain=="pentatope"
                    else min(.12, max(.015, .015*added)))
        for b in blocks[:old_count]:
            b[0] *= (1-new_mass)/sum(p[0] for p in original_blocks)
        for b in blocks[old_count:]:
            b[0] = new_mass/added
    mass = sum(b[0] for b in blocks)
    for b in blocks:
        b[0] /= mass
    return cfg, np.concatenate(blocks), total


def workspace_entries(degree, equations, unknowns, points):
    # TRF's dense SVD and work arrays coexist with the Jacobian. The final
    # stock all-monomial check also allocates a 4D tensor and power tables.
    dense = 8*equations*unknowns + 4*min(equations,unknowns)**2
    numeric = (degree+1)**4 + 8*(degree+1)*points + 5*math.comb(degree+4,4)
    return max(dense,numeric)


def fits_ram(degree, equations, unknowns, points, explicit):
    return workspace_entries(degree,equations,unknowns,points) <= dense_element_budget(explicit,copies=1)


def budget_reason(domain, degree, cap, explicit=None):
    equations = equation_count(domain,degree)
    needed = workspace_entries(degree,equations,equations,cap)
    budget = dense_element_budget(explicit,copies=1)
    if needed > budget:
        return (f"{equations} invariant equations: fit/check needs at least "
                f"{8*needed/2**30:.2f} GiB; RAM workspace allowance {8*budget/2**30:.2f} GiB.")
    return None


def fit(problem, x, domain, deadline):
    lo, hi = problem.bounds()
    x = np.clip(x,lo+1e-13,hi-1e-13)
    # The augmented warm rule is an exact solution of its *own* moment
    # right-hand side. Introduce the desired moments gradually, keeping all
    # equation rows (no dropping poorly conditioned equations).
    initial = problem.evaluate(x)[0].copy()
    level, step = 0., .25
    best = np.max(np.abs(initial))
    while level < 1:
        if time.monotonic() >= deadline:
            raise TimeLimit
        next_level = min(1.,level+step)
        rhs = (1-next_level)*initial
        if domain == "pentatope":
            _, J = problem.evaluate(x)
            U, sv, _ = np.linalg.svd(J, full_matrices=False)
            transform = U.T / np.maximum(sv, max(sv[0]*1e-12,1e-14))[:,None]
        else:
            transform = None

        def evaluate(v, derivative):
            if time.monotonic() >= deadline:
                raise TimeLimit
            r, J = problem.evaluate(v)
            val = J if derivative else r-rhs
            return val if transform is None else transform@val

        result = least_squares(lambda v:evaluate(v,False),x,jac=lambda v:evaluate(v,True),
                               bounds=(lo,hi),x_scale="jac",max_nfev=200,
                               ftol=1e-13,gtol=1e-13,xtol=1e-13)
        raw = problem.evaluate(result.x)[0]
        mismatch = np.max(np.abs(raw-rhs))
        best = min(best,np.max(np.abs(raw)))
        if np.max(np.abs(raw)) < 1e-10:
            print(f"continuation={next_level:.3f} invariant residual={np.max(np.abs(raw)):.3e}",flush=True)
            return result.x
        if mismatch < 1e-8:
            x = result.x
            level = next_level
            step = min(1-level,step*1.5)
            print(f"continuation={level:.3f} invariant residual={np.max(np.abs(raw)):.3e}",flush=True)
        else:
            step *= .5
            if step < 1/128:
                print(f"continuation stalled at {level:.3f}; best invariant residual={best:.3e}",flush=True)
                break
    return None

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain",choices=("pentatope","tesseract"),required=True)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--family",choices=("minimal_fully_symmetric","minimal_pointcount_for_degree_n_PI"),required=True)
    p.add_argument("--from-rule",type=Path,required=True)
    p.add_argument("--source-label",help="repository-relative replay path for a staged source")
    p.add_argument("--max-nodes",type=int,required=True)
    p.add_argument("--seconds",type=float,default=60)
    p.add_argument("--tries",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-dense-elements",type=int)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(argv)
    if min(a.degree,a.max_nodes,a.seconds,a.tries)<1:
        p.error("positive degree, count, time and tries required")
    deadline=time.monotonic()+a.seconds
    rule=load_rule(a.from_rule)
    if rule["domain"]!=a.domain or rule["quality"]!="PI" or rule.get("symmetry")!="full":
        p.error("a full symmetric PI source in the same dimension is required")
    reason = budget_reason(a.domain,a.degree,a.max_nodes,a.max_dense_elements)
    if reason:
        print(reason,flush=True)
        return
    exps=invariant_exponents(a.domain,a.degree)
    try:
        original,blocks=source_orbits(rule)
        rng=np.random.default_rng(a.seed)
        best=a.max_nodes+1
        for attempt in range(a.tries):
            if time.monotonic()>=deadline:
                break
            setup=layout(a.domain,original,blocks,len(exps),best-1,rng,attempt)
            if setup is None:
                print("No admissible orbit extension within the node cap.",flush=True)
                continue
            cfg,x,count=setup
            if not fits_ram(a.degree,len(exps),len(x),count,a.max_dense_elements):
                print(f"{len(exps)} x {len(x)} fit exceeds available RAM.",flush=True)
                continue
            problem=SimplexProblem(a.degree,cfg,exps) if a.domain=="pentatope" else BoxProblem(a.degree,cfg,exps)
            print(f"{a.domain} degree={a.degree}, {count} nodes, {len(exps)} equations, {len(x)} variables, start {attempt}",flush=True)
            result=fit(problem,x,a.domain,deadline)
            if result is None:
                continue
            X,W=problem.expand(result)
            if (len(W)!=count or not np.all(np.isfinite(X)) or not np.all(np.isfinite(W))
                    or W.min()<=0 or margin(a.domain,X)<=1e-10):
                continue
            if len(W)>1 and cKDTree(X).query(X,k=2)[0][:,1].min()<1e-7:
                continue
            residual=moment_residual(a.domain,a.degree,X,W)
            if not np.isfinite(residual) or residual>1e-11 or rule_symmetry_key(dict(domain=a.domain,nodes=X,weights=W))!="full":
                continue
            tag="MSYM" if a.family=="minimal_fully_symmetric" else "MPC"
            rid=f"CA-{'T4' if a.domain=='pentatope' else 'C4'}-{a.degree:02d}-{count}-PI-{tag}"
            source=a.from_rule.resolve()
            try:
                source=source.relative_to(ROOT)
            except ValueError:
                pass
            replay=["python","code/four_d_warm_search.py","--domain",a.domain,"--degree",str(a.degree),
                    "--family",a.family,"--from-rule",a.source_label or str(source),"--max-nodes",str(a.max_nodes),
                    "--seed",str(a.seed),"--seconds",str(a.seconds),"--tries",str(a.tries)]
            if a.max_dense_elements is not None:
                replay.extend(("--max-dense-elements",str(a.max_dense_elements)))
            command=shlex.join([*replay,"--out","results"])
            previous=rule.get("reproduce") or {}
            if previous.get("command"):
                command=previous["command"]+" && "+command
            data=dict(id=rid,domain=a.domain,dimension=4,degree=a.degree,points=count,quality="PI",
                      family=a.family,symmetry="full",origin="found",status="proposed",author="OpenAI (AI-assisted)",
                      method=(f"Full-symmetry orbit warm elevation/reduction from {rule['id']}, optimized nodes and weights; "
                              "invariant analytic Jacobian. Source method: "+rule.get("method","")),
                      reproduce=dict(script="code/four_d_warm_search.py",seed=previous.get("seed") if previous.get("seed") is not None else a.seed,command=command),
                      nodes=X.tolist(),weights=W.tolist())
            a.out.mkdir(parents=True,exist_ok=True)
            write_rule(a.out/(rid+".json"),data)
            print(f"Accepted {rid}; full residual={residual:.3e}",flush=True)
            best=count
            original,blocks=source_orbits(data)
    except TimeLimit:
        print("Warm search soft deadline reached.",flush=True)


if __name__=="__main__":
    main()
