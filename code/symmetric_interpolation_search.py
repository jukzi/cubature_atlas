"""Positive symmetric complete-polynomial interpolation.

Use the orbit multiplicities of the degree-q barycentric lattice, perturb
orbit shapes in the interior, and fit positive mass in the independent
symmetric homogeneous barycentric moments. Actual unisolvence is checked
on the complete polynomial space, not inferred from the invariant system.
Also includes analytic low-degree cone and prism layouts.
"""
import argparse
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
import add_interpolation as interp
import build_atlas as atlas
from rule_io import write_rule

SIMPLEX = ("triangle", "tetra", "pentatope")
DOMAINS = (*SIMPLEX, "cone", "prism")


def canonical_compositions(q, d):
    return [p for p in interp.compositions(q, d) if tuple(sorted(p)) == p]


def low_degree_rule(domain, degree):
    """Two analytic symmetric interpolation layouts on nonsimplex domains."""
    if domain == "cone" and degree == 1:
        x = np.array([[.25, 0, .6], [-.25, 0, .6], [0, .25, .9], [0, -.25, .9]])
        weights = np.full(4, atlas.VOL[domain] / 4)
    elif domain == "prism" and degree == 2:
        # A centroid and a three-point orbit on z=0, plus the reflected
        # three-point orbit at z=±4/5. Solve the two nonconstant invariant
        # moments E[z²]=1/3 and E[barycentric coordinate²]=1/6.
        a = np.array(sorted(set(itertools.permutations([.75, .125, .125]))))[:,1:]
        b = np.array(sorted(set(itertools.permutations([.7, .15, .15]))))[:,1:]
        x = np.vstack([[1/3, 1/3, 0], np.c_[a, np.zeros(3)],
                       np.c_[b, np.full(3,.8)], np.c_[b, np.full(3,-.8)]])
        weights = np.r_[.2425, np.full(3, .23666666666666667/3),
                        np.full(6, .5208333333333333/6)] * atlas.VOL[domain]
    else:
        return None
    metric = interp.interpolation_metrics(domain, x, interp.memory_budget())
    rule = dict(domain=domain, nodes=x, weights=weights)
    if metric["degree"] != degree or not atlas.best_symmetric_rule(rule):
        raise ValueError("analytic interpolation layout failed rank or symmetry")
    if len(x) != interp.space_dimension(domain, degree) or np.min(weights) <= 0:
        raise ValueError("invalid analytic interpolation layout")
    if atlas.moment_residual(domain,degree,x,weights) > atlas.RES_TOL:
        raise ValueError("analytic interpolation layout failed moments")
    return metric["condition"], x, weights


def search(domain, degree, seed=42, seconds=30, tries=20):
    if domain not in SIMPLEX:
        return low_degree_rule(domain, degree)
    d = atlas.DIM[domain]
    count = interp.space_dimension(domain, degree)
    budget = interp.memory_budget()
    if budget is not None and 8 * 4 * count * count > budget:
        return None
    pattern = canonical_compositions(degree, d + 1)
    rng = np.random.default_rng(seed)
    end = time.monotonic() + seconds
    eq = np.array(pattern, dtype=int)
    target = np.array([math.factorial(d)*math.prod(math.factorial(k) for k in e)/math.factorial(degree+d) for e in eq])
    groups = []
    offset = 0
    for p in pattern:
        values, multiplicity = np.unique(p, return_counts=True)
        labels = np.repeat(np.arange(len(values)), multiplicity)
        permutations = np.array(sorted(set(itertools.permutations(labels))))
        groups.append((values, multiplicity, permutations, slice(offset, offset+len(values))))
        offset += len(values)
    if sum(len(g[2]) for g in groups) != count:
        raise ValueError("invalid simplex interpolation lattice")
    best = None
    for trial in range(tries):
        if time.monotonic() >= end:
            break
        z = np.zeros(offset + len(groups))
        for values, multiplicity, perms, sl in groups:
            delta = rng.uniform(.1,.8) if trial else .25
            z[sl] = np.log(values+delta) + rng.normal(0,.12*bool(trial),len(values))
        z[offset:] = np.log([len(g[2])/count for g in groups])

        def unpack(z):
            masses = np.exp(z[offset:])
            all_bary = []
            for _, mult, perms, sl in groups:
                v = np.exp(z[sl]-max(z[sl]))
                v /= mult@v
                all_bary.append(v[perms])
            return masses, all_bary

        def residual(z):
            if time.monotonic() >= end:
                raise TimeoutError
            masses, bary = unpack(z)
            F = np.array([np.prod(x[:,None,:]**eq[None,:,:],axis=2).mean(axis=0) for x in bary])
            return (masses@F)/target - 1
        try:
            fit = least_squares(residual,z,bounds=(-30,30),max_nfev=300,
                                gtol=1e-13,ftol=1e-13,xtol=1e-13)
        except (TimeoutError,ValueError,np.linalg.LinAlgError):
            break
        error = np.max(abs(fit.fun))
        if error > 1e-11:
            continue
        masses, bary = unpack(fit.x)
        x = np.vstack(bary)[:,1:]
        weights = np.concatenate([np.full(len(b),m/len(b)) for m,b in zip(masses,bary)])*atlas.VOL[domain]
        if atlas.margin(domain,x) < 1e-6 or np.min(weights)<1e-8*atlas.VOL[domain]/count:
            continue
        if cKDTree(x).query(x,k=2)[0][:,1].min()<1e-5:
            continue
        if atlas.moment_residual(domain,degree,x,weights)>atlas.RES_TOL:
            continue
        rule = dict(domain=domain, nodes=x, weights=weights)
        if not atlas.best_symmetric_rule(rule):
            continue
        try:
            metric = interp.interpolation_metrics(domain,x,interp.memory_budget())
        except (interp.Unavailable,np.linalg.LinAlgError,ValueError):
            continue
        if metric["degree"] != degree:
            continue
        if best is None or metric["condition"] < best[0]:
            best = metric["condition"],x,weights
            print("FOUND",domain,degree,count,"condition",best[0],flush=True)
            if metric["condition"]<100:
                return best
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=DOMAINS,required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--seconds",type=int,default=30)
    parser.add_argument("--tries",type=int,default=20)
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    if a.degree < 1 or a.seconds <= 0 or a.tries < 1:
        parser.error("positive degree and search budget required")
    result = search(a.domain, a.degree, a.seed, a.seconds, a.tries)
    if result is None:
        return
    cond, x, w = result

    method = (
        "Fully symmetric inward perturbation of a barycentric interpolation lattice with "
        "positive independently fitted orbit masses and complete polynomial rank measurement."
        if a.domain in SIMPLEX else
        "Analytic positive symmetric orbit layout with independent complete polynomial rank measurement."
    )
    script = "code/symmetric_interpolation_search.py"
    command = shlex.join([
        "python", script, "--domain", a.domain, "--degree", str(a.degree),
        "--seed", str(a.seed), "--seconds", str(a.seconds), "--tries", str(a.tries),
        "--out", "results",
    ])
    rule = dict(
        id=f"CA-{atlas.SYM[a.domain]}-{a.degree:02d}-{len(w)}-PI-SINTP",
        family="symmetric_interpolation",
        domain=a.domain, degree=a.degree, dimension=atlas.DIM[a.domain], points=len(w),
        quality="PI", symmetry=atlas.rule_symmetry_key(dict(domain=a.domain, nodes=x, weights=w)),
        status="proposed", origin="found", author="Cubature Atlas numerical search",
        method=method, reproduce=dict(script=script, seed=a.seed, command=command),
        interpolation=dict(degree=a.degree, condition=cond), nodes=x.tolist(), weights=w.tolist(),
    )
    a.out.mkdir(parents=True,exist_ok=True)
    write_rule(a.out / (rule["id"] + ".json"), rule)


if __name__ == "__main__":
    main()
