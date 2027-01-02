"""Numerically polish fixed-density S3 triangle orbits with exact moments.

The float64 fit uses a quadrature approximation to the invariant targets and
can leave a small but proof-relevant residual. Arb is used here as a
high-precision numerical Newton solver, not as an existence certificate.
"""
import argparse
from math import factorial
from pathlib import Path
import sys
import numpy as np
from flint import arb, arb_mat, ctx, fmpq
from scipy.linalg import qr


def exact_mean(i, j):
    value = fmpq(0)
    for u in range(i + 1):
        for v in range(i - u + 1):
            w = i - u - v
            a, b, c = u + v + j, u + w + j, v + w + j
            value += fmpq(2 * factorial(i) * factorial(a) * factorial(b) * factorial(c),
                          factorial(u) * factorial(v) * factorial(w) * factorial(a + b + c + 2))
    return value * 3**i * 27**j


def polish(degree, p, m, g, c, max_steps=8):
    """Return a float64 representative vector after exact-target Newton polish."""
    powers = [(i, j) for i in range(degree // 2 + 1)
              for j in range(degree // 3 + 1) if 0 < 2*i + 3*j <= degree]
    if len(p) < len(powers):
        return np.asarray(p)
    old = ctx.dps
    try:
        ctx.dps = 80
        means = [arb(exact_mean(i, j)) for i, j in powers]
        x = [arb(repr(float(t))) for t in p]
        h = arb("1e-25")

        def residual(v):
            reps = []
            for t in v[:m]:
                a = t/2
                reps.append((a, a, 1-2*a, 3))
            for u, t in zip(v[m::2], v[m+1::2]):
                a = u/3
                reps.append((a, a+(1-u)*t/2, a+(1-u)*(1-t/2), 6))
            for _ in range(c):
                a = arb(1)/3
                reps.append((a, a, a, 1))
            rows = [(k*(a*b*d).sqrt(), 3*(a*b+a*d+b*d), 27*a*b*d) for a,b,d,k in reps]
            den = sum(t[0] for t in rows)
            return [sum(r*s**i*t**j for r,s,t in rows)/den - mean
                    for (i,j), mean in zip(powers, means)]

        for _ in range(max_steps):
            f = residual(x)
            if max(float(abs(t)) for t in f) < 1e-45:
                break
            cols = []
            for k in range(len(x)):
                xp, xm = x.copy(), x.copy()
                xp[k] += h
                xm[k] -= h
                cols.append([(a-b)/(2*h) for a,b in zip(residual(xp), residual(xm))])
            if len(x) == len(powers):
                take = list(range(len(x)))
            else:
                J = np.array([[float(col[i]) for col in cols] for i in range(len(powers))])
                take = list(qr(J, pivoting=True, mode="economic")[2][:len(powers)])
            A = arb_mat([[cols[k][i].mid() for k in take] for i in range(len(powers))])
            try:
                delta = A.solve(arb_mat([[t.mid()] for t in f]))
            except (ValueError, ZeroDivisionError):
                break
            trial = x.copy()
            for i,k in enumerate(take):
                trial[k] = (x[k] - delta[i,0]).mid()
            if not all(0 < float(t) < 1 for t in trial):
                return np.asarray(p)
            if max(float(abs(t)) for t in residual(trial)) >= max(float(abs(t)) for t in f):
                break
            x = trial
        return np.array([float(t) for t in x])
    finally:
        ctx.dps = old


def parameters(X):
    groups = {}
    for u,v in X:
        z = tuple(sorted((1-u-v,u,v)))
        groups.setdefault(tuple(round(t,12) for t in z), []).append(z)
    a, b, c = [], [], 0
    for vals in groups.values():
        z = np.mean(vals,axis=0)
        if len(vals) == 3:
            t = (z[0]+z[1])/2 if abs(z[0]-z[1]) < abs(z[1]-z[2]) else (z[1]+z[2])/2
            a.append(2*t)
        elif len(vals) == 6:
            u = 3*z[0]
            b.append((u,2*(z[1]-z[0])/(1-u)))
        elif len(vals) == 1:
            c += 1
        else:
            raise ValueError("not a complete S3 orbit")
    return np.array(a+[t for pair in b for t in pair]),len(a),len(b),c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-rule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"tools"))
    from rule_io import load_rule, write_rule
    from triangle_theoretical_orbits import expand
    rule = load_rule(args.from_rule)
    p,m,g,c = parameters(np.asarray(rule["nodes"]))
    X,W = expand(polish(rule["degree"],p,m,g,c),m,g,c)
    rho = np.sqrt((1-X.sum(1))*X.prod(1))
    W = .5*rho/rho.sum()
    rule["nodes"] = X.tolist()
    rule["weights"] = W.tolist()
    rule["method"] = "High-precision exact-target S3 Newton polish. " + rule["method"]
    rule["reproduce"]["command"] += (" && python code/triangle_theoretical_polish.py --from-rule results/"
                                      + rule["id"] + ".json --out results-polished")
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/(rule["id"]+".json"),rule)


if __name__ == "__main__":
    main()
