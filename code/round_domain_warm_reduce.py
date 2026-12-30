"""Warm deletion of positive shell and torus rules, optionally in antipodal pairs.

All nonlinear solves use analytic geometry derivatives and an orthogonal
whitening of the independent, normalized polynomial moments.  Antipodal
mode deliberately tries whole pairs, including overdetermined layouts:
the final independent moment and geometry checks decide acceptance.
"""
import argparse
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import lstsq
from scipy.spatial import cKDTree

from search_memory import dense_element_budget

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_atlas as atlas

VOLUME = {"shell": 4 * math.pi / 3 * (1 - .5**3),
          "torus": 8 * math.pi**2}


def df(k):
    value = 1
    while k > 1:
        value *= k
        k -= 2
    return value


def normalized_moment(domain, ex):
    a, b, c = map(int, ex)
    if a % 2 or b % 2 or c % 2:
        return 0.
    k = a + b + c
    if domain == "shell":
        return (3 * df(a-1)*df(b-1)*df(c-1)/((k+3)*df(k+1))
                * (1-.5**(k+3))/(1-.5**3))
    # Scale the torus x and y coordinates by 3.  Surface measure has the
    # radial factor R+cos(v), so its normalized moment has one extra power.
    ang = Fraction(df(a-1)*df(b-1), df(a+b))
    n = a+b+1
    total = sum(math.comb(n, j)*2**(n-j)*Fraction(df(j-1)*df(c-1), df(j+c))
                for j in range(0, n+1, 2))
    return float(ang*total/2)/3.**(a+b)


class Basis:
    def __init__(self, domain, degree, central):
        self.domain = domain
        self.degree = degree
        self.central = central
        self.ex = np.array([p for p in product(range(degree+1), repeat=3)
                            if sum(p) <= degree and (domain != "torus" or p[0] < 4)
                            and (not central or sum(p) % 2 == 0)])
        self.m = np.array([normalized_moment(domain, p) for p in self.ex])
        k = len(self.ex)
        if k*k > dense_element_budget(copies=5):
            raise MemoryError("orthogonal basis exceeds the current available-RAM allowance")
        G = np.array([[normalized_moment(domain, a+b) for b in self.ex] for a in self.ex])
        E, U = np.linalg.eigh(G)
        if E[0] <= 0:
            raise ValueError("moment Gram matrix is not positive definite")
        self.T = (U/np.sqrt(E)).T
        print("basis", k, "Gram minimum", E[0], flush=True)

    def geometry(self, p):
        if self.domain == "torus":
            u, v, w = np.split(p, 3)
            r = 2+np.cos(v)
            x = np.array([r*np.cos(u)/3, r*np.sin(u)/3, np.sin(v)])
            deriv = (np.array([-x[1], x[0], np.zeros_like(u)]),
                     np.array([-np.sin(v)*np.cos(u)/3, -np.sin(v)*np.sin(u)/3, np.cos(v)]))
        else:
            r, t, u, w = np.split(p, 4)
            x = np.array([r*np.sin(t)*np.cos(u), r*np.sin(t)*np.sin(u), r*np.cos(t)])
            deriv = (x/r, np.array([r*np.cos(t)*np.cos(u), r*np.cos(t)*np.sin(u), -r*np.sin(t)]),
                     np.array([-x[1], x[0], np.zeros_like(u)]))
        return x, deriv, w

    def residual(self, p, gradient=False, whiten=True):
        x, deriv, w = self.geometry(p)
        powers = [x[c][None, :]**np.arange(self.degree+1)[:, None] for c in range(3)]
        P = [powers[c][self.ex[:, c]] for c in range(3)]
        B = P[0]*P[1]*P[2]
        f = B@w-self.m
        if not gradient:
            return self.T@f if whiten else f
        grad = []
        for c in range(3):
            a = self.ex[:, c]
            G = a[:, None]*powers[c][np.maximum(0, a-1)]
            for d in range(3):
                if d != c:
                    G *= P[d]
            grad.append(G)
        cols = [sum(v[c]*grad[c] for c in range(3))*w for v in deriv]
        J = np.column_stack([*cols, B])
        return self.T@f, self.T@J


def pairs(A):
    x, w = A[:, :3], A[:, 3]
    d, j = cKDTree(x).query(-x)
    if d.max() > 1e-8 or np.max(abs(w-w[j])) > 1e-8:
        raise ValueError("central mode needs antipodal weighted pairs")
    seen = set()
    rows = []
    for i, k in enumerate(j):
        if i in seen:
            continue
        if i == k or j[k] != i:
            raise ValueError("antipodal matching is not a bijection")
        rows.append(np.r_[(x[i]-x[k])/2, w[i]+w[k]])
        seen.update((i, k))
    return np.array(rows)


def expand(domain, basis, p):
    x, _, w = basis.geometry(p)
    x = x.T.copy()
    if domain == "torus":
        x[:, :2] *= 3
    rows = np.column_stack((x, w*VOLUME[domain]))
    if basis.central:
        rows[:, 3] *= .5
        rows = np.vstack([rows, rows*np.array([-1., -1., -1., 1.])])
    return rows


def pack(domain, A):
    x, w = A[:, :3], A[:, 3]/VOLUME[domain]
    u = np.arctan2(x[:, 1], x[:, 0])
    if domain == "torus":
        v = np.arctan2(x[:, 2], np.hypot(x[:, 0], x[:, 1])-2)
        return np.r_[u, v, w]
    r = np.linalg.norm(x, axis=1)
    t = np.arccos(np.clip(x[:, 2]/r, -1, 1))
    return np.r_[np.clip(r, .500000002, .999999998), t, u, w]


def fit(basis, A, deadline):
    n = len(A)
    p = pack(basis.domain, A)
    if basis.domain == "torus":
        low = np.r_[np.full(2*n, -np.inf), np.full(n, 1e-9)]
        high = np.r_[np.full(2*n, np.inf), np.ones(n)]
    else:
        low = np.r_[np.full(n, .500000001), np.full(2*n, -np.inf), np.full(n, 1e-9)]
        high = np.r_[np.full(n, .999999999), np.full(2*n, np.inf), np.ones(n)]
    if basis.ex.shape[0]*len(p) > dense_element_budget(copies=5):
        raise MemoryError("fit exceeds the current available-RAM allowance")

    def get(p, jac=False):
        if time.monotonic() >= deadline:
            raise TimeoutError("fit deadline reached")
        return basis.residual(p, jac)[1] if jac else basis.residual(p)

    result = least_squares(get, p, jac=lambda p: get(p, True),
                           bounds=(low, high), max_nfev=350,
                           ftol=1e-13, xtol=1e-13, gtol=1e-13)
    # Newton polish reduces the raw moment error of a nearly converged fit.
    v = result.x
    for _ in range(4):
        f, J = basis.residual(v, True)
        if np.linalg.norm(f) >= 1e-8:
            break
        d = np.linalg.lstsq(J, -f, rcond=1e-13)[0]
        trial = v+d
        if (np.any(trial <= low) or np.any(trial >= high)
                or np.linalg.norm(basis.residual(trial)) >= np.linalg.norm(f)):
            break
        v = trial
    return float(np.linalg.norm(basis.residual(v))), expand(basis.domain, basis, v)


def torus_fraction(a, b, c):
    if a%2 or b%2 or c%2:
        return Fraction(0)
    ang=Fraction(df(a-1)*df(b-1),df(a+b))
    n=a+b+1
    total=sum(math.comb(n,j)*2**(n-j)*Fraction(df(j-1)*df(c-1),df(j+c)) for j in range(0,n+1,2))
    return ang*total/2

def polish_torus(A, q, central, seed, steps=40):
    """Minimize raw stored-monomial roundoff without changing the layout."""
    B=pairs(A) if central else A.copy()
    p=pack("torus",B).astype(np.longdouble)
    ex=np.array([v for v in product(range(q+1),repeat=3) if sum(v)<=q and (not central or sum(v)%2==0)])
    exact=[torus_fraction(*map(int,v)) for v in ex]
    target=np.array([np.longdouble(m.numerator)/np.longdouble(m.denominator) for m in exact])
    def data(p):
        u,v,w=np.split(p,3)
        r=2+np.cos(v)
        x=np.array([r*np.cos(u),r*np.sin(u),np.sin(v)])
        X=np.array(x.T,dtype=float)
        W=np.array(w*VOLUME["torus"],dtype=float)
        if central:
            X=np.vstack([X,-X])
            W=np.r_[W*.5,W*.5]
        return X,W
    def system(p):
        X,W=data(p)
        n=len(p)//3
        if central:
            X=X[:n]
            W=W[:n]*2
        x=X.T.astype(np.longdouble)
        w=W.astype(np.longdouble)/np.longdouble(VOLUME["torus"])
        P=[x[c][None,:]**np.arange(q+1)[:,None] for c in range(3)]
        f=[P[c][ex[:,c]] for c in range(3)]
        M=f[0]*f[1]*f[2]
        r=M@w-target
        grad=[]
        for c in range(3):
            G=ex[:,c,None]*P[c][np.maximum(0,ex[:,c]-1)]
            for d in range(3):
                if d!=c:
                    G*=f[d]
            grad.append(G)
        du=-x[1]*grad[0]+x[0]*grad[1]
        u,v,_=np.split(p,3)
        dv=-np.sin(v)*np.cos(u)*grad[0]-np.sin(v)*np.sin(u)*grad[1]+np.cos(v)*grad[2]
        J=np.array(np.c_[du*w,dv*w,M],dtype=float)
        return r,J
    initial=atlas.moment_residual("torus",q,A[:,:3],A[:,3])
    best=initial
    result=A
    rng=np.random.default_rng(seed)
    for it in range(steps):
        r,J=system(p)
        step=lstsq(J,np.array(-r,dtype=float),cond=1e-12,lapack_driver='gelsd')[0].astype(np.longdouble)
        # Compare several roundoff-level corrections of the same solution.
        choices=[]
        for alpha in (1.,.5,1.5,.75,.25,2.0):
            trial=p+alpha*step
            X,W=data(trial)
            e=atlas.moment_residual("torus",q,X,W)
            rr=np.max(np.abs(system(trial)[0]))
            choices.append((float(rr),e,trial,X,W))
            if e<best:
                best=e
                result=np.c_[X,W]
                print("degree",q,"iteration",it,"new stock residual",best,"wide",rr,flush=True)
        choices.sort(key=lambda t:(t[0],t[1]))
        p=choices[0][2]
        if it%5==4:
            p+=rng.normal(0,2e-17,len(p))
    print("final",q,initial,best,"minw",result[:,3].min(),flush=True)
    return result


def checked(domain, degree, Y):
    x, w = Y[:, :3], Y[:, 3]
    if not np.all(np.isfinite(Y)) or w.min() <= 0:
        return False
    if atlas.margin(domain, x) < -atlas.INSIDE_TOL:
        return False
    if cKDTree(x).query(x, k=2)[0][:, 1].min() <= 1e-6:
        return False
    return atlas.moment_residual(domain, degree, x, w) <= atlas.RES_TOL


def write_candidate(args, A, source_rule, method):
    tag = {"shell": "H3", "torus": "Q3"}[args.domain]
    rid = f"CA-{tag}-{args.degree:02d}-{len(A)}-PI-MPC"
    previous = source_rule.get("reproduce", {})
    seed = previous.get("seed")
    seeds = (seed if isinstance(seed, list) else [seed] if seed is not None else [])+[args.seed]
    command = shlex.join(["python", "code/round_domain_warm_reduce.py", *sys.argv[1:]])
    method += " from " + source_rule.get("id", str(args.from_rule))
    method += ". " + source_rule.get("method", "")
    result = dict(id=rid, domain=args.domain, dimension=3, degree=args.degree,
                  family="minimal_pointcount_for_degree_n_PI", points=len(A),
                  quality="PI", origin="found", status="proposed", author="OpenAI (AI-assisted)",
                  method=method, reproduce=dict(script="code/round_domain_warm_reduce.py",
                      seed=seeds, command=" && ".join(filter(None, [previous.get("command"), command]))),
                  nodes=A.tolist())
    for field in ("source", "reference"):
        if field in source_rule:
            result[field] = source_rule[field]
    path = args.out/(rid+".json")
    path.write_text(json.dumps(result, indent=1)+"\n", encoding="utf-8")
    print("accepted", path, flush=True)


def search(args):
    source = json.loads(args.from_rule.read_text(encoding="utf-8"))
    data = source["nodes"] if isinstance(source, dict) else source
    A = np.asarray(data, dtype=float)
    if A.ndim != 2 or A.shape[1] != 4 or len(A) < 2:
        raise ValueError("expected combined xyz-and-weight rows")
    source_rule = source if isinstance(source, dict) else {}
    if source_rule and (source_rule.get("domain") != args.domain or source_rule.get("degree", 0) < args.degree):
        raise ValueError("source must match the domain and at least the requested degree")
    if not checked(args.domain, args.degree, A):
        raise ValueError("source fails the requested numerical and geometry checks")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.polish_only:
        if args.domain != "torus":
            raise ValueError("raw-moment roundoff polish is for torus rules")
        A = polish_torus(A, args.degree, args.central, args.seed)
        if checked(args.domain, args.degree, A):
            write_candidate(args, A, source_rule, "Raw monomial roundoff polish")
        return A
    basis = Basis(args.domain, args.degree, args.central)
    deadline = time.monotonic()+args.seconds
    rng = np.random.default_rng(args.seed)
    while time.monotonic() < deadline and len(A) > 2:
        B = pairs(A) if args.central else A.copy()
        x = B[:, :3]
        if len(B)**2*4 > dense_element_budget(copies=5):
            raise MemoryError("neighbor ranking exceeds the available-RAM allowance")
        distances = np.linalg.norm(x[:, None, :]-x[None, :, :], axis=2)
        if args.central:
            distances = np.minimum(distances, np.linalg.norm(x[:, None, :]+x[None, :, :], axis=2))
        np.fill_diagonal(distances, np.inf)
        nn = np.argmin(distances, axis=1)
        order = list(dict.fromkeys([*np.argsort(B[:, 3]), *np.argsort(distances.min(1)),
                                   *rng.permutation(len(B))]))[:args.tries]
        best = math.inf
        accepted = None
        for i in order:
            if time.monotonic() >= deadline:
                break
            C = B.copy()
            C[nn[i], 3] += C[i, 3]
            C = np.delete(C, i, axis=0)
            try:
                error, Y = fit(basis, C, deadline)
            except TimeoutError:
                break
            except (ValueError, np.linalg.LinAlgError):
                continue
            best = min(error, best)
            gap = cKDTree(Y[:, :3]).query(Y[:, :3], k=2)[0][:, 1].min()
            print("trying", len(Y), "residual", error, "min weight", Y[:, 3].min(), "separation", gap, flush=True)
            if error < 1e-11 and Y[:, 3].min() > 1e-8 and gap > 1e-6 and checked(args.domain, args.degree, Y):
                accepted = Y
                break
        print("best residual at", len(A)-(2 if args.central else 1), best, flush=True)
        if accepted is None:
            break
        A = accepted
        method = ("Weighted antipodal-pair deletion" if args.central else "Free node deletion")
        method += " and analytic orthogonal moment refit"
        write_candidate(args, A, source_rule, method)
    return A


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(VOLUME), required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--from-rule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--central", action="store_true")
    parser.add_argument("--polish-only", action="store_true", help="torus: polish the stored raw monomial roundoff, preserving count")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tries", type=int, default=24)
    parser.add_argument("--seconds", type=float, default=120)
    args = parser.parse_args()
    if min(args.degree, args.tries, args.seconds) <= 0:
        parser.error("positive degree, attempts and duration required")
    search(args)


if __name__ == "__main__":
    main()
