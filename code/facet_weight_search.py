"""Fit equal or theoretical weights on simplices, prisms and pyramids in collapsed angles."""
import argparse
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist

from cubature_atlas import Basis, duffy, VOL

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from build_atlas import SYM, moment_residual, theoretical_weight_deviation
from rule_io import load_rule, write_rule


def evaluate(B, p, equal):
    X = duffy(B.name, (1-np.cos(p))/2)
    if equal:
        rho = np.ones(len(p))
    elif B.name == "tetra":
        rho = np.sqrt((1-X.sum(1))*X.prod(1))
    elif B.name == "triangle":
        x, y = X.T
        rho = np.sqrt((1-(x+y))*x*y)
    elif B.name == "prism":
        x, y, z = X.T
        rho = np.sqrt((1-(x+y))*x*y*(1-z*z))
    else:
        x, y, z = X.T
        t = (1-z)**2
        rho = np.sqrt(z*(t-x*x)*(t-y*y))
    return X, rho, B(X)


def solve(B, p, equal):
    damping = 1e-3
    volume = VOL[B.name]
    for step in range(140):
        X, rho, F = evaluate(B, p, equal)
        w = volume*rho/rho.sum()
        r = w@F-B.T
        err = np.linalg.norm(r)
        if err < 5e-14 or damping > 1e6:
            break
        # Each basis row and each unnormalised density depends on one node only.
        J = np.empty((len(r), len(p), p.shape[1]))
        for axis in range(p.shape[1]):
            q = p.astype(complex)
            q[:, axis] += 1e-25j
            _, g, V = evaluate(B, q, equal)
            J[:, :, axis] = (V.imag.T*w + (F.T-(w@F)[:, None]/volume)*g.imag*volume/rho.sum())*1e25
        J = J.reshape(len(r), -1)
        H = J@J.T
        for attempt in range(12):
            delta = J.T@cho_solve(cho_factor(H+damping*np.eye(len(r))), r)
            q = np.arccos(np.cos(p-delta.reshape(p.shape))).clip(0.005, np.pi-0.005)
            _, g, V = evaluate(B, q, equal)
            if np.linalg.norm((volume*g/g.sum())@V-B.T) < err:
                p = q
                damping = max(1e-13, damping/4)
                break
            damping *= 5
    X, rho, F = evaluate(B, p, equal)
    w = volume*rho/rho.sum()
    return X, w, np.linalg.norm(w@F-B.T)


def reduced_angles(dom, nodes, count):
    """Merge closest pairs and invert the collapsed coordinate map for a refit."""
    from scipy.spatial import cKDTree
    x = np.array(nodes, dtype=float)
    if not 2 <= count < len(x):
        raise ValueError("expected a smaller target count")
    while len(x) > count:
        distances, indices = cKDTree(x).query(x, k=2)
        i = distances[:, 1].argmin()
        j = indices[i, 1]
        x[i] = (x[i]+x[j])/2
        x = np.delete(x, j, axis=0)
    if dom == "prism":
        x[:, 0] /= 1-x[:, 1]
        x[:, 2] = (1+x[:, 2])/2
    else:
        x[:, :2] = (1+x[:, :2]/(1-x[:, 2:]))/2
    return np.arccos(np.clip(1-2*x, -1, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["pyramid", "prism", "triangle", "tetra"])
    parser.add_argument("degree", type=int)
    parser.add_argument("tag", choices=["TW", "EQW"])
    parser.add_argument("counts", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--reduce-from", type=Path, help="merge nearby equal-weight nodes before refitting")
    args = parser.parse_args()
    if args.degree < 1 or min(args.counts) < 2:
        parser.error("positive degree and at least two points required")
    dom = args.domain
    dim = 2 if dom == "triangle" else 3
    equal = args.tag == "EQW"
    B = Basis(dom, args.degree, check_ortho=False)
    rng = np.random.default_rng(args.seed)
    for count in args.counts:
        u = rng.random((count, dim))
        if equal:
            if dom == "tetra":
                u[:, 2] = 1-u[:, 2]**(1/3)
            if dom in ("prism", "triangle", "tetra"):
                u[:, 1] = 1-u[:, 1]**0.5
            else:
                u[:, 2] = 1-u[:, 2]**(1/3)
        p = np.arccos(1-2*u) if equal else np.pi*(0.05+0.9*u)
        if args.reduce_from:
            source = load_rule(args.reduce_from)
            if not equal or dom not in ("prism", "pyramid") or source["domain"] != dom:
                parser.error("reduction requires a matching prism or pyramid EQW start")
            p = reduced_angles(dom, source["nodes"], count)
        X, w, err = solve(B, p, equal)
        print(dom, args.degree, args.tag, count, err, pdist(X).min(), flush=True)
        if err > 1e-12 or moment_residual(dom, args.degree, X, w) > 1e-13 or pdist(X).min() < 1e-5:
            continue
        if not equal and theoretical_weight_deviation(dom, X, w) > 1e-13:
            continue
        rid = f"CA-{SYM[dom]}-{args.degree:02}-{count}-PI-{args.tag}"
        data = dict(id=rid, family="equal_weights" if equal else "theoretical_weights",
                    domain=dom, dimension=dim, degree=args.degree, points=count,
                    quality="PI", origin="found", author="OpenAI Codex (AI-assisted)", status="proposed",
                    method="Damped Newton on orthonormal moments in collapsed angle coordinates with prescribed weights.",
                    reproduce=dict(script="code/facet_weight_search.py", seed=args.seed,
                                   command="OPENBLAS_NUM_THREADS=1 python "+shlex.join(sys.argv)),
                    nodes=X.tolist(), weights=w.tolist())
        args.out.mkdir(parents=True, exist_ok=True)
        write_rule(str(args.out/(rid+".json")), data)
        break


if __name__ == "__main__":
    main()
