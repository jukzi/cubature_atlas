"""Smooth variable-position mass fading for full D3h triangular prism rules.

Reuse the native compact orthogonal invariant basis and its ordered interior
coordinate map. Fade one orbit mass to zero while its coordinates remain
variable, then remove that orbit and independently check the smaller rule.
"""
from search_memory import workspace_budget_bytes
import argparse
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

import prism_compact_extend as compact
import prism_orthogonal_search as orthogonal
from rule_io import load_rule, write_rule
import build_atlas as atlas


class FixedMassFit(compact.Fit):
    def __init__(self, system, rows):
        super().__init__(system, rows)
        self.fixed = None
        self.mass = None

    def decode(self, v, grad=True):
        B, z, w, ds = super().decode(v, grad)
        if self.fixed is not None:
            w[self.fixed] = self.mass
        return B, z, w, ds

    def fade_step(self, v, index, mass, deadline, max_iters=80):
        self.fixed = index
        self.mass = mass
        active = np.ones(len(v), dtype=bool)
        active[index] = False
        v = v.copy()
        r, J = self.eval(v)
        mu = 1e-6
        for it in range(max_iters):
            if time.monotonic() >= deadline:
                break
            if np.max(abs(r)) < 1e-13:
                return v, np.linalg.norm(r)
            Ja = J[:, active]
            scale = 1 / np.maximum(np.linalg.norm(Ja, axis=0), .005)
            A = Ja * scale
            G = A @ A.T
            diag = np.maximum(np.diag(G), 1e-8)
            norm = np.linalg.norm(r)
            success = False
            for _ in range(8):
                H = G.copy()
                H.flat[::len(H) + 1] += mu * diag
                try:
                    step = scale * (A.T @ cho_solve(cho_factor(H, check_finite=False), -r,
                                                    check_finite=False))
                except np.linalg.LinAlgError:
                    mu *= 10
                    continue
                step *= min(1., 2. / max(1e-30, np.max(abs(step))))
                for t in (1., .5, .25, .125):
                    vv = v.copy()
                    vv[active] += t * step
                    if np.max(abs(vv)) > 24:
                        continue
                    rr = self.eval(vv, False)
                    if np.linalg.norm(rr) < norm:
                        v = vv
                        r, J = self.eval(v)
                        mu = max(1e-14, mu * .25)
                        success = True
                        break
                if success:
                    break
                mu *= 10
            if not success:
                break
        return (v if np.max(abs(r)) < 1e-13 else None), np.linalg.norm(r)


def candidate(system, rows, end, tries, seconds):
    f = FixedMassFit(system, rows)
    workspace = compact.workspace_bytes(system, rows, len(f.v))
    if workspace > workspace_budget_bytes() or len(f.v) <= system.K:
        print("No compact free-direction workspace for mass fading.", flush=True)
        return None
    r, J = f.eval(f.v)
    if np.max(abs(r)) >= 1e-11:
        print("Start reconstruction requires a compact refit.", flush=True)
        v = f.solve(f.v, min(end, time.monotonic()+max(2, seconds/tries)))
        if v is None:
            return None
        f.v = v
        r, J = f.eval(v)
    # Large relative orbit-mass null-space leverage identifies orbits that
    # initially admit significant mass variation while keeping all moments.
    _, singular, V = np.linalg.svd(J, full_matrices=True)
    null = V[len(singular):]
    leverage = np.sum(null[:, :len(rows)]**2, axis=0)
    order = np.argsort(-leverage)
    old = compact.count(rows)
    for index in order[:tries]:
        if time.monotonic() >= end:
            break
        limit = min(end, time.monotonic()+max(2, seconds/tries))
        start = np.exp(f.v[index])
        print(f"Fade orbit {index}, starting mass={start:.5g}, leverage={leverage[index]:.5g}",
              flush=True)
        v = f.v.copy()
        fraction = 1.
        step = .08
        while fraction > 0 and time.monotonic() < limit:
            next_fraction = max(0., fraction-step)
            sol, residual = f.fade_step(v, index, start*next_fraction, limit)
            if sol is not None:
                v = sol
                fraction = next_fraction
                step = min(.3, step*1.6)
                print(f"  fraction {fraction:.5g}, residual {residual:.3g}", flush=True)
            else:
                step *= .5
                print(f"  retry {next_fraction:.5g}, residual {residual:.3g}", flush=True)
                if step < .002:
                    break
        if fraction == 0:
            B, z, w, _ = f.decode(v)
            trial = np.delete(np.c_[B,z,w], index, axis=0)
            X, W = orthogonal.expand(trial)
            if len(W) >= old or W.min() <= 0 or atlas.margin("prism",X) <= 0:
                continue
            if cKDTree(X).query(X,k=2)[0][:,1].min() < 1e-6:
                continue
            if atlas.rule_symmetry_key(dict(domain="prism",nodes=X,weights=W)) != "full":
                continue
            residual = atlas.moment_residual("prism",system.n,X,W)
            print("Independent monomial residual", residual, flush=True)
            if residual < 3e-14:
                return trial
        f.fixed = None
        f.mass = None
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-rule", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=240)
    parser.add_argument("--tries", type=int, default=12,
                        help="maximum completed fades; up to six orbit trials per fade")
    parser.add_argument("--family", choices=("minimal_pointcount_for_degree_n_PI",
                                            "minimal_fully_symmetric"),
                        default="minimal_pointcount_for_degree_n_PI")
    parser.add_argument("--source-label", help="replay path for a driver scratch candidate")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    src = load_rule(args.from_rule)
    if (src.get("domain"),src.get("quality"),src.get("symmetry")) != ("prism","PI","full"):
        parser.error("strictly interior fully symmetric PI prism source required")
    if min(args.degree,args.seconds,args.tries)<=0 or src["degree"]<args.degree:
        parser.error("positive budgets and sufficient source degree required")
    rows = orthogonal.orbits(src["nodes"],src["weights"])
    if compact.count(rows) != len(src["weights"]):
        parser.error("source orbit reconstruction changed point count")
    if min(rows[:,:3].min(),1-rows[:,3].max(),rows[:,4].min())<=0:
        parser.error("source must be strictly interior and positive")
    system = compact.CompactSystem(args.degree)
    end = time.monotonic()+args.seconds
    args.out.mkdir(exist_ok=True,parents=True)
    best = compact.count(rows)
    limit = args.tries
    successes = 0
    while time.monotonic() < end and successes < limit:
        trial = candidate(system,rows,end,min(6,limit),args.seconds)
        if trial is None:
            break
        X,W = orthogonal.expand(trial)
        n = len(W)
        if n>=best:
            break
        tag = {"minimal_pointcount_for_degree_n_PI": "MPC",
               "minimal_fully_symmetric": "MSYM"}[args.family]
        rid=f"CA-W3-{args.degree:02d}-{n}-PI-{tag}"
        replay_path = args.source_label or str(args.from_rule)
        cmd=shlex.join(["python","code/prism_compact_fade.py","--from-rule",replay_path,
                        "--family",args.family,"--degree",str(args.degree),
                        "--seconds",str(args.seconds),"--tries",str(args.tries),"--out","results"])
        prior=src.get("reproduce",{})
        rule=dict(id=rid,domain="prism",dimension=3,degree=args.degree,points=n,quality="PI",
                  family=args.family,symmetry="full",origin="found",
                  status="proposed",author="Cubature Atlas numerical search",
                  method=f"Compact smooth orbit-mass fading from {src['id']}, "
                         "reoptimizing all invariant coordinates with fixed fading mass. "+src.get("method",""),
                  reproduce=dict(script="code/prism_compact_fade.py",seed=prior.get("seed"),
                                 command=" && ".join(filter(None,[prior.get("command"),cmd]))),
                  nodes=X.tolist(),weights=W.tolist())
        if src.get("source"):
            rule["source"]=src["source"]
        path=args.out/(rid+".json")
        tmp=path.with_suffix(".tmp")
        write_rule(tmp,rule)
        tmp.replace(path)
        print("Accepted",rid,flush=True)
        rows=trial
        best=n
        successes+=1
    print(f"Best count {best} after {successes} fades.",flush=True)


if __name__=="__main__":
    main()
