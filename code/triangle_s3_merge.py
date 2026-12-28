"""Full S3 triangle cubature reduction by actual orbit coalescence.

Two orbits can sometimes be replaced by one orbit with combined mass at
the mass-weighted representative barycentric coordinates. This is different
from deleting an orbit and spreading its mass over all remaining nodes.
Candidates include centroid-plus-median or centroid-plus-generic mergers,
median-plus-median, median-plus-generic and generic-plus-generic mergers.
The degree may be lower than that of the start, but the start and every
accepted reduction satisfy every target-degree moment. All source rules
remain unchanged.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "rules").is_dir():
    ROOT = ROOT / "literature-gap-audit"
sys.path.insert(0, str(ROOT / "code"))
from rule_io import unpack_rule, dumps_rule
import cubature_generic as cg
import minimal_sym_elim as M


def bary(orbit):
    """Sort barycentric coordinates: every orbit uses the same canonical wedge."""
    x = orbit.representative_point()
    return np.sort(np.r_[1 - x.sum(), x])


def clone(orbit):
    return M.clone_orbits_with_params([orbit], cg.pack_orbit_parameters([orbit]))[0]


def create(group, l, mass, size):
    """Construct an orbit of a specified size with a positive total mass."""
    l = np.asarray(l)
    if size == 1:
        l = np.full(3, 1 / 3)
    elif size == 3:
        # Project onto the nearer of the two median branches.
        j = int(np.argmin(np.diff(l)))
        a = (l[j] + l[j+1]) / 2
        l = np.array([a, a, 1 - 2*a])
    if np.min(l) <= 0:
        return None
    o = cg._initialize_simplex_orbits_from_points([l[1:]], group)[0]
    if o.size != size:
        return None
    o.weight_sqrt = np.sqrt(mass / size)
    return o


def candidate_pairs(orbits, group, basis, degree, target, rng, width):
    """Enumerate local mergers with enough parameters for the invariant system."""
    L = np.array([bary(o) for o in orbits])
    masses = np.array([o.size * o.weight_sqrt**2 for o in orbits])
    D = squareform(pdist(np.sqrt(np.maximum(L, 0))))
    np.fill_diagonal(D, np.inf)
    # A polynomial divisible by the squared discriminant vanishes on the
    # medians, so require enough generic-orbit parameters for those moments too.
    offeq = sum(
        1 for a in range((degree-6)//2 + 1)
        for b in range((degree-6)//3 + 1) if 2*a+3*b <= degree-6
    ) if degree >= 6 else 0
    N = M.total_points(orbits)
    pairs = set()
    for i in range(len(orbits)):
        for j in np.argsort(D[i])[:width]:
            pairs.add(tuple(sorted((i, int(j)))))
    # Every center merge is cheap; don't limit to a geometric neighbor.
    for i, o in enumerate(orbits):
        if o.size == 1:
            for j in np.argsort(D[i])[:max(12, width)]:
                pairs.add(tuple(sorted((i, int(j)))))
    ranked = []
    for i, j in sorted(pairs):
        s1, s2 = orbits[i].size, orbits[j].size
        mass = masses[i] + masses[j]
        p = (masses[i]*L[i] + masses[j]*L[j]) / mass
        for size in (6, 3, 1):
            save = s1+s2-size
            if save <= 0:
                continue
            # Keep or expand the natural orbit dimensionality only if warranted
            # by the geometry of the pair. Avoid unrealistic centroid mergers.
            if size > max(s1, s2):
                continue
            if size == 1 and np.linalg.norm(p - 1/3) > .12:
                continue
            if size == 3 and np.min(np.diff(p)) > .10:
                continue
            new = create(group, p, mass, size)
            if new is None:
                continue
            os = [clone(o) for k,o in enumerate(orbits) if k not in (i,j)] + [new]
            if M.total_unknowns(os) < basis.num_basis:
                continue
            if sum(o.size == 6 for o in os)*3 < offeq:
                continue
            if sum(o.size == 1 for o in os) > 1:
                continue
            P = cg.pack_orbit_parameters(os)
            R = cg.evaluate_moment_residual(basis, os, P)
            norm = np.linalg.norm(R)
            x, w = cg.expand_orbits_to_nodes(os, group)
            if len(x) != N-save or pdist(x).min() < 1e-8:
                continue
            # Smaller actual residual first, adjusted for the amount of reduction.
            merit = float(norm / np.sqrt(save))
            ranked.append((merit, float(norm), i, j, size, save, os, P))
    ranked.sort(key=lambda t: t[0])
    return ranked


def run(args):
    source = Path(args.source)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    data = unpack_rule(json.loads(source.read_text()))
    if data["domain"] != "triangle" or data["quality"] != "PI":
        raise ValueError("expected a positive triangle rule")
    q = args.degree or data["degree"]
    if q > data["degree"]:
        raise ValueError("start degree must be at least target degree")
    group, B = M.build_basis_and_group("triangle", q)
    os = M.cluster_weighted_orbits(np.asarray(data["nodes"]),
                                  2*np.asarray(data["weights"]), group)
    P = cg.pack_orbit_parameters(os)
    R = cg.evaluate_moment_residual(B, os, P)
    print("SOURCE", q, M.total_points(os), M.total_unknowns(os),
          B.num_basis, np.linalg.norm(R), flush=True)
    if np.linalg.norm(R) > 1e-10:
        raise ValueError("source is not moment-exact at target degree")
    rng = np.random.default_rng(args.seed)
    end = time.time() + args.seconds
    history = []
    best = None
    while time.time() < end and M.total_points(os) > args.target:
        ranked = candidate_pairs(os, group, B, q, args.target, rng, args.width)
        print("ranked", len(ranked), "top",
              [(t[1],t[2],t[3],t[4],M.total_points(t[6])) for t in ranked[:5]], flush=True)
        changed = False
        for rank, (_, norm, i, j, size, save, trial, P0) in enumerate(ranked[:args.tries]):
            if time.time() >= end:
                break
            ok, res, bd, P1 = M.solve_candidate_orbits(
                B, trial, P0, q, max_steps=args.steps, pull_margin=1e-6,
                check_stratum=False
            )
            print("trial", rank, i, j, "size",size, "save",save,
                  "initial",norm,"r",res,"margin",bd,"ok",ok,flush=True)
            if not ok and res < 1e-5 and bd > 1e-8:
                # Restore the pure moment equations from a close interior
                # candidate before rejecting it. This is a solver retry,
                # not a relaxation of the verification tolerance.
                fit = least_squares(
                    lambda x:cg.evaluate_moment_residual(B,trial,x), P1,
                    jac=lambda x:cg.evaluate_residual_and_jacobian(B,trial,x)[1],
                    method="lm" if len(P1)<=B.num_basis else "trf",
                    ftol=1e-14,gtol=1e-14,xtol=1e-14,max_nfev=700,x_scale="jac"
                )
                P1=fit.x
                res=float(np.linalg.norm(fit.fun))
                bd=float(B.base_basis.boundary_distance(cg.decode_orbit_representatives(trial,P1)[0]))
                if res<1e-10 and bd>1e-8:
                    res,P1=cg.polish_minimum_norm_gauss_newton(B,trial,P1,max_steps=12,require_interior=True)
                    bd=float(B.base_basis.boundary_distance(cg.decode_orbit_representatives(trial,P1)[0]))
                ok=res<1e-12 and bd>1e-8
                print("  pure polish",res,bd,ok,flush=True)
            if not ok:
                continue
            good, new, Pn, metrics = M.cleanup_and_verify(
                "triangle", q, B, group, trial, P1, 1e-6
            )
            if good and metrics["points"] < M.total_points(os):
                old = M.total_points(os)
                os = new
                P = Pn
                history.append((i,j,size,old,metrics["points"]))
                changed = True
                best = metrics
                print("ACCEPT", old, "->", metrics["points"], "R",res,flush=True)
                intermediate=out/"intermediate"
                intermediate.mkdir(exist_ok=True)
                replay=f"python code/triangle_s3_merge.py --source {source} --degree {q} --target {metrics['points']} --out triangle_s3_merge"
                d=M.build_rule_dict(data,"triangle",q,"minimal_fully_symmetric","MSYM",
                    "OpenAI Codex (AI-assisted)",metrics,[("drop",)],args.seed,replay)
                d["method"]=f"Full S3 orbit mass-centroid mergers from {data['id']}, history {history}; geodesic LM and positive-interior polish. "+data.get("method","")
                d["reproduce"]["script"]="code/triangle_s3_merge.py"
                (intermediate/(d["id"]+".json")).write_text(dumps_rule(d))
                break
        if not changed:
            break
    if best is not None and best["points"] <= args.target:
        relsource=source.resolve()
        try:
            relsource=relsource.relative_to(ROOT.resolve())
        except ValueError:
            pass
        command=(f"python code/triangle_s3_merge.py --source {relsource} "
                 f"--degree {q} --target {args.target} --out triangle_s3_merge "
                 f"--seed {args.seed} --tries {args.tries} --steps {args.steps} "
                 f"--seconds {args.seconds} --width {args.width}")
        d=M.build_rule_dict(data,"triangle",q,"minimal_fully_symmetric","MSYM",
                            "OpenAI Codex (AI-assisted)",best,[("drop",)],args.seed,command)
        d["method"]=(
            f"Full S3 orbit mass-centroid mergers from {data['id']} "
            f"({data['points']} -> {best['points']} nodes), at target degree {q}. "
            f"Accepted merges {history}; geodesic-accelerated Levenberg-Marquardt "
            "and positive-interior polishing. " + data.get("method",""))
        d["reproduce"]["script"]="code/triangle_s3_merge.py"
        path=out/(d["id"]+".json")
        path.write_text(dumps_rule(d))
        print("SOLUTION",path,flush=True)
    else:
        print("END",M.total_points(os),"no record",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--degree", type=int)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--seconds", type=float, default=100)
    parser.add_argument("--width", type=int, default=6)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--tries", type=int, default=24)
    args=parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
