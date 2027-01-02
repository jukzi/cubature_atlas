"""Find positive embedded companions by removing entire symmetry orbits.

Keep all upper coordinates and weights unchanged. Fit lower orbit masses
using the existing normalized moment basis and sample LP vertices. Every
candidate passes the ordinary embedding and both independent symmetry checks.
A numerical failure is not proof of optimality.
"""
import argparse
from pathlib import Path
import math
import shlex
import sys
import time

import numpy as np
from scipy import linalg, optimize
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import atlas_symmetry as sym
import embedding
import embedded_search as es
from rule_io import load_rule, write_rule
from symmetric_embedding import is_symmetric_embedded


def group_maps(rule):
    """Use the full finite group or an aligned minimal D2 subgroup."""
    maps = sym.symmetry_maps(rule)
    yield maps
    domain = sym.LIKE.get(rule["domain"], rule["domain"])
    if domain not in ("disk", *sym.AXIAL_DOMAINS):
        return
    dim = 2 if domain == "disk" else 3
    half = np.diag([-1., -1.] + ([1.] if dim == 3 else []))
    reflection = next((g for g in maps
                       if np.linalg.det(g[:2, :2]) < 0
                       and (dim == 2 or g[2, 2] > 0)), None)
    if reflection is None or not any(np.allclose(g, half, atol=1e-7) for g in maps):
        return
    small = [np.eye(dim), half, reflection, half @ reflection]
    if dim == 3 and domain != "cone":
        horizontal = np.diag([1., 1., -1.])
        small += [horizontal @ g for g in small]
    if len(small) < len(maps) and all(any(np.allclose(g, h, atol=1e-7) for h in maps)
                                     for g in small):
        yield small


def orbit_indices(rule, maps):
    """Return a partition induced by the actual group and actual coordinates."""
    x = np.asarray(rule["nodes"], dtype=float)
    tree = cKDTree(x)
    n = len(x)
    domain = sym.LIKE.get(rule["domain"], rule["domain"])
    perms = []
    for g in maps:
        if domain in ("disk", *sym.AXIAL_DOMAINS):
            y = x @ g.T
        else:
            y = sym.map_nodes(domain, g, x)
        distance, idx = tree.query(y)
        if distance.max() > 1e-8 or len(set(idx.tolist())) != n:
            raise ValueError("upper symmetry maps do not define reliable node permutations")
        perms.append(idx)
    remaining = set(range(n))
    orbits = []
    while remaining:
        i = min(remaining)
        orbit = sorted({int(p[i]) for p in perms})
        if not orbit or not set(orbit) <= remaining:
            raise ValueError("symmetry maps do not partition nodes")
        remaining.difference_update(orbit)
        orbits.append(np.asarray(orbit, dtype=np.intp))
    return orbits


def lower_degree_witness(domain, degree, nodes, weights):
    """Fast preflight for the strict verifier's raw next-degree criterion.

    The high-degree triangle verifier also accepts a rigorously enclosed
    orthogonal marginal witness. Leave that special case to the existing
    orthonormal numerical check and subsequent strict proof.
    """
    if domain == "triangle" and degree >= 18:
        return True
    defect = es.atlas.moment_residual(domain, degree + 1, nodes, weights)
    return math.isfinite(defect) and defect > es.atlas.RES_TOL


def find_companion(rule, seconds, seed=42, trials=8):
    """Find a smaller fixed-node lower rule with independent positive weights."""
    rule, x, upper = embedding._arrays(rule)
    if rule["degree"] < 3 or rule["quality"] != "PI" or not sym.best_symmetric_rule(
            dict(domain=rule["domain"], nodes=x.tolist(), weights=upper.tolist())):
        return None
    d = rule["degree"] - 2
    n = len(x)
    volume = es.atlas.VOL[rule["domain"]]
    deadline = time.monotonic() + seconds
    rng = np.random.default_rng(seed)
    budget = embedding.memory_budget()
    if budget is None:
        return None
    try:
        basis = embedding._matrix(rule["domain"], d, x, budget, None)
        target = embedding._targets(basis, upper / volume)
    except (ValueError, ArithmeticError, MemoryError, embedding.Unavailable):
        return None
    best = None
    for maps in group_maps(rule):
        if time.monotonic() >= deadline:
            break
        try:
            orbits = orbit_indices(rule, maps)
        except ValueError:
            continue
        a = np.column_stack([basis[:, ix].mean(axis=1) for ix in orbits])
        sizes = np.asarray([len(ix) for ix in orbits])
        _, r, pivot = linalg.qr(a.T, mode="economic", pivoting=True, check_finite=False)
        diagonal = np.abs(np.diag(r))
        if not len(diagonal) or diagonal[0] <= 0:
            continue
        rank = int(np.count_nonzero(diagonal > max(a.shape)*np.finfo(float).eps*diagonal[0]))
        if rank == len(orbits):
            continue
        active = pivot[:rank]
        for trial in range(trials):
            left = deadline - time.monotonic()
            if left <= 0:
                break
            c = rng.normal(size=len(orbits)) * np.sqrt(sizes)
            res = optimize.linprog(c, A_eq=a[active, :], b_eq=target[active],
                                   bounds=(0., None), method="highs",
                                   options={"time_limit": left,
                                            "dual_feasibility_tolerance": 1e-9,
                                            "primal_feasibility_tolerance": 1e-9})
            if not res.success:
                continue
            support = np.flatnonzero(res.x > 1e-13)
            if not len(support) or sizes[support].sum() >= n:
                continue
            mass, _, _, _ = linalg.lstsq(a[:, support], target, lapack_driver="gelsy")
            if not np.all(np.isfinite(mass)) or mass.min() <= 0:
                continue
            if np.max(np.abs(a[:, support] @ mass - target)) > es.atlas.RES_TOL:
                continue
            ix = np.concatenate([orbits[j] for j in support])
            w = np.concatenate([np.full(len(orbits[j]), volume*m/len(orbits[j]))
                                for j, m in zip(support, mass)])
            order = np.argsort(ix)
            info = dict(degree=d, points=len(ix), status="found", quality="PI",
                        weights=[[int(ix[i]), float(w[i])] for i in order])
            candidate = dict(rule, embedding=info)
            if embedding.validate(candidate) or not is_symmetric_embedded(candidate):
                continue
            if not lower_degree_witness(rule["domain"], d, x[ix], w):
                continue
            if best is None or info["points"] < best["points"]:
                best = info
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=es.DOMAINS, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tries", type=int, default=8)
    parser.add_argument("--estimate", type=int)
    parser.add_argument("--max-evaluations", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--from-rule", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from embedded_economy import working_limit
    limit = working_limit(ROOT/"rules", args.domain, args.degree, symmetric=True)
    cap = args.max_evaluations
    if limit is not None:
        cap = min(cap, limit[0]) if cap is not None else limit[0]
    end = time.monotonic() + args.seconds
    if args.from_rule:
        paths = [args.from_rule]
    else:
        from rule_paths import domain_rule_files
        paths = sorted(domain_rule_files(ROOT/"rules", args.domain,
                                        f"CA-*-{args.degree:02d}-*-PI-*.json"),
                       key=lambda p: (int(p.stem.split("-")[3]), str(p)))
    best = None
    cmd = "python code/embedded_symmetric_search.py " + shlex.join(sys.argv[1:])
    # Preserve complete physical symmetry orbits while jointly reducing
    # the independently proved high/low union. Fixed-node LP remains a
    # fallback for a domain where this nonlinear warm fit stalls.
    if not args.from_rule:
        from embedded_union_warm import search_catalog
        def save_union(result,source):
            nonlocal best
            key=es.pair_cost(result)
            if best is not None and key>=best:
                return
            rec=es.candidate_record(args.domain,args.degree,result,source,cmd,args.seed)
            rec["family"]="symmetric_embedded"
            rec["id"]=rec["id"].replace("-EMB","-SEMB")
            rec["reproduce"]["script"]="code/embedded_symmetric_search.py"
            write_rule(args.out/(rec["id"]+".json"),rec)
            best=key
            print("FOUND",rec["id"],"K/U",key[1],key[0],flush=True)
        search_catalog(ROOT/"rules",args.domain,args.degree,max(0.,end-time.monotonic())*.55,
                       args.seed,cap,symmetric=True,on_result=save_union)
    for path in paths:
        left = end-time.monotonic()
        if left <= 0:
            break
        up = load_rule(path)
        if up["domain"] != args.domain or up["degree"] != args.degree:
            continue
        if cap is not None and up["points"] > cap:
            continue
        if best and up["points"] > best[0]:
            break
        info = find_companion(up, left, args.seed, args.tries)
        if info is None:
            continue
        key = up["points"], info["points"]
        if best is not None and key >= best:
            continue
        best = key
        i, v = zip(*info["weights"])
        indices = list(i)
        selected = set(indices)
        order = indices + [j for j in range(up["points"]) if j not in selected]
        x = np.asarray(up["nodes"])[order]
        w = np.asarray(up["weights"])[order]
        result = es.pair_result(x, w, np.asarray(v), len(indices))
        rec = es.candidate_record(args.domain, args.degree, result, (path, up), cmd, args.seed)
        rec["family"] = "symmetric_embedded"
        rec["id"] = rec["id"].replace("-EMB", "-SEMB")
        rec["method"] = "Fixed upper nodes; positive lower weights on complete symmetry orbits. " + rec["method"]
        rec["reproduce"]["script"] = "code/embedded_symmetric_search.py"
        write_rule(args.out/(rec["id"]+".json"), rec)
        print("FOUND", rec["id"], "K/U", info["points"], up["points"], flush=True)
    if best is None:
        print("No smaller symmetric fixed-node companion found.")


if __name__ == "__main__":
    main()
