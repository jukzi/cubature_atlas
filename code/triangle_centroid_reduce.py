"""Remove the center from a full-S3 triangle rule and restore its moments.

The center contributes one point and one unknown. If the starting rule has
one surplus unknown (or more), deletion may leave a square or underdetermined
invariant system. Distribute its mass to a few nearby orbits before solving.
Test several genuinely different distributions instead of always attempting
a single Jacobian-nullspace deletion. The original source is unchanged.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "rules").is_dir():
    ROOT = ROOT / "literature-gap-audit"
sys.path.insert(0, str(ROOT / "code"))
from rule_io import unpack_rule, dumps_rule
import cubature_generic as cg
import minimal_sym_elim as M


def reduce_center(source, out, seed=721, seconds=100, tries=20):
    """Run center deletion candidates and return the first validated reduction."""
    source = Path(source)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = unpack_rule(json.loads(source.read_text()))
    if data["domain"] != "triangle" or data["quality"] != "PI":
        raise ValueError("expected a positive-interior triangle rule")
    q = data["degree"]
    group, basis = M.build_basis_and_group("triangle", q)
    originals = M.cluster_weighted_orbits(
        np.asarray(data["nodes"]), 2 * np.asarray(data["weights"]), group
    )
    centers = [i for i, o in enumerate(originals) if o.size == 1]
    if len(centers) != 1:
        print("expected exactly one centroid; no reduction", flush=True)
        return None
    center = originals[centers[0]].weight_sqrt**2
    original = [o for o in originals if o.size > 1]
    if M.total_unknowns(original) < basis.num_basis:
        print("insufficient invariant unknowns after removal", flush=True)
        return None
    rng = np.random.default_rng(seed)
    candidates = [(3, "uniform"), (1, "uniform"), (2, "uniform"), (4, "uniform"), (6, "uniform")]
    candidates.extend((k, mode) for k in (2, 3, 4, 6, 8) for mode in ("distance", "mass", "random"))
    deadline = time.time() + seconds
    dists = np.array([np.linalg.norm(o.representative_point() - 1 / 3) for o in original])
    order = np.argsort(dists, kind="stable")
    for run, (count, mode) in enumerate(candidates[:tries]):
        if time.time() >= deadline:
            break
        orbits = M.clone_orbits_with_params(original, cg.pack_orbit_parameters(original))
        ids = order[:count]
        if mode == "uniform":
            fractions = np.ones(len(ids))
        elif mode == "distance":
            fractions = 1 / np.maximum(dists[ids], 1e-8)**2
        elif mode == "mass":
            fractions = np.array([orbits[i].size * orbits[i].weight_sqrt**2 for i in ids])
        else:
            fractions = rng.dirichlet(np.ones(len(ids)))
        fractions /= fractions.sum()
        for i, f in zip(ids, fractions):
            o = orbits[i]
            o.weight_sqrt = np.sqrt(o.weight_sqrt**2 + center * f / o.size)
        pars = cg.pack_orbit_parameters(orbits)
        ok, residual, margin, pars = M.solve_candidate_orbits(
            basis, orbits, pars, q, max_steps=260, pull_margin=1e-6,
            check_stratum=False
        )
        print(f"q={q} run={run} neighbors={count} mode={mode} residual={residual:.8e} margin={margin:.8e} ok={ok}", flush=True)
        if not ok:
            continue
        valid, _, _, metrics = M.cleanup_and_verify(
            "triangle", q, basis, group, orbits, pars, 1e-6
        )
        if not valid or metrics["points"] >= data["points"]:
            continue
        relsource = source.resolve()
        try:
            relsource = relsource.relative_to(ROOT.resolve())
        except ValueError:
            pass
        command = f"python code/triangle_centroid_reduce.py --source {relsource} --out triangle_center_reduction --seed {seed} --tries {tries} --seconds {seconds}"
        d = M.build_rule_dict(
            data, "triangle", q, "minimal_fully_symmetric", "MSYM",
            "OpenAI Codex (AI-assisted)", metrics, [("drop",)], seed, command
        )
        d["method"] = (
            f"Full S3 centroid orbit deletion from {data['id']} "
            f"({data['points']} -> {metrics['points']} nodes), centroid mass "
            f"redistributed among the {count} nearest surviving orbits ({mode}); "
            "analytic geodesic Levenberg-Marquardt, positive-interior polish "
            "and unchanged numerical checks. " + data.get("method", "")
        )
        d["reproduce"]["script"] = "code/triangle_centroid_reduce.py"
        path = out / (d["id"] + ".json")
        path.write_text(dumps_rule(d))
        print("SOLUTION", path, flush=True)
        return path
    return None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=721)
    parser.add_argument("--seconds", type=float, default=100)
    parser.add_argument("--tries", type=int, default=20)
    a = parser.parse_args()
    reduce_center(a.source, a.out, a.seed, a.seconds, a.tries)

if __name__ == "__main__":
    main()
