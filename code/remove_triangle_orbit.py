"""Remove one orbit at a specified degree, ordered by linearized elimination cost."""
import argparse
import json
from rule_io import dumps_rule
import subprocess
import sys
from pathlib import Path

import numpy as np
import simplex_cubature as sc
from triangle_orbit_elim import load_atlas, split_orbits, to_atlas


def run(path, degree, attempts):
    nodes, weights, meta = load_atlas(path)
    if meta["quality"] != "PI" or meta["domain"] != "triangle" or not 1 <= degree <= meta["degree"]:
        raise ValueError("Expected a PI triangle rule covering the requested degree")
    if attempts < 1:
        raise ValueError("At least one removal attempt is required")
    group = {"full": "S", "chiral": "A"}[meta["symmetry"]]
    rule = split_orbits(nodes, weights, group)
    basis = sc.InvariantBasis(2, degree, group, sc.PKDBasis(2, degree))
    moves = [m for m in sc.candidate_moves(rule) if m[0] == "remove"]
    costs, savings = sc.score_moves(basis, rule, moves)
    for index in np.argsort(costs / savings)[:attempts]:
        reduced = sc.apply_move_exact(rule, moves[index])
        ok, refined, residual = sc.solve_lm(basis, reduced, maxit=120)
        print(degree, moves[index], residual, flush=True)
        if ok:
            xy, w = to_atlas(refined)
            family = "minimal_pointcount_for_degree_n_PI"
            name = f"CA-T2-{degree}-{len(w)}-PI-MPC"
            result = dict(id=name, family=family, domain="triangle", dimension=2,
                          degree=degree, points=len(w), quality="PI", symmetry=meta["symmetry"],
                          origin="found", author="OpenAI Codex (AI-assisted)", status="proven",
                          method="One orbit removed in order of linearized cost; symmetric moment refinement",
                          reproduce=dict(script="code/remove_triangle_orbit.py", seed=0,
                                         command=f"OPENBLAS_NUM_THREADS=1 python code/remove_triangle_orbit.py {path} {degree} {attempts}"),
                          nodes=np.asarray(xy).tolist(), weights=np.asarray(w).tolist())
            target = Path("rules") / family / "triangle" / (name + ".json")
            target.write_text(dumps_rule(result).rstrip("\n") + "\n")
            subprocess.run([sys.executable, "tools/verify_rigorous.py", "--strict", "--save", str(target)], check=True)
            return
    raise SystemExit("No converged candidate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("degree", type=int)
    parser.add_argument("attempts", type=int)
    args = parser.parse_args()
    run(args.source, args.degree, args.attempts)
