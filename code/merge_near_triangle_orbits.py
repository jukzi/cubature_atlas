"""Merge the closest two distinct three-point orbits in normalized barycentric angles."""
import argparse
import json
from rule_io import dumps_rule
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

import simplex_cubature as sc
from triangle_orbit_elim import load_atlas, split_orbits, to_atlas


def merge(source):
    nodes, weights, meta = load_atlas(source)
    if meta["domain"] != "triangle" or meta.get("symmetry") != "full":
        raise ValueError("Expected a fully symmetric triangle rule")
    degree = meta["degree"]
    rule = split_orbits(nodes, weights, "S")
    indices = [i for i, pattern in enumerate(rule.mults) if pattern == (2, 1)]
    if len(indices) < 2:
        raise ValueError("At least two median orbits are required")
    shapes = np.array([rule.s[i] ** 2 for i in indices])
    bary = shapes[:, [0, 0, 1]]
    angles = np.arcsin(np.sqrt(bary))
    distances = squareform(pdist(angles / angles.sum(axis=1, keepdims=True)))
    np.fill_diagonal(distances, np.inf)
    a, b = np.unravel_index(distances.argmin(), distances.shape)
    i, j = indices[a], indices[b]
    masses = rule.v[[i, j]] ** 2
    rule.s[i] = np.sqrt(np.average(shapes[[a, b]], axis=0, weights=masses))
    rule.v[i] = np.sqrt(sum(masses))
    del rule.mults[j], rule.s[j]
    rule.v = np.delete(rule.v, j)
    rule.normalise()
    basis = sc.InvariantBasis(2, degree, "S", sc.PKDBasis(2, degree))
    ok, rule, residual = sc.solve_lm(basis, rule, maxit=180)
    print(degree, rule.npoints(), residual, flush=True)
    if not ok:
        raise SystemExit("Moment refinement failed")
    xy, w = to_atlas(rule)
    count = len(w)
    name = f"CA-T2-{degree}-{count}-PI-MPC"
    result = dict(id=name, family="minimal_pointcount_for_degree_n_PI", domain="triangle",
                  dimension=2, degree=degree, points=count, quality="PI", symmetry="full",
                  origin="found", author="OpenAI Codex (AI-assisted)", status="proven",
                  method="Weight-averaged merge of nearest median orbits in angular coordinates, followed by symmetric moment refinement",
                  reproduce=dict(script="code/merge_near_triangle_orbits.py", seed=0,
                                 command=f"OPENBLAS_NUM_THREADS=1 python code/merge_near_triangle_orbits.py {source}"),
                  nodes=np.asarray(xy).tolist(), weights=np.asarray(w).tolist())
    out = Path("rules") / result["family"] / "triangle" / (name + ".json")
    out.write_text(dumps_rule(result).rstrip("\n") + "\n")
    subprocess.run([sys.executable, "tools/verify_rigorous.py", "--strict", "--save", str(out)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    merge(parser.parse_args().source)
