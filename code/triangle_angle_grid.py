"""Generate positive interior triangle rules from a normalized barycentric angle grid."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
import tri_search as solver


def generate(degree, count, folder):
    frequency = degree // 2 + 2
    rows = frequency - 2
    angles = np.array([np.array([i, j, rows-i-j]) + 2/3
                       for i in range(rows+1) for j in range(rows-i+1)]) / frequency
    pool = np.random.default_rng(degree).dirichlet(np.ones(3), size=12000)
    pool = pool[pool.min(axis=1) > 0.012]
    if len(angles) > count:
        raise ValueError("The grid has more nodes than requested")
    while len(angles) < count:
        angles = np.vstack([angles, pool[cdist(pool, angles).min(axis=1).argmax()]])
    nodes = []
    for angle in angles:
        scale = brentq(lambda z: sum(np.sin(z * angle)**2) - 1, 0,
                       np.pi / (2 * max(angle)))
        nodes.append(np.sin(scale * angle)**2)
    x, y = np.array(nodes).T[:2]
    v = np.r_[*solver.xy_to_st(x, y), np.full(count, 0.5/count)]
    lower = np.r_[np.full(2*count, 0.0002), np.full(count, 1e-6)]
    upper = np.r_[np.full(2*count, 0.9998), np.full(count, np.inf)]
    for d, steps in [(degree-2, 100), (degree-1, 120), (degree, 220)]:
        v, error = solver.solve(v, d, count, steps)
        print(d, count, error, flush=True)
    v = np.clip(v, lower, upper)
    v, error = solver.lm_bounded(lambda q: solver.residual_and_jac(q, degree, count),
                                 v, lower, upper, 100)
    if not error <= 1e-13:
        raise SystemExit(f"Moment residual {error:.3e} exceeds the search tolerance")
    s, t, weights = solver.unpack(v, count)
    x, y = solver.to_xy(s, t)
    name = f"CA-T2-{degree}-{count}-PI-AG"
    rule = dict(id=name, family="angular_grid", domain="triangle", dimension=2,
                degree=degree, points=count, quality="PI", symmetry="none", origin="found", status="proven", author="OpenAI Codex (AI-generated)",
                method="Normalized barycentric angle grid, farthest point completion and bounded LM",
                reproduce=dict(script="code/triangle_angle_grid.py",seed=degree,
                               command=f"OPENBLAS_NUM_THREADS=1 python code/triangle_angle_grid.py {degree} {count}"),
                nodes=np.column_stack([x,y]).tolist(),weights=weights.tolist())
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + ".json")
    path.write_text(json.dumps(rule, indent=2) + "\n")
    subprocess.run([sys.executable, "tools/verify_rigorous.py", "--strict", "--save", str(path)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    generate(args.degree, args.count, Path("rules/angular_grid/triangle"))
