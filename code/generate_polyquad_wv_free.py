"""Generate proposed minimal-point PI rules with unrestricted compiled LM.

The GPL numerical solver runs as a standalone subprocess. This Atlas
adapter creates seeded starts, maps reference coordinates, verifies
numerical PI quality and records exact compact replay.
"""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOLVER = ROOT / "code" / "polyquad_wv_free.py"
FAMILY = "minimal_pointcount_for_degree_n_PI"
sys.path.insert(0, str(ROOT / "tools"))
from build_atlas import moment_residual
from rule_io import with_symmetry, write_rule

DOMAINS = {
    "triangle": ("tri", "T2", 2, 4),
    "square": ("quad", "C2", 2, 1),
    "tetra": ("tet", "T3", 3, 8),
    "cube": ("hex", "C3", 3, 1),
    "pyramid": ("pyr", "P3", 3, 2),
}


def parent_data(parent):
    dim = parent["dimension"]
    rows = np.asarray(parent["nodes"], dtype=float)
    points = rows[:, :dim]
    weights = np.asarray(
        parent.get("weights", rows[:, dim] if rows.shape[1] > dim else None),
        dtype=float,
    )
    if (
        weights.shape != (len(points),)
        or not np.isfinite(points).all()
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Invalid parent rule coordinates or weights")
    return points, weights


def to_reference(domain, points):
    x = np.array(points, copy=True)
    if domain in ("triangle", "tetra"):
        x = 2 * x - 1
    elif domain == "pyramid":
        x[:, 2] = 2 * x[:, 2] - 1
    return x


def from_reference(domain, points, weights):
    x = np.array(points, dtype=float, copy=True)
    w = np.asarray(weights, dtype=float) / DOMAINS[domain][3]
    if domain in ("triangle", "tetra"):
        x = (x + 1) / 2
        margin = min(np.min(x), np.min(1 - x.sum(axis=1)))
    elif domain == "pyramid":
        x[:, 2] = (x[:, 2] + 1) / 2
        margin = min(
            np.min(x[:, 2]), np.min(1 - x[:, 2] - np.max(np.abs(x[:, :2]), axis=1))
        )
    else:
        margin = np.min(1 - np.abs(x))
    return x, w, float(margin)


def random_start(domain, n, rng):
    dim = DOMAINS[domain][2]
    if domain in ("triangle", "tetra"):
        # Uniform simplex, slightly contracted towards the centroid.
        bary = rng.dirichlet(np.ones(dim + 1), size=n)
        return 2 * (0.99 * bary[:, 1:] + 0.01 / (dim + 1)) - 1
    if domain == "pyramid":
        t = rng.uniform(0.001, 0.999, size=n) ** (1 / 3)
        return np.column_stack(
            (rng.uniform(-0.99, 0.99, size=(n, 2)) * t[:, None], 1 - 2 * t)
        )
    return rng.uniform(-0.99, 0.99, size=(n, dim))


def create_starts(domain, degree, points, parent, seed, tries, rank, jitter):
    for i in range(tries):
        attempt_seed = seed + i
        rng = np.random.default_rng(attempt_seed)
        if parent is None:
            x = random_start(domain, points, rng)
            selected_rank = None
        else:
            p, w = parent_data(parent)
            if (
                parent["domain"] != domain
                or parent["degree"] < degree
                or len(p) < points
            ):
                raise ValueError(
                    "Parent must cover the target domain, degree and point count"
                )
            if parent.get("origin") == "literature":
                raise ValueError("Choose an Atlas-found parent, not a literature rule")
            drop = len(p) - points
            if not 0 <= rank < len(p):
                raise ValueError("Invalid removal rank")
            selected_rank = (rank + i) % len(p)
            indices = np.argsort(w, kind="stable")[
                (selected_rank + np.arange(drop)) % len(p)
            ]
            x = to_reference(domain, np.delete(p, indices, axis=0))
            x += rng.normal(0, jitter, x.shape)
        yield {"points": x.tolist(), "seed": attempt_seed, "rank": selected_rank}


def run_solver(
    domain,
    degree,
    starts,
    budget,
    target,
    margin,
    weight_floor,
    damping,
    max_matrix_mib,
    replay=False,
    penalty="scalar",
    weight_solver="dense",
    row_block=2048,
):
    command = [
        sys.executable,
        str(SOLVER),
        "--shape",
        DOMAINS[domain][0],
        "--degree",
        str(degree),
        "--budget",
        str(budget),
        "--target",
        str(target),
        "--margin",
        str(margin),
        "--weight-floor",
        str(weight_floor),
        "--damping",
        str(damping),
        "--max-matrix-mib",
        str(max_matrix_mib),
        "--penalty",
        penalty,
    ]
    if replay:
        command.append("--replay")
    command.extend(["--weight-solver", weight_solver, "--row-block", str(row_block)])
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    data = "".join(json.dumps(s, separators=(",", ":")) + "\n" for s in starts)
    result = subprocess.run(
        command, input=data, text=True, capture_output=True, env=env
    )
    if result.returncode:
        raise RuntimeError(
            f"Unrestricted solver exited {result.returncode}: {result.stderr[-2000:]}"
        )
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def chain_replay(previous, replay):
    """Preserve parent shell command, including a possible trailing comment."""
    return previous.rstrip("\n") + "\n[ $? -eq 0 ] && " + replay


def make_rule(
    domain,
    degree,
    points,
    result,
    parent=None,
    jitter=0,
    margin=1e-9,
    weight_floor=1e-11,
):
    if "error" in result or "points" not in result or "weights" not in result:
        raise ValueError(result.get("error", "No solver output"))
    ref = np.asarray(result["points"], dtype=float)
    x, w, measured_margin = from_reference(domain, ref, result["weights"])
    _, code, dim, _ = DOMAINS[domain]
    if (
        x.shape != (points, dim)
        or w.shape != (points,)
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Invalid expanded points or weights")
    if measured_margin <= 0 or np.min(w) <= 0:
        raise ValueError("Not strictly positive-interior")
    if len(np.unique(x, axis=0)) != points:
        raise ValueError("Duplicate nodes")
    residual = moment_residual(domain, degree, x, w)
    if not np.isfinite(residual) or residual > 1e-11:
        raise ValueError(f"Atlas numerical residual {residual:.3g} exceeds 1e-11")
    identifier = f"CA-{code}-{degree:02d}-{points}-PI-MPC"
    penalty = result.get("penalty", "scalar")
    description = (
        "individual weight/coordinate hinge residuals"
        if penalty == "vector"
        else "scalar WV constraint penalties"
    )
    replay_args = [
        "python",
        "code/generate_polyquad_wv_free.py",
        domain,
        str(degree),
        str(points),
        "--seed",
        str(result["seed"]),
        "--penalty",
        penalty,
    ]
    if result.get("weight_solver", "dense") != "dense":
        replay_args += [
            "--weight-solver",
            result["weight_solver"],
            "--row-block",
            str(result["row_block"]),
            "--max-matrix-mib",
            str(result["max_matrix_mib"]),
        ]
    refjson = json.dumps(ref.tolist(), separators=(",", ":"))
    replay_args.append("--replay")
    if len(refjson) > 100000:
        # Keep each shell argument below Linux's single-argument length limit.
        script = f"import sys,runpy;sys.argv={replay_args[1:]!r}+[''.join(sys.argv[1:])];runpy.run_path(sys.argv[0],run_name='__main__')"
        replay = shlex.join(
            ["python", "-c", script]
            + [refjson[k : k + 65000] for k in range(0, len(refjson), 65000)]
        )
    else:
        replay = shlex.join(replay_args + [refjson])
    method = (
        "Unrestricted compiled Witherden–Vincent variable-projection LM with full "
        f"orthonormal basis, analytic node derivatives and {description}."
    )
    if parent is not None:
        drop = parent["points"] - points
        method = (
            f"Unrestricted compiled Witherden–Vincent variable-projection LM with full orthonormal "
            f"basis, analytic node derivatives and {description}, seeded from own {parent['id']} after removing "
            f"{drop} node(s) at weight rank {result.get('rank')}, jitter {jitter:g}. "
            + parent.get("method", "")
        )
        previous = parent.get("reproduce", {}).get("command")
        if previous:
            replay = chain_replay(previous, replay)
    if result.get("weight_solver", "dense") == "tsqr":
        method = "Full-frame row-blocked Householder TSQR weight replay. " + method
    if result.get("weight_solver", "dense") == "orbit":
        method = "Exact signed-permutation cube orbit-constrained full-frame QR weight replay. " + method
    rule = with_symmetry(
        {
            "id": identifier,
            "family": FAMILY,
            "domain": domain,
            "dimension": dim,
            "degree": degree,
            "points": points,
            "quality": "PI",
            "origin": "found",
            "author": "ChatGPT",
            "method": method,
            "reproduce": {
                "script": "code/generate_polyquad_wv_free.py",
                "seed": result["seed"],
                "command": replay,
            },
            "status": "proposed",
            "nodes": x.tolist(),
            "weights": w.tolist(),
        }
    )
    return rule, measured_margin, float(np.sum(w * w))


def existing_score(domain, degree):
    best = None
    for path in (ROOT / "rules" / FAMILY / domain).glob("*.json"):
        rule = json.loads(path.read_text())
        if rule.get("degree") != degree or rule.get("quality") != "PI":
            continue
        _, w = parent_data(rule)
        score = (rule["points"], float(np.sum(w * w)))
        if best is None or score < best:
            best = score
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("degree", type=int)
    parser.add_argument("points", type=int)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--tries", type=int, default=20)
    parser.add_argument("--remove-rank", type=int, default=0)
    parser.add_argument("--jitter", type=float, default=0.0005)
    parser.add_argument("--budget", type=int, default=800)
    parser.add_argument("--target", type=float, default=1e-12)
    parser.add_argument("--margin", type=float, default=1e-9)
    parser.add_argument("--weight-floor", type=float, default=1e-11)
    parser.add_argument("--damping", type=float, default=1e-3)
    parser.add_argument("--max-matrix-mib", type=float, default=1536)
    parser.add_argument("--penalty", choices=("scalar", "vector"), default="scalar")
    parser.add_argument(
        "--replay", help="Exact final reference point coordinates as JSON"
    )
    parser.add_argument("--weight-solver", choices=("dense", "tsqr", "orbit"), default="dense")
    parser.add_argument(
        "--row-block",
        type=int,
        default=2048,
        help="Positive number of basis rows per TSQR replay block",
    )
    parser.add_argument("--out", type=Path, default=Path("free_wv_candidates"))
    args = parser.parse_args()
    if (
        args.degree < 1
        or args.points < 1
        or args.tries < 1
        or args.seed < 0
        or args.jitter < 0
        or args.row_block < 1
        or (args.weight_solver != "dense" and args.replay is None)
        or (args.weight_solver == "orbit" and args.domain != "cube")
    ):
        parser.error("Invalid search options")
    parent = json.loads(args.parent.read_text()) if args.parent else None
    if args.replay is not None:
        starts = [{"points": json.loads(args.replay), "seed": args.seed, "rank": None}]
    else:
        starts = list(
            create_starts(
                args.domain,
                args.degree,
                args.points,
                parent,
                args.seed,
                args.tries,
                args.remove_rank,
                args.jitter,
            )
        )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    results = run_solver(
        args.domain,
        args.degree,
        starts,
        args.budget,
        args.target,
        args.margin,
        args.weight_floor,
        args.damping,
        args.max_matrix_mib,
        args.replay is not None,
        args.penalty,
        args.weight_solver,
        args.row_block,
    )
    # Always retain each attempt and its exact seed/start, even if not PI.
    run_index = 0
    while (out / f"run-{args.seed}-{run_index}").exists():
        run_index += 1
    run_dir = out / f"run-{args.seed}-{run_index}"
    run_dir.mkdir()
    (run_dir / "starts.jsonl").write_text(
        "".join(json.dumps(s, separators=(",", ":")) + "\n" for s in starts)
    )
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in results)
    )
    candidates = []
    for result in results:
        try:
            rule, margin, l2 = make_rule(
                args.domain,
                args.degree,
                args.points,
                result,
                parent,
                args.jitter,
                args.margin,
                args.weight_floor,
            )
        except ValueError as exc:
            print(
                f"seed {result.get('seed')}: rejected ({exc}); residual {result.get('residual')}",
                file=sys.stderr,
            )
            continue
        path = run_dir / f"attempt-{result['index']}" / (rule["id"] + ".json")
        path.parent.mkdir(parents=True)
        write_rule(path, rule)
        candidates.append((l2, -margin, rule))
        print(f"{path}: PI numerical, sum w²={l2:.17g}, margin={margin:.3g}")
    if not candidates:
        parser.exit(1, "No strictly PI numerical candidate found\n")
    candidates.sort(key=lambda t: (t[0], t[1]))
    l2, negative_margin, rule = candidates[0]
    best = existing_score(args.domain, args.degree)
    if args.replay is None and best is not None and (args.points, l2) >= best:
        print(
            "No improvement over current MPC score; all candidates retained in the run directory"
        )
    else:
        path = out / (rule["id"] + ".json")
        if path.exists():
            path = run_dir / (rule["id"] + ".json")
        write_rule(path, rule)
        print(
            f"Selected {path}: {args.points} points, sum w²={l2:.17g}, margin={-negative_margin:.3g}"
        )


if __name__ == "__main__":
    main()
