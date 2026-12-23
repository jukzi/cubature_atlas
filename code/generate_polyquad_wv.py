"""Search with the external Witherden–Vincent C++ Polyquad executable.

The executable must be built from the pinned PyFR/Polyquad upstream with
the optional reproducibility patch described in rules/polyquad_wv/README.md.
No LMSD Python Polyquad package is used.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import with_symmetry, write_rule
from build_atlas import moment_residual

UPSTREAM = "17da45536a1d4c33e61801a901a40685a41c3a6c"
DOMAINS = {
    "triangle": ("tri", "T2", 2),
    "square": ("quad", "C2", 2),
    "tetra": ("tet", "T3", 3),
    "cube": ("hex", "C3", 3),
    "pyramid": ("pyr", "P3", 3),
}


def expand(binary, domain, degree, orbit):
    shape, _, _ = DOMAINS[domain]
    command = [binary, "expand", "-s", shape, "-q", str(degree), "-P", "17"]
    output = subprocess.run(command, input=orbit + "\n", text=True,
                            capture_output=True, check=True).stdout
    rows = np.loadtxt(output.splitlines(), ndmin=2)
    return map_expanded_rows(domain, rows)


def map_expanded_rows(domain, rows):
    """Map upstream compact-expansion rows to Atlas geometry and check PI."""
    _, _, dim = DOMAINS[domain]
    if rows.shape[1] != dim + 1 or not np.isfinite(rows).all():
        raise ValueError("Malformed expansion")
    points = rows[:, :dim]
    weights = rows[:, dim]
    # The upstream reference simplex has vertices at (-1,...,-1) and
    # their axis neighbours; the pyramid base is at z=-1.
    if domain in ("triangle", "tetra"):
        points = (points + 1) / 2
        weights = weights / 2**dim
        margin = min(np.min(points), np.min(1 - points.sum(axis=1)))
    elif domain == "pyramid":
        points[:, 2] = (points[:, 2] + 1) / 2
        weights = weights / 2
        margin = min(np.min(points[:, 2]), np.min(
            1 - points[:, 2] - np.max(np.abs(points[:, :2]), axis=1)))
    else:
        margin = np.min(1 - np.abs(points))
    if margin <= 0 or np.min(weights) <= 0:
        raise ValueError("Nonpositive weight or noninterior node")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Duplicate nodes")
    return points, weights, float(margin)


def make_rule(binary, domain, degree, orbit, seed):
    points, weights, margin = expand(binary, domain, degree, orbit)
    _, code, dim = DOMAINS[domain]
    npts = len(weights)
    residual = moment_residual(domain, degree, points, weights)
    if not np.isfinite(residual) or residual > 1e-11:
        raise ValueError(f"Atlas numerical residual {residual:.3g} exceeds 1e-11")
    identifier = f"CA-{code}-{degree:02d}-{npts}-PI-PQWV"
    command = shlex.join([
        "python", "code/generate_polyquad_wv.py", domain, str(degree),
        str(npts), "--seed", str(seed), "--orbit", orbit])
    rule = {
        "id": identifier,
        "family": "polyquad_wv",
        "domain": domain,
        "dimension": dim,
        "degree": degree,
        "points": npts,
        "quality": "PI",
        "origin": "found",
        "author": "ChatGPT (using Polyquad by Witherden and Vincent)",
        "method": f"PyFR/Polyquad C++ {UPSTREAM}, symmetric orbit search with positive weights.",
        "source": "F. D. Witherden and P. E. Vincent, Comput. Math. Appl. 69 (2015), 1232–1241, DOI: 10.1016/j.camwa.2015.03.017",
        "reproduce": {
            "script": "code/generate_polyquad_wv.py",
            "seed": seed,
            "command": command,
        },
        "status": "proposed",
        "nodes": points.tolist(),
        "weights": weights.tolist(),
    }
    rule = with_symmetry(rule)
    if rule["symmetry"] != "full":
        raise ValueError("Expanded rule lacks full symmetry")
    return rule, margin


def search(binary, domain, degree, npts, seed, seconds, maxfev, tolerance):
    shape = DOMAINS[domain][0]
    command = [binary, "find", "-s", shape, "-q", str(degree),
               "-n", str(npts), "-p", "-w", str(seconds), "-m",
               str(maxfev), "-t", str(tolerance), "-P", "17"]
    env = dict(os.environ, POLYQUAD_SEED=str(seed))
    output = subprocess.run(command, env=env, text=True, capture_output=True,
                            check=True).stdout
    # Each record consists of a header, orbit counts and orbit arguments.
    for record in output.split("# Rule degree:")[1:]:
        orbit = "\n".join(record.splitlines()[1:]).rstrip()
        yield orbit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("degree", type=int)
    parser.add_argument("points", type=int)
    parser.add_argument("--binary", default=os.environ.get("POLYQUAD_WV_BINARY", "polyquad"))
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--seconds", type=int, default=5)
    parser.add_argument("--maxfev", type=int, default=10000)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--orbit", help="Exact compact upstream orbit record for replay")
    parser.add_argument("--out", type=Path, help="Destination directory")
    args = parser.parse_args()
    if args.degree < 1 or args.points < 1 or args.seconds < 0:
        parser.error("Degree and points must be positive, seconds nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer")
    if args.orbit is not None:
        orbits = [args.orbit]
    else:
        orbits = search(args.binary, args.domain, args.degree, args.points,
                        args.seed, args.seconds, args.maxfev, args.tolerance)
    out = args.out or (Path(__file__).resolve().parents[1] / "rules" /
                       "polyquad_wv" / args.domain)
    candidates = []
    for orbit in orbits:
        try:
            rule, margin = make_rule(args.binary, args.domain, args.degree,
                                     orbit, args.seed)
            if rule["points"] != args.points:
                raise ValueError("Point count mismatch")
        except ValueError as exc:
            print(f"Rejected orbit: {exc}", file=sys.stderr)
            continue
        candidates.append((margin, rule))
    if not candidates:
        parser.exit(1, "No positive interior fully symmetric rule found\n")
    # Keep every accepted candidate separately; use the greatest margin
    # as the primary candidate, not an arbitrary first random success.
    candidates.sort(key=lambda item: item[0], reverse=True)
    out.mkdir(parents=True, exist_ok=True)
    for index, (margin, rule) in enumerate(candidates):
        destination = out if index == 0 else (
            Path("polyquad_wv_candidates") / args.domain /
            f"{args.degree}-{args.points}-{args.seed}" / str(index))
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / (rule["id"] + ".json")
        write_rule(path, rule)
        print(f"{path}: {rule['points']} nodes, margin {margin:.3g}")


if __name__ == "__main__":
    main()
