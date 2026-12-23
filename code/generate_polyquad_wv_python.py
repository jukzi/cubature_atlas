"""Generate proposed Atlas rules via the standalone GPL Python Polyquad solver.

The solver runs as an independent subprocess. Only the exact compact orbit
records and expanded points/weights cross the command-line boundary.
"""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

from generate_polyquad_wv import DOMAINS, UPSTREAM, map_expanded_rows
from rule_io import with_symmetry, write_rule
from build_atlas import moment_residual

ROOT = Path(__file__).resolve().parents[1]
SOLVER = ROOT / "code" / "polyquad_wv_python.py"
FAMILY = "polyquad_wv_python"
TAG = "PQWVP"
MODES = {
    "optimized": ["--optimized"],
    "analytic": ["--analytic"],
    "numpy": ["--fast-jac", "--fast-basis"],
}


def solver_call(action, domain, degree, mode, extra, input_text=None):
    command = [
        sys.executable,
        str(SOLVER),
        action,
        "-s",
        DOMAINS[domain][0],
        "-q",
        str(degree),
        "-P",
        "17",
        *MODES[mode],
        *extra,
    ]
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    result = subprocess.run(
        command,
        input=input_text,
        env=env,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"Python Polyquad {action} exited {result.returncode}: "
            f"{result.stderr.strip()[-2000:]}"
        )
    return result.stdout


def search(domain, degree, points, seed, seconds, maxfev, tolerance, mode):
    output = solver_call(
        "find",
        domain,
        degree,
        mode,
        [
            "-n",
            str(points),
            "-p",
            "-w",
            str(seconds),
            "-m",
            str(maxfev),
            "-t",
            str(tolerance),
            "--seed",
            str(seed),
        ],
    )
    for record in output.split("# Rule degree:")[1:]:
        orbit = "\n".join(record.splitlines()[1:]).rstrip()
        if orbit:
            yield orbit


def expand_orbits(domain, degree, orbits, mode):
    """Expand all accepted compact records in one subprocess."""
    if not orbits:
        return
    output = solver_call(
        "expand",
        domain,
        degree,
        mode,
        ["-x"],
        "\n".join(orbit.rstrip() for orbit in orbits) + "\n",
    )
    records = output.split("# Rule degree:")[1:]
    if len(records) != len(orbits):
        raise ValueError("Malformed expansion: unexpected orbit record count")
    for record in records:
        yield np.loadtxt(record.splitlines()[1:], ndmin=2)


def make_rule(domain, degree, orbit, seed, mode, rows):
    points, weights, margin = map_expanded_rows(domain, rows)
    _, code, dim = DOMAINS[domain]
    npts = len(weights)
    residual = moment_residual(domain, degree, points, weights)
    if not np.isfinite(residual) or residual > 1e-11:
        raise ValueError(f"Atlas numerical residual {residual:.3g} exceeds 1e-11")
    identifier = f"CA-{code}-{degree:02d}-{npts}-PI-{TAG}"
    command = shlex.join(
        [
            "python",
            "code/generate_polyquad_wv_python.py",
            domain,
            str(degree),
            str(npts),
            "--seed",
            str(seed),
            "--mode",
            mode,
            "--orbit",
            orbit,
        ]
    )
    rule = {
        "id": identifier,
        "family": FAMILY,
        "domain": domain,
        "dimension": dim,
        "degree": degree,
        "points": npts,
        "quality": "PI",
        "origin": "found",
        "author": "ChatGPT (Python adaptation of Witherden–Vincent Polyquad)",
        "method": (
            f"Witherden–Vincent PyFR/Polyquad {UPSTREAM}, standalone Python "
            f"adaptation, mode {mode}, symmetric orbit search with positive "
            "weights; exact compact orbit replay."
        ),
        "source": (
            "F. D. Witherden and P. E. Vincent, Comput. Math. Appl. 69 (2015), "
            "1232–1241, DOI: 10.1016/j.camwa.2015.03.017"
        ),
        "reproduce": {
            "script": "code/generate_polyquad_wv_python.py",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("degree", type=int)
    parser.add_argument("points", type=int)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--maxfev", type=int, default=10000)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--mode", choices=MODES, default="optimized")
    parser.add_argument("--orbit", help="Exact compact orbit record for replay")
    parser.add_argument("--out", type=Path, help="Primary candidate directory")
    args = parser.parse_args()
    if args.degree < 1 or args.points < 1 or args.seconds < 0:
        parser.error("Degree and points must be positive, seconds nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer")
    if (
        not np.isfinite(args.seconds)
        or args.maxfev < 1
        or not np.isfinite(args.tolerance)
        or args.tolerance <= 0
    ):
        parser.error("Invalid time, optimization budget or search tolerance")
    if args.orbit is not None:
        orbits = [args.orbit]
    else:
        orbits = list(
            search(
                args.domain,
                args.degree,
                args.points,
                args.seed,
                args.seconds,
                args.maxfev,
                args.tolerance,
                args.mode,
            )
        )
    out = args.out or ROOT / "rules" / FAMILY / args.domain
    candidates = []
    for orbit, rows in zip(
        orbits, expand_orbits(args.domain, args.degree, orbits, args.mode)
    ):
        try:
            rule, margin = make_rule(
                args.domain,
                args.degree,
                orbit,
                args.seed,
                args.mode,
                rows,
            )
            if rule["points"] != args.points:
                raise ValueError("Point count mismatch")
        except ValueError as exc:
            print(f"Rejected orbit: {exc}", file=sys.stderr)
            continue
        candidates.append((margin, rule))
    if not candidates:
        parser.exit(1, "No positive interior fully symmetric rule found\n")
    candidates.sort(key=lambda item: item[0], reverse=True)
    for index, (margin, rule) in enumerate(candidates):
        destination = (
            out
            if index == 0
            else (
                Path("polyquad_wv_python_candidates")
                / args.domain
                / f"{args.degree}-{args.points}-{args.seed}"
                / str(index)
            )
        )
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / (rule["id"] + ".json")
        if path.exists():
            # Never replace a proven or earlier candidate automatically.
            suffix = 1
            base = (
                Path("polyquad_wv_python_candidates")
                / args.domain
                / f"{args.degree}-{args.points}-{args.seed}"
            )
            while (base / f"alternate-{index}-{suffix}" / path.name).exists():
                suffix += 1
            path = base / f"alternate-{index}-{suffix}" / path.name
            path.parent.mkdir(parents=True, exist_ok=True)
        write_rule(path, rule)
        print(f"{path}: {rule['points']} nodes, margin {margin:.3g}")


if __name__ == "__main__":
    main()
