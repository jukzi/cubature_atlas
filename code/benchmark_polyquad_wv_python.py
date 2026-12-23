#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Matched-start, startup-amortized benchmark for the Python WV solver.

Input fixture: compact orbit records derived from the Cubature Atlas (CC BY 4.0).
C++ is optional; the same perturbed orbit configurations are used by both.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import polyquad_wv_python as p

FIXTURE = Path(__file__).with_name("polyquad_wv_python_benchmark_inputs.json")


def record(counts, args):
    return (
        " ".join(map(str, counts))
        + "\n"
        + "\n".join(format(a, ".17g") for a in args)
        + "\n"
    )


def valid(case, counts, x):
    # Independently re-evaluate using the original pure NumPy/SciPy path,
    # not the optimized homogeneous/JIT residual supplied by the solver.
    d = p.Domain(case["shape"], case["degree"], counts)
    w, r, _ = d.weights(x)
    pt = d.expand(x)
    shape = case["shape"]
    tol = 1e-12
    if shape in ("tri", "tet"):
        y = (pt + 1) / 2
        inside = (y > tol).all() and (y.sum(1) < 1 - tol).all()
    elif shape == "pyr":
        inside = (pt[:, 2] > -1 + tol).all() and (
            np.max(np.abs(pt[:, :2]), axis=1) < (1 - pt[:, 2]) / 2 - tol
        ).all()
    else:
        inside = (np.abs(pt) < 1 - tol).all()
    residual = float(np.linalg.norm(r))
    return residual < 1e-10 and (w > 0).all() and inside, residual


def validate(case, pairs):
    results = [valid(case, c, x) for c, x in pairs]
    return sum(bool(a) for a, _ in results), max(
        (b for _, b in results), default=float("inf")
    )


def python_run(case, batch, engine):
    c, x = next(p.read_records(case["shape"], case["original"].splitlines()))
    d = p.Domain(case["shape"], case["degree"], c)
    d.fast_jac = d.fast_basis = d.jit = d.analytic = True
    d.native_lm = engine == "native"
    d.weights(x)  # prime the per-degree layout and coefficients
    starts = [
        next(p.read_records(case["shape"], item.splitlines()))[1]
        for item in case["starts"]
    ]
    t = time.perf_counter()
    results = [d.minimise(y, 10000) for _ in range(batch) for y in starts]
    elapsed = (time.perf_counter() - t) / batch
    checks = validate(case, [(c, result.args) for result in results[:3]])
    return elapsed, checks


def cpp_run(case, batch, cpp):
    command = [
        cpp,
        "eval",
        "-s",
        case["shape"],
        "-q",
        str(case["degree"]),
        "-r",
        "-m",
        "10000",
        "-t",
        "1e-12",
        "-P",
        "17",
    ]
    inp = "".join(case["starts"]) * batch
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    t = time.perf_counter()
    result = subprocess.run(
        command,
        input=inp,
        text=True,
        capture_output=True,
        check=True,
        timeout=300,
        env=env,
    )
    elapsed = (time.perf_counter() - t) / batch
    pairs = list(p.read_records(case["shape"], result.stdout.splitlines()))
    if len(pairs) != 3 * batch:
        raise ValueError(f"C++ returned {len(pairs)} records, expected {3 * batch}")
    return elapsed, validate(case, pairs[:3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp", help="Path to optimized official C++ reference")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--filter", help="Optional shape-degree filter, e.g. tri40")
    args = parser.parse_args()
    if args.batch < 1 or args.repeat < 1:
        parser.error("Batch and repeat must be positive")
    if not p.HAS_NUMBA:
        parser.error("Install Numba for the optimized comparison")
    # Imports and JIT compilation are not part of the steady-state timings.
    p.warmup_analytic()
    p.penalty_gradient("tri", (0, 1, 0), np.array([0.2]))
    p.warmup_native()
    engines = ["minpack", "native"]
    if args.cpp:
        engines.insert(0, "cpp")
    output = []
    for case in json.loads(args.fixture.read_text()):
        if args.filter and args.filter != f"{case['shape']}{case['degree']}":
            continue
        times = {engine: [] for engine in engines}
        quality = {}
        for repeat in range(args.repeat):
            order = engines[repeat % len(engines) :] + engines[: repeat % len(engines)]
            for engine in order:
                if engine == "cpp":
                    elapsed, results = cpp_run(case, args.batch, args.cpp)
                else:
                    elapsed, results = python_run(case, args.batch, engine)
                times[engine].append(elapsed)
                quality[engine] = results
        row = {key: case[key] for key in ("shape", "degree", "N")}
        row["batch_starts"] = 3 * args.batch
        for engine in engines:
            row[engine + "_s_per_three_starts"] = statistics.median(times[engine])
            row[engine + "_times"] = json.dumps(times[engine])
            row[engine + "_PI"] = quality[engine][0]
            row[engine + "_max_residual"] = quality[engine][1]
        print(row, flush=True)
        output.append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, row.keys())
            writer.writeheader()
            writer.writerows(output)


if __name__ == "__main__":
    main()
