#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run independent Polyquad searches in multiple CPU processes.

Each worker receives a distinct seed and the full supplied -w search budget;
wall time is approximate, as one solve can overrun. This is not a shared
iterate scheduler; results are combined and near-identical orbits deduplicated.
"""

import argparse, concurrent.futures, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import polyquad_wv_python as p


def run(seed, cli, cap):
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("polyquad_wv_python.py")),
        *cli,
        "--seed",
        str(seed),
    ]
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )
    try:
        r = subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=cap)
        return seed, r.stdout, r.stderr, r.returncode, False
    except subprocess.TimeoutExpired as e:

        def decode(v):
            return v.decode(errors="replace") if isinstance(v, bytes) else v or ""

        return seed, decode(e.stdout), decode(e.stderr), 0, True


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a.add_argument(
        "--runs", type=int, help="Independent search runs (default: one per worker)"
    )
    a.add_argument("--base-seed", type=int, default=12345)
    a.add_argument(
        "--hard-cap",
        type=float,
        help="Optional external per-run wall-time cap, including startup",
    )
    a.add_argument("--dedup-tol", type=float, default=1e-10)
    a.add_argument(
        "cli",
        nargs=argparse.REMAINDER,
        help="-- find/iterate and ordinary Polyquad arguments",
    )
    opt = a.parse_args()
    cli = opt.cli
    if cli and cli[0] == "--":
        cli = cli[1:]
    runs = opt.runs if opt.runs is not None else opt.workers
    if (
        opt.workers < 1
        or runs < 1
        or opt.dedup_tol < 0
        or (opt.hard_cap is not None and opt.hard_cap <= 0)
    ):
        a.error("Invalid worker count, run count, tolerance or cap")
    if not cli or cli[0] not in ("find", "iterate"):
        a.error("Use -- find ... or -- iterate ...")
    if any(x == "--seed" or x.startswith("--seed=") for x in cli):
        a.error("Use --base-seed before -- instead of --seed")
    mini = argparse.ArgumentParser(add_help=False)
    mini.add_argument("-s", "--shape", choices=p.SHAPES, required=True)
    mini.add_argument("-q", "--qdeg", type=int, required=True)
    spec, _ = mini.parse_known_args(cli[1:])
    if not any(
        x in cli
        for x in ("--optimized", "--analytic", "--jit", "--fast-jac", "--fast-basis")
    ):
        cli = cli + ["--optimized"]
    seen = {}
    emitted = 0
    errors = 0
    start = time.perf_counter()
    if ("--optimized" in cli or "--native-lm" in cli) and "--minpack" not in cli:
        # Compile once in the parent and let child processes load the cache.
        from polyquad_wv_python import warmup_native as warmup

        warmup()
    # Workers run separate processes; the thread pool merely waits for them.
    with concurrent.futures.ThreadPoolExecutor(max_workers=opt.workers) as pool:
        future = [
            pool.submit(run, opt.base_seed + i, cli, opt.hard_cap) for i in range(runs)
        ]
        for f in concurrent.futures.as_completed(future):
            seed, out, err, code, timeout = f.result()
            if code:
                errors += 1
                print(f"Worker {seed} exited {code}: {err}", file=sys.stderr)
            if timeout:
                print(f"Worker {seed}: external deadline reached", file=sys.stderr)
            try:
                for counts, x in p.read_records(spec.shape, out.splitlines()):
                    d = p.Domain(spec.shape, spec.qdeg, counts)
                    canon = d.canonical(x)
                    old = seen.setdefault(counts, [])
                    if any(np.linalg.norm(canon - y) <= opt.dedup_tol for y in old):
                        continue
                    old.append(canon)
                    p.print_record(spec.qdeg, d, x)
                    emitted += 1
            except ValueError:
                print(
                    f"Worker {seed}: ignored incomplete trailing orbit record",
                    file=sys.stderr,
                )
    print(
        f"{runs} independent runs, {emitted} distinct records, {time.perf_counter()-start:.3f}s",
        file=sys.stderr,
    )
    if errors == runs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
