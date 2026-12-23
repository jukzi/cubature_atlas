"""Search with the external Witherden–Vincent C++ Polyquad executable.

The executable must be built from the pinned PyFR/Polyquad upstream with
the optional reproducibility patch described in rules/polyquad_wv/README.md.
No LMSD Python Polyquad package is used.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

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
    shape, _, dim = DOMAINS[domain]
    command = [binary, "expand", "-s", shape, "-q", str(degree), "-P", "17"]
    output = subprocess.run(command, input=orbit + "\n", text=True,
                            capture_output=True, check=True).stdout
    rows = np.loadtxt(output.splitlines(), ndmin=2)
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


DEFAULT_LEDGER = Path(__file__).resolve().parents[2] / "polyquad_wv_attempts.sqlite3"
STATUS_LOCK = threading.Lock()


def emit_status(record, stream=None):
    with STATUS_LOCK:
        print(json.dumps(record, sort_keys=True), file=stream or sys.stdout, flush=True)


@contextmanager
def point_lock(ledger, domain, degree, npts):
    """Serialize searches for one point count across processes."""
    path = Path(str(ledger) + f".{domain}.{degree}.{npts}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            if not stream.read(1):
                stream.write(b"0")
                stream.flush()
            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def search_attempts(binary, domain, degree, npts, seed, attempts, maxfev, tolerance,
                    ledger=None):
    """Reserve each seeded start durably and accept the first valid rule."""
    if not 1 <= attempts <= 100:
        raise ValueError("attempts must be between 1 and 100")
    ledger = Path(ledger or DEFAULT_LEDGER)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with point_lock(ledger, domain, degree, npts):
        with sqlite3.connect(ledger, timeout=30) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS searches (
                domain TEXT NOT NULL, degree INTEGER NOT NULL, points INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, rule TEXT, margin REAL,
                PRIMARY KEY (domain, degree, points))""")
            db.execute("""CREATE TABLE IF NOT EXISTS search_starts (
                domain TEXT NOT NULL, degree INTEGER NOT NULL, points INTEGER NOT NULL,
                attempt INTEGER NOT NULL, seed INTEGER NOT NULL, local_start INTEGER NOT NULL,
                reserved_utc TEXT NOT NULL,
                PRIMARY KEY (domain, degree, points, attempt))""")
            key = (domain, degree, npts)
            db.execute("INSERT OR IGNORE INTO searches (domain, degree, points) VALUES (?, ?, ?)", key)
            db.commit()
            used, saved_rule, saved_margin = db.execute(
                "SELECT attempts, rule, margin FROM searches WHERE domain=? AND degree=? AND points=?", key).fetchone()
            if saved_rule is not None:
                return json.loads(saved_rule), saved_margin, used, "accepted"
            if used >= attempts:
                return None, None, used, "exhausted"
            shape = DOMAINS[domain][0]
            command = [binary, "find", "-s", shape, "-q", str(degree),
                       "-n", str(npts), "-p", "--attempts", str(attempts),
                       "-m", str(maxfev), "-t", str(tolerance), "-P", "17"]
            # A resumed search uses another deterministic seed so it does not
            # repeat the same initial random sequence.
            run_seed = (seed + used) % (2**32)
            env = dict(os.environ, POLYQUAD_SEED=str(run_seed))
            completed = 0
            started = 0
            accepted_rule = None
            accepted_margin = None
            done = None
            with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errors:
                process = subprocess.Popen(command, env=env, text=True, bufsize=1,
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=errors)
                try:
                    while True:
                        line = process.stdout.readline()
                        if not line:
                            break
                        parts = line.strip().split()
                        if not parts:
                            continue
                        if parts[0] == "PQWV_START" and len(parts) == 2:
                            number = int(parts[1])
                            if number != completed + 1 or started != completed:
                                raise RuntimeError("Invalid Polyquad start count")
                            if used >= attempts:
                                verdict = "STOP"
                            else:
                                # Commit before the optimizer starts. A crash
                                # between reservation and START consumes this slot.
                                db.execute("UPDATE searches SET attempts=attempts+1 WHERE domain=? AND degree=? AND points=?", key)
                                db.execute("INSERT INTO search_starts VALUES (?, ?, ?, ?, ?, ?, ?)",
                                           (*key, used + 1, run_seed, number,
                                            datetime.now(timezone.utc).isoformat()))
                                db.commit()
                                used += 1
                                started += 1
                                verdict = "START"
                            process.stdin.write(verdict + "\n")
                            process.stdin.flush()
                        elif parts[0] == "PQWV_ATTEMPT" and len(parts) == 2:
                            number = int(parts[1])
                            if number != completed + 1 or number != started:
                                raise RuntimeError("Invalid Polyquad attempt count")
                            completed = number
                        elif parts[0] == "PQWV_CANDIDATE" and len(parts) == 2:
                            if int(parts[1]) != completed or completed == 0:
                                raise RuntimeError("Invalid Polyquad candidate index")
                            records = []
                            for record in process.stdout:
                                if record.rstrip("\r\n") == "PQWV_END":
                                    break
                                records.append(record.rstrip("\r\n"))
                            else:
                                raise RuntimeError("Incomplete Polyquad candidate")
                            orbit = "\n".join(records).strip()
                            try:
                                rule, margin = make_rule(binary, domain, degree, orbit, run_seed)
                                if rule["points"] != npts:
                                    raise ValueError("Point count mismatch")
                            except ValueError as exc:
                                with STATUS_LOCK:
                                    print(f"Rejected orbit: {exc}", file=sys.stderr, flush=True)
                                verdict = "REJECT"
                            else:
                                accepted_rule, accepted_margin = rule, margin
                                # Save before acknowledging, so a crash after
                                # ACCEPT cannot lose the validated candidate.
                                db.execute("UPDATE searches SET rule=?, margin=? WHERE domain=? AND degree=? AND points=?",
                                           (json.dumps(rule), margin, *key))
                                db.commit()
                                verdict = "ACCEPT"
                            process.stdin.write(verdict + "\n")
                            process.stdin.flush()
                        elif parts[0] == "PQWV_DONE" and len(parts) == 3:
                            if int(parts[1]) != completed:
                                raise RuntimeError("Invalid Polyquad final attempt count")
                            done = parts[2]
                            break
                        else:
                            raise RuntimeError(f"Unexpected Polyquad output: {line.rstrip()}")
                    returncode = process.wait()
                    errors.seek(0)
                    error_text = errors.read().strip()
                    if returncode:
                        raise RuntimeError(f"Polyquad failed with exit code {returncode}: {error_text}")
                    if done not in ("accepted", "exhausted", "no_decompositions"):
                        raise RuntimeError("Polyquad did not report search completion")
                    if done == "accepted" and accepted_rule is None:
                        raise RuntimeError("Polyquad accepted no validated rule")
                    if done != "accepted" and accepted_rule is not None:
                        raise RuntimeError("Polyquad did not acknowledge accepted rule")
                    if done == "exhausted" and used != attempts:
                        raise RuntimeError("Polyquad stopped before the attempt limit")
                    if done == "no_decompositions" and used != 0:
                        raise RuntimeError("Invalid empty decomposition count")
                    return accepted_rule, accepted_margin, used, done
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait()
                    process.stdin.close()
                    process.stdout.close()


def save_candidate(out, rule):
    """Write a candidate atomically without overwriting an existing rule."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, prefix=".candidate-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write_rule(temporary, rule)
        content = temporary.read_bytes()
        for suffix in range(1000000):
            directory = out if suffix == 0 else out / f"candidate-{suffix}"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (rule["id"] + ".json")
            try:
                os.link(temporary, path)
                return path
            except FileExistsError:
                if path.read_bytes() == content:
                    return path
        raise RuntimeError("Cannot find an unused candidate path")
    finally:
        temporary.unlink(missing_ok=True)


def search_descending(binary, domain, degree, start_points, seed, attempts,
                      maxfev, tolerance, out, ledger=None):
    """Search decreasing point counts until the first exhausted budget."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    best = None
    log = out / f"search-{domain}-{degree}-{seed}.jsonl"
    for npts in range(start_points, 0, -1):
        run_seed = (seed + start_points - npts) % (2**32)
        rule, margin, used, status = search_attempts(
            binary, domain, degree, npts, run_seed, attempts, maxfev, tolerance, ledger=ledger)
        if status == "accepted":
            path = save_candidate(out, rule)
            best = npts
        record = {
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "domain": domain, "degree": degree, "points": npts,
            "seed": run_seed, "attempts": used, "status": status,
            "best_found": best, "margin": margin,
            "candidate_seed": rule.get("reproduce", {}).get("seed") if rule else None,
        }
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        emit_status(record)
        history.append((npts, used, status))
        if status == "exhausted":
            break
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("degree", type=int)
    parser.add_argument("points", type=int)
    parser.add_argument("--binary", default=os.environ.get("POLYQUAD_WV_BINARY", "polyquad"))
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--attempts", type=int, default=100, help="Maximum optimizer starts per point count (default: 100)")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER, help="Shared persistent attempt ledger")
    parser.add_argument("--descending", action="store_true", help="Decrease points after each success until the first exhausted budget")
    parser.add_argument("--maxfev", type=int, default=10000)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--orbit", help="Exact compact upstream orbit record for replay")
    parser.add_argument("--out", type=Path, help="Destination directory")
    args = parser.parse_args()
    if (args.degree < 1 or args.points < 1 or not 1 <= args.attempts <= 100 or
            args.maxfev < 1 or not math.isfinite(args.tolerance) or args.tolerance <= 0):
        parser.error("Degree, points, maxfev and tolerance must be positive; attempts must be 1..100")
    if args.descending and args.orbit is not None:
        parser.error("--descending requires the attempt-limited search")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer")
    out = args.out or (Path.cwd() / "polyquad_wv_candidates" / args.domain)
    if args.descending:
        search_descending(args.binary, args.domain, args.degree, args.points,
                          args.seed, args.attempts, args.maxfev, args.tolerance, out, ledger=args.ledger)
        return
    if args.orbit is None:
        rule, margin, used, status = search_attempts(
            args.binary, args.domain, args.degree, args.points, args.seed,
            args.attempts, args.maxfev, args.tolerance, ledger=args.ledger)
        if status != "accepted":
            parser.exit(1, f"No rule found: {status}, {used} attempts\n")
        path = save_candidate(out, rule)
        print(f"{path}: {rule['points']} nodes, margin {margin:.3g}, {used} attempts")
        return
    rule, margin = make_rule(args.binary, args.domain, args.degree, args.orbit, args.seed)
    if rule["points"] != args.points:
        parser.error("Point count mismatch")
    path = save_candidate(out, rule)
    print(f"{path}: {rule['points']} nodes, margin {margin:.3g}")


if __name__ == "__main__":
    main()
