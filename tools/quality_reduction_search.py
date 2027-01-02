"""Sweep all degrees with free-quality node/orbit deletion, then classify.

This is deliberately independent of a single PI/PO/NI/NO search ledger: a
successful deletion can change quality. Neither the source quality nor the
output family is an optimisation constraint. Only the normal family checks
are used to accept the resulting rule.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import importlib
import math
import os
from pathlib import Path
import random
import runpy
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import build_atlas as atlas
import family_checks
from prepare_pr_rules import has_matching_proof
from add_interpolation import space_dimension
from rule_io import load_rule
from rule_paths import ATLAS_FOLDERS, domain_rule_files, family_directory, physical_domain

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "rules"
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))
SOLVERS = {"asym": "quality_reduce_asym", "sym": "quality_reduce_sym"}
QUALITIES = ("PI", "PO", "NI", "NO")


def family_for(mode, quality):
    if mode == "sym":
        return "minimal_fully_symmetric" if quality == "PI" else "symmetric_pointcount_for_degree_n_" + quality
    return "minimal_pointcount_for_degree_n_" + quality


@dataclass(frozen=True)
class Source:
    path: Path
    degree: int
    count: int
    quality: str


def read_sources(domain, output):
    paths = set(domain_rule_files(RULES, domain))
    if output != RULES:
        paths.update(output.glob(f"atlas/*/*/{physical_domain(domain)}/CA-*.json"))
    for path in paths:
        match = atlas.ID_RE.fullmatch(path.stem)
        if match and match[1] == atlas.SYM[domain]:
            yield Source(path, int(match[2]), int(match[3]), match[4])


def source_order(source, degree):
    # Prefer the smallest known support across all four classes. Ties prefer
    # an exact-degree source, then positive/interior quality for stability.
    return source.count, source.degree != degree, QUALITIES.index(source.quality), -source.degree, str(source.path)


@lru_cache(maxsize=512)
def checked_source(path, modified, size, mode):
    del modified, size
    try:
        rule = load_rule(path)
        if not has_matching_proof(path):
            # Include our unsent local discoveries, so a restart never loses
            # a successful step. Do not trust an unchecked literature import.
            if rule.get("family") not in ATLAS_FOLDERS:
                return False
            folder = family_directory(RULES, rule["family"])
            check = runpy.run_path(str(folder / "check.py"))["check"]
            family_checks.check_file(folder, path, check)
        return mode != "sym" or atlas.best_symmetric_rule(rule)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, IndexError):
        return False


def best_checked_source(rows, degree, mode):
    for source in sorted((s for s in rows if s.degree >= degree),
                         key=lambda s: source_order(s, degree)):
        try:
            stat = source.path.stat()
        except OSError:
            continue
        if checked_source(source.path, stat.st_mtime_ns, stat.st_size, mode):
            return source
    return None


def best_source(domain, degree, mode, output):
    return best_checked_source(read_sources(domain, output), degree, mode)


def classify_candidate(mode, rule):
    """Use exactly the stock sign/containment classification, never a barrier."""
    nodes = np.asarray(rule["nodes"], dtype=float)
    weights = np.asarray(rule["weights"], dtype=float)
    if not len(weights) or not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights)):
        raise ValueError("nonfinite or empty solution")
    quality = atlas.quality(float(min(weights)), atlas.margin(rule["domain"], nodes))
    return quality, family_for(mode, quality)


def accept_candidate(path, source, degree, domain, mode, output):
    try:
        rule = load_rule(path)
        if rule.get("domain") != domain or rule.get("degree") != degree or not 0 < rule.get("points", 0) < source.count:
            raise ValueError("not a smaller requested-degree rule")
        if rule.get("origin") != "found" or rule.get("status") == "proven":
            raise ValueError("expected a new, numerically fitted rule")
        quality, family = classify_candidate(mode, rule)
        if (rule.get("quality"), rule.get("family")) != (quality, family):
            raise ValueError("solver result class disagrees with actual weights/geometry")
        folder = family_directory(RULES, family)
        check = runpy.run_path(str(folder / "check.py"))["check"]
        family_checks.check_file(folder, path, check)
        if mode == "sym" and not atlas.best_symmetric_rule(rule):
            raise ValueError("full Atlas symmetry was lost")
        # Do not publish a same-family rule already covered by fewer nodes,
        # even if it is discovered after another solver has started.
        for other in read_sources(domain, output):
            if other.degree < degree or other.count > rule["points"] or other.path == path:
                continue
            if other.quality != quality:
                continue
            stat = other.path.stat()
            if not checked_source(other.path, stat.st_mtime_ns, stat.st_size, mode):
                continue
            known = load_rule(other.path)
            if known.get("family") == family or quality == "PI":
                raise ValueError(f"already covered by {other.path.name}")
        dest = output / ATLAS_FOLDERS[family] / physical_domain(domain) / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Publish atomically and exclusively: parallel searches and the
        # submission script must never see a partially written rule.
        stage = None
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".reduction-", delete=False) as out:
                stage = Path(out.name)
                with path.open("rb") as inp:
                    shutil.copyfileobj(inp, out)
            os.link(stage, dest)
        finally:
            if stage is not None:
                stage.unlink(missing_ok=True)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, IndexError) as error:
        print(f"Rejected {path.name}: {error}", flush=True)
        return None
    residual = atlas.moment_residual(domain, degree, np.asarray(rule["nodes"]), np.asarray(rule["weights"]))
    print(f"Accepted {dest}: {quality}, N={rule['points']}, residual={residual:.3g}", flush=True)
    return Source(dest, degree, rule["points"], quality)


def run_cell(domain, degree, mode, source, output, seconds, step_seconds, seeds, steps=20, strict_runtime=False):
    deadline = time.monotonic() + seconds
    found = []
    misses = 0
    lower = space_dimension(domain, degree // 2)
    while source.count > lower:
        remaining = deadline - time.monotonic()
        if remaining < 1:
            break
        budget = min(step_seconds, max(1, math.floor(remaining)))
        with tempfile.TemporaryDirectory(prefix="cubature-reduction-") as temp:
            temp = Path(temp)
            # The subprocess is isolated from the official rule directories.
            command = [sys.executable, str(CODE / (SOLVERS[mode] + ".py")), "--from-rule", str(source.path.resolve()),
                       "--degree", str(degree), "--seconds", str(budget), "--seed", str(seeds.randrange(2**32)), "--steps", str(steps), "--out", str(temp)]
            print(f"{mode}/{domain} p={degree}: {source.path.name}, remove {'one orbit' if mode == 'sym' else 'one node'}, {budget}s", flush=True)
            try:
                env = dict(os.environ)
                for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
                    env.setdefault(name, "1")
                result = subprocess.run(command, cwd=ROOT, timeout=budget + 3, check=False, env=env)
                if result.returncode:
                    print(f"Solver exited with {result.returncode}", flush=True)
                    if strict_runtime:
                        raise RuntimeError(f"quality reduction solver exited {result.returncode}")
            except subprocess.TimeoutExpired:
                print("Reduction step timed out; retaining any completed candidates.", flush=True)
            successful = []
            for path in sorted(temp.glob("CA-*.json"), key=lambda p: (int(atlas.ID_RE.fullmatch(p.stem)[3]) if atlas.ID_RE.fullmatch(p.stem) else math.inf, p.name)):
                candidate = accept_candidate(path, source, degree, domain, mode, output)
                if candidate is not None:
                    successful.append(candidate)
            if not successful:
                misses += 1
                # Try a fresh removal order/perturbation, never an unchanged
                # deterministic retry. Fast structural failures cannot spin.
                if misses >= 3:
                    break
                continue
            misses = 0
            found.extend(successful)
            source = min(successful, key=lambda s: source_order(s, degree))
    return found



@dataclass(frozen=True)
class ReductionJob:
    domain: str
    degree: int
    mode: str
    source: Source
    missing: tuple


def missing_classes(known, domain, degree, mode, qualities):
    missing = []
    for quality in qualities:
        if quality == "NO" and domain in atlas.GAUSSIAN:
            continue
        wanted = family_for(mode, quality)
        present = False
        for row in known:
            if row.degree != degree or row.quality != quality:
                continue
            try:
                if load_rule(row.path).get("family") != wanted:
                    continue
                st = row.path.stat()
                if checked_source(row.path, st.st_mtime_ns, st.st_size, mode):
                    present = True
                    break
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if not present:
            missing.append(quality)
    return tuple(missing)


def missing_quality_jobs(domains, modes, *, degree=None, maximum=None, qualities=("NI", "NO"), output=RULES):
    """One ascending pass over missing negative-weight exact-degree cells."""
    supported = {mode: importlib.import_module(SOLVERS[mode]).SUPPORTED_DOMAINS for mode in modes}
    inventory = {domain: list(read_sources(domain, output)) for domain in domains}
    horizon = degree or maximum or max((r.degree for rows in inventory.values() for r in rows), default=1)
    for p in range(degree or 1, horizon + 1):
        for domain in domains:
            for mode in modes:
                if domain not in supported[mode]:
                    continue
                known = inventory[domain]
                missing = missing_classes(known, domain, p, mode, qualities)
                if not missing:
                    continue
                source = best_checked_source(known, p, mode)
                if source is not None and source.count > space_dimension(domain, p//2):
                    yield ReductionJob(domain, p, mode, source, missing)
                    inventory[domain] = list(read_sources(domain, output))


def interleave_missing_quality_jobs(regular, factory, continuous):
    """Run a reduction first and interleave every normal job with a reduction.

    An exhausted finite pass is never restarted by a finite invocation. In
    continuous mode a fresh ascending pass can revisit misses after other
    families have had their turns, with fresh seeds and current rule files.
    """
    pending = iter(factory())
    for index, normal in enumerate(regular):
        job = next(pending, None)
        if job is None and continuous and index % 16 == 0:
            pending = iter(factory())
            job = next(pending, None)
        if job is not None:
            yield job
        yield normal
    if not continuous:
        yield from pending


def run_missing_job(job, options, seeds, output=RULES):
    print(f"free-quality/{job.mode}/{job.domain} degree={job.degree} "
          f"missing={','.join(job.missing)} start={job.source.count} ({job.source.quality})", flush=True)
    if options.dry_run:
        return []
    # Another worker may have found a smaller start while this job waited.
    known = list(read_sources(job.domain, output))
    if not missing_classes(known, job.domain, job.degree, job.mode, job.missing):
        return []
    source = best_checked_source(known, job.degree, job.mode)
    if source is None or source.count <= space_dimension(job.domain, job.degree//2):
        return []
    return run_cell(job.domain, job.degree, job.mode, source, output,
                    options.timeout, min(20, options.timeout), seeds)


def run_missing_family(domains, mode, quality, options):
    """Default local search for the specific NI/NO family, retaining all classes."""
    continuous = options.degree is None and options.max_degree is None and not options.dry_run
    # Dry-run must not consume system randomness; actual searches retain
    # a fresh seed unless the caller supplied one for a replay.
    seed = options.seed
    if seed is None:
        seed = 0 if options.dry_run else secrets.randbits(32)
    seeds = random.Random(seed)
    try:
        while True:
            for job in missing_quality_jobs(domains, (mode,), degree=options.degree,
                                            maximum=options.max_degree, qualities=(quality,)):
                run_missing_job(job, options, seeds)
            if not continuous:
                return 0
            time.sleep(2)
    except KeyboardInterrupt:
        print("Search interrupted; published rules retained.", flush=True)
        return 130

def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    domains = tuple(d for d in atlas.DOMAINS if d not in ("interval", "line_gauss"))
    parser.add_argument("--domain", action="append", type=lambda d: {"hypersphere": "sphere3", "tetrahedron": "tetra"}.get(d.lower(), d.lower()), choices=domains)
    parser.add_argument("--mode", choices=("asym", "sym", "both"), default="both")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--degree", type=positive)
    limits.add_argument("--max-degree", type=positive)
    parser.add_argument("--start-degree", type=positive, default=1)
    parser.add_argument("--seconds", type=positive, default=60, help="total seconds per degree/domain/mode")
    parser.add_argument("--step-seconds", type=positive, default=20, help="budget per deletion/re-fit batch")
    parser.add_argument("--steps", type=positive, default=20, help="geodesic LM iterations per individual refit")
    parser.add_argument("--max-jobs", type=positive, help="stop after this many attempted cells")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=RULES, help="root for the atlas/sym|asym output layout; defaults to rules/")
    parser.add_argument("--dry-run", action="store_true", help="list selected source rules without fitting")
    args = parser.parse_args(argv)
    output = args.out.resolve()
    selected = args.domain or domains
    modes = ("asym", "sym") if args.mode == "both" else (args.mode,)
    supported = {mode: importlib.import_module(SOLVERS[mode]).SUPPORTED_DOMAINS for mode in modes}
    for mode in modes:
        absent = [d for d in selected if d not in supported[mode]]
        if absent:
            print(f"{mode}: no implemented reduction kernel for {', '.join(absent)}", flush=True)
    jobs = 0
    seeds = random.Random(args.seed if args.seed is not None else secrets.randbits(32))
    initial = args.degree or args.start_degree
    continuous = args.degree is None and args.max_degree is None and not args.dry_run
    if args.max_degree is not None and args.max_degree < initial:
        parser.error("--max-degree precedes --start-degree")
    print("Continuous ascending-degree reduction; Ctrl+C stops." if continuous else "Ascending-degree reduction.", flush=True)
    try:
        while True:
            horizon = args.degree or args.max_degree or max((s.degree for domain in selected for s in read_sources(domain, output)), default=initial)
            for degree in range(initial, horizon + 1):
                for domain in selected:
                    for mode in modes:
                        if domain not in supported[mode]:
                            continue
                        source = best_source(domain, degree, mode, output)
                        if source is None or source.count <= space_dimension(domain, degree // 2):
                            continue
                        if args.max_jobs is not None and jobs >= args.max_jobs:
                            return 0
                        jobs += 1
                        if args.dry_run:
                            print(f"{mode}/{domain} p={degree} N={source.count} {source.path.name}", flush=True)
                            continue
                        run_cell(domain, degree, mode, source, output, args.seconds, args.step_seconds, seeds, args.steps)
            if not continuous:
                return 0
            # The source catalogue may grow while this long-running search is
            # active; revisit the low degrees with fresh seeds on the next pass.
            time.sleep(2)
    except KeyboardInterrupt:
        print("Reduction stopped; completed candidate files retained.", flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(main())
