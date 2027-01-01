"""One bounded Atlas domain/family search, without writing into the Atlas.

A domain's rules/atlas/.../<domain>/search.py wrapper calls main(folder).
The worker checks proposals in scratch space; its parent publishes at most
one validated new JSON into --out, never modifies an existing rule, and
kills the whole search process tree at the requested wall-clock deadline.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import build_atlas as atlas
import family_checks
import family_search as fs
from rule_io import _Number, load_rule, write_rule
from rule_paths import path_identity, family_directory, domain_directory

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "rules"
CHECKPOINT = "checkpoint"
EMBEDDED = frozenset(("embedded", "symmetric_embedded"))


def identify(folder):
    """Infer a canonical own family and logical domain from the wrapper."""
    folder = Path(folder).resolve()
    relative = folder.relative_to(ROOT).as_posix()
    identity = path_identity(relative + "/search.py")
    family, domain, _ = identity
    canonical = family_directory(RULES, family)
    if domain_directory(RULES, family, domain).resolve() != folder:
        raise ValueError(f"not a canonical domain search folder: {folder}")
    meta = json.loads((canonical / "family.json").read_text(encoding="utf-8"))
    if meta.get("role") not in ("own", "pi", "po") or meta.get("id") != family:
        raise ValueError("domain search requires an Atlas-owned family")
    if domain not in fs.DOMAINS.get(family, ()):
        raise ValueError(f"Search is disabled for {family}/{domain}")
    return family, domain, canonical


def ensure_supported(family, domain, degree):
    """Distinguish unavailable solvers from a numerical search that missed."""
    from search_plan import FAMILIES, meaningful, solver_available
    category = next((name for name, fid in FAMILIES.items() if fid == family), None)
    if domain in ("interval", "line_gauss"):
        raise ValueError("the interval is excluded from numerical searches")
    if category is not None:
        if not meaningful(category, domain, degree):
            raise ValueError(f"{family}/{domain} degree {degree} is not a meaningful search target")
        if not solver_available(category, domain, degree):
            raise ValueError(f"no implemented solver for {family}/{domain} degree {degree}")
    elif family == "boundary_collocated_recursive" and domain in fs.FOUR_D and degree > fs.COLLOCATED_4D_MAX_DEGREE:
        raise ValueError(f"no implemented solver for {family}/{domain} degree {degree}")


def cost(rule, family):
    """Count distinct evaluations, including lower-only embedded nodes."""
    count = int(rule["points"])
    if family in EMBEDDED:
        count += len(rule["embedding"].get("extra_nodes", []))
    return count


def improvement_cap(folder, domain, family, degree, requested):
    """An existing same-degree rule is a strict, not inclusive, incumbent."""
    cap = requested
    for row in fs.catalog(folder, domain):
        if row.degree != degree:
            continue
        count = row.count
        if family in EMBEDDED:
            count = cost(load_rule(row.path), family)
        cap = min(cap, count - 1)
    return cap


def wrapper_command(folder, options):
    script = folder.relative_to(ROOT).as_posix() + "/search.py"
    command = shlex.join([
        "python", script, "--degree", str(options.degree), "--max-points",
        str(options.max_points), "--seconds", str(options.seconds), "--seed",
        str(options.seed), "--tries", str(options.tries), "--out", "results",
    ])
    return script, command


def unused_id(rule, domain_folder, out):
    """An embedded improvement may have the same upper node count/ID."""
    base = rule["id"]
    if not (domain_folder / (base + ".json")).exists() and not (out / (base + ".json")).exists():
        return base
    if base.rsplit("-", 1)[-1].islower():
        base = base.rsplit("-", 1)[0]
    for suffix in "abcdefghijklmnopqrstuvwxyz":
        identifier = base + "-" + suffix
        if not (domain_folder / (identifier + ".json")).exists() and not (out / (identifier + ".json")).exists():
            return identifier
    raise FileExistsError("no unused rule identifier")


def checkpoint_rule(path, target, folder, domain, family, cap, degree, options):
    # Preserve exact decimal number tokens, including literal literature copies.
    rule = load_rule(path, parse_float=_Number)
    if rule["degree"] != degree or rule["domain"] != domain or rule["family"] != family:
        raise ValueError("worker emitted a different domain, family or degree")
    if cost(rule, family) > cap:
        return
    # Exact copies must retain source provenance (including replay script
    # and seed). The request ledger already records this search's seed and
    # budget; rewriting the source replay metadata invalidates the copy.
    if not rule.get("copied_from"):
        script, command = wrapper_command(options.folder, options)
        previous = rule.get("reproduce") or {}
        prefix = previous.get("command")
        if prefix:
            command = prefix if command in prefix else prefix + " && " + command
        old_seed = previous.get("seed")
        if old_seed is None:
            seed = options.seed
        elif isinstance(old_seed, list):
            seed = old_seed if options.seed in old_seed else [*old_seed, options.seed]
        elif old_seed == options.seed:
            seed = old_seed
        else:
            seed = [old_seed, options.seed]
        rule["reproduce"] = dict(script=script, seed=seed, command=command)
    # A worker is only allowed to emit proposed rules; CI certifies them.
    rule["status"] = "proposed"
    # Write atomically so terminating the worker leaves its last good file.
    tmp = target.with_suffix(".tmp")
    write_rule(tmp, rule)
    os.replace(tmp, target)


class CheckpointSearch(fs.Search):
    def __init__(self, folder, domain, degree, options, scratch, request):
        super().__init__(folder, domain, degree, options, scratch)
        self.request = request

    def consider(self, path):
        old = self.best
        old_count = self.count
        old_lower = getattr(self, "embedded_lower_count", None)
        super().consider(path)
        # Some specialists reuse the same filename for a better embedded
        # lower pair, hence compare cost as well as path identity.
        if self.best is not None and (
            self.best != old or self.count != old_count
            or getattr(self, "embedded_lower_count", None) != old_lower
        ):
            checkpoint_rule(
                self.best, self.tmp / CHECKPOINT, self.folder, self.dom, self.family,
                self.max_points, self.n, self.request,
            )


def worker(options, scratch):
    family, domain, folder = identify(options.folder)
    ensure_supported(family, domain, options.degree)
    cap = improvement_cap(folder, domain, family, options.degree, options.max_points)
    if cap < 1:
        print("No smaller admissible same-degree count.", flush=True)
        return 0
    script, command = wrapper_command(options.folder, options)
    search_options = argparse.Namespace(
        seed=options.seed, tries=options.tries, timeout=options.seconds,
        max_points=cap, deadline=time.monotonic()+max(.25, options.seconds*.90),
        max_dense_elements=None, author="Cubature Atlas numerical search",
        solver="auto", starter="auto", planned_estimate=None,
        strict_runtime=True, reproduce_script=script, reproduce_command=command,
    )
    job = CheckpointSearch(folder, domain, options.degree, search_options, scratch, options)
    print(f"{family}/{domain} degree={options.degree} estimate={job.start} maximum={cap}", flush=True)
    job.solve()
    return 0


def terminate_tree(process):
    """Terminate a worker and its external solver descendants."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


def validate_and_publish(folder, scratch, options):
    family, domain, canonical = identify(folder)
    checkpoint = scratch / CHECKPOINT
    if not checkpoint.is_file():
        return None
    rule = load_rule(checkpoint, parse_float=_Number)
    cap = improvement_cap(canonical, domain, family, options.degree, options.max_points)
    if (rule["family"], rule["domain"], rule["degree"]) != (family, domain, options.degree):
        raise ValueError("checkpoint identity disagrees with request")
    if cost(rule, family) > cap:
        print("Checked candidate is no longer a point-count improvement.", flush=True)
        return None
    rule["id"] = unused_id(rule, folder, options.out)
    candidate = scratch / (rule["id"] + ".json")
    write_rule(candidate, rule)
    check = runpy.run_path(str(canonical / "check.py"))["check"]
    family_checks.check_file(canonical, candidate, check)
    options.out.mkdir(parents=True, exist_ok=True)
    destination = options.out / candidate.name
    # Exclusive publication even if another search finishes concurrently.
    with tempfile.NamedTemporaryFile(dir=options.out, prefix=".candidate-", delete=False) as target:
        temp = Path(target.name)
        try:
            with candidate.open("rb") as source:
                shutil.copyfileobj(source, target)
            target.flush()
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.link(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return destination


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree", type=fs.positive, required=True)
    p.add_argument("--max-points", type=fs.positive, required=True)
    p.add_argument("--seconds", type=fs.positive, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tries", type=fs.positive, default=4)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(folder, argv=None):
    """Search one requested degree with a strict inclusive node cap."""
    p = parser()
    options = p.parse_args(argv)
    options.folder = Path(folder).resolve()
    options.output_argument = options.out
    options.out = options.out.resolve()
    if not 0 <= options.seed < 2**32:
        p.error("seed must be in [0, 2**32)")
    try:
        family, domain, _ = identify(options.folder)
        ensure_supported(family, domain, options.degree)
    except ValueError as error:
        p.error(str(error))
    if options.out.is_relative_to(RULES):
        p.error("--out must be outside rules/; the search does not publish to the Atlas")
    with tempfile.TemporaryDirectory(prefix="atlas-domain-search-") as directory:
        scratch = Path(directory)
        args = [
            sys.executable, str(Path(__file__).resolve()), "--worker", str(options.folder),
            str(scratch), "--degree", str(options.degree), "--max-points",
            str(options.max_points), "--seconds", str(options.seconds), "--seed",
            str(options.seed), "--tries", str(options.tries), "--out", str(options.output_argument),
        ]
        kwargs = dict(start_new_session=True) if os.name != "nt" else dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        process = subprocess.Popen(args, **kwargs)
        try:
            status = process.wait(timeout=options.seconds)
        except subprocess.TimeoutExpired:
            terminate_tree(process)
            status = 0
            print("Requested search time exhausted.", flush=True)
        except BaseException:
            terminate_tree(process)
            raise
        if status != 0:
            print(f"Search worker failed (exit {status}).", file=sys.stderr)
            return status or 1
        found = validate_and_publish(options.folder, scratch, options)
        print(found if found else "No valid candidate found.", flush=True)
        return 0


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] != "--worker":
        raise SystemExit("Run a canonical domain search.py wrapper.")
    args = parser().parse_args(sys.argv[4:])
    args.folder = Path(sys.argv[2]).resolve()
    args.output_argument = args.out
    args.out = args.out.resolve()
    sys.exit(worker(args, Path(sys.argv[3])))
