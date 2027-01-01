"""Run explicitly requested domain searches and stage a data-only PR follow-up.

Read search.jsonl files changed relative to the test merge base. A requested
row becomes searched only after its bounded search completes. Store only the
current request per degree; result lists relative rule filenames, or [] if
there was no new rule. No repository files are changed by this program.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

from rule_paths import ATLAS_FOLDERS, domain_directory, path_identity
from search_request_schema import RULE_FILENAME, validate_ledger, parse_ledger, dump_ledger

ROOT = Path(__file__).resolve().parents[1]
EMPTY = []
EMBEDDED = {"embedded", "symmetric_embedded"}


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


def ledger_path(root, name):
    family, domain, filename = path_identity(name)
    if filename != "search.jsonl" or family not in ATLAS_FOLDERS or domain in ("interval", "line_gauss"):
        raise ValueError(f"not an Atlas search ledger: {name}")
    folder = domain_directory(root / "rules", family, domain)
    if folder / "search.jsonl" != root / name:
        raise ValueError(f"not a canonical search ledger: {name}")
    for path in (root / name, folder / "search.py"):
        if not path.is_file() or path.is_symlink() or path.resolve() != path:
            raise ValueError(f"missing regular Atlas search input: {path}")
    return family, domain, folder


def changed_ledgers(root, base):
    git(root, "rev-parse", "--verify", base + "^{commit}")
    names = git(root, "diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--", "rules/atlas")
    for raw in names.split(b"\0"):
        if not raw:
            continue
        name = raw.decode("utf8")
        if not name.endswith("/search.jsonl"):
            continue
        if not (root / name).is_file():
            raise ValueError(f"search ledger removed: {name}")
        yield name


def read_base(root, base, name):
    if not git(root, "ls-tree", base, "--", name).strip():
        return EMPTY
    return parse_ledger(git(root, "show", f"{base}:{name}").decode("utf8"))


def pending(root, base):
    """Validate the entire input before starting any expensive fit."""
    for name in sorted(changed_ledgers(root, base)):
        family, domain, folder = ledger_path(root, name)
        old = {row["degree"]: row for row in validate_ledger(read_base(root, base, name))}
        rows = parse_ledger((root / name).read_text(encoding="utf8"))
        if not set(old) <= {row["degree"] for row in rows}:
            raise ValueError(f"search ledger removes degrees: {name}")
        for row in rows:
            # Completed rows may be manually left alone, or may be outcomes
            # from an earlier CI writeback on this same PR. Do not retry them.
            if row["seed"] >= 2**32:
                raise ValueError(f"seed must be in [0, 2**32): {name}")
        if any(row["status"] == "requested" for row in rows):
            yield name, family, domain, folder, rows


def search(folder, row, out):
    cmd = [sys.executable, str(folder / "search.py"), "--degree", str(row["degree"]),
           "--max-points", str(row["max_points"]), "--seconds", str(row["seconds"]),
           "--seed", str(row["seed"]), "--out", str(out)]
    # The domain wrapper owns process-tree timeout/checkpoint handling. A
    # nonzero exit is a technical failure, not a completed numerical miss.
    subprocess.run(cmd, check=True, cwd=ROOT, timeout=row["seconds"] + 90)


def new_rules(out, folder, family, domain, row):
    for path in sorted(out.iterdir()):
        if not path.is_file() or path.is_symlink() or not RULE_FILENAME.fullmatch(path.name):
            raise ValueError(f"unexpected search output: {path.name}")
        rule = json.loads(path.read_text(encoding="utf8"))
        if (rule.get("id"), rule.get("family"), rule.get("domain"), rule.get("degree"), rule.get("status")) != (
                path.stem, family, domain, row["degree"], "proposed"):
            raise ValueError(f"search emitted a rule outside the request: {path.name}")
        count = len(rule["nodes"])
        if count != rule["points"]:
            raise ValueError(f"invalid node count: {path.name}")
        if family in EMBEDDED:
            count += len(rule["embedding"].get("extra_nodes", []))
        if not 0 < count <= row["max_points"]:
            raise ValueError(f"search candidate exceeds the requested maximum: {path.name}")
        if (folder / path.name).exists():
            raise ValueError(f"search attempted to overwrite a rule: {path.name}")
        yield path


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def run_requests(root, base, output, runner=search, run_id=None):
    root = Path(root).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(root / "rules"):
        raise ValueError("output directory must be outside rules/")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    paths = set()
    def manifest():
        write_json(output / "manifest.json", {"files": sorted(paths)})
    manifest()
    jobs = list(pending(root, base))
    errors = []
    for name, family, domain, folder, rows in jobs:
        for row in rows:
            if row["status"] != "requested":
                continue
            original = dict(row)
            written = []
            try:
                print(f"{family}/{domain}: degree {row['degree']}, max {row['max_points']}, {row['seconds']} s, seed {row['seed']}", flush=True)
                with tempfile.TemporaryDirectory(prefix="atlas-request-") as temp:
                    directory = Path(temp)
                    started = monotonic()
                    runner(folder, row, directory)
                    elapsed = round(monotonic() - started, 3)
                    candidates = list(new_rules(directory, folder, family, domain, row))
                    # No more than one candidate per request from the current
                    # wrapper; list format also allows future multi-rule fits.
                    result = [p.name for p in candidates]
                    for p in candidates:
                        relative = (folder / p.name).relative_to(root).as_posix()
                        dest = output / "files" / relative
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with dest.open("xb") as handle:
                            handle.write(p.read_bytes())
                        written.append((relative, dest))
                row["status"] = "searched"
                row["result"] = result
                if run_id is not None:
                    row["run_id"] = run_id
                row["result_seconds"] = elapsed
                validate_ledger(rows)
                dest = output / "files" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".jsonl.tmp")
                tmp.write_text(dump_ledger(rows), encoding="utf8")
                tmp.replace(dest)
                paths.update(relative for relative, _ in written)
                paths.add(name)
                manifest()
                print(f"Completed in {elapsed:.3f} s: {result}", flush=True)
            except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
                row.clear()
                row.update(original)
                for relative, dest in written:
                    paths.discard(relative)
                    dest.unlink(missing_ok=True)
                errors.append(f"{name} degree {row['degree']}: {error}")
                # Other independent requested degrees can still complete; the
                # failed row remains requested, so Auto-Merge stays blocked.
                print(errors[-1], file=sys.stderr, flush=True)
    print(f"{len(paths)} updated files; {len(errors)} technical failures", flush=True)
    return int(bool(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args(argv)
    run = os.environ.get("GITHUB_RUN_ID")
    try:
        return run_requests(ROOT, options.base, options.output_dir,
                            run_id=int(run) if run is not None else None)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
