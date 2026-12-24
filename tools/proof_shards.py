"""CI orchestration only: partition and combine the existing interval verifier.

No numerical checks are implemented here. Every full checker-change PR invokes
verify_rigorous.py with exactly its former full-run options on disjoint lists
of the same rule files. The final gate checks completeness and content identity.
"""

import argparse
import heapq
import json
import math
from pathlib import Path
import subprocess
import sys

from rule_io import content_sha, smallest_first


CHECKER_FILES = (
    "tools/verify_rigorous.py", "tools/newton_cotes.py",
    "tools/atlas_symmetry.py", "tools/rule_io.py",
)
VERIFIER = "tools/verify_rigorous.py"


def git_head(root):
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()


def classify(root, event):
    if event == "workflow_dispatch":
        return "normal"
    if event != "pull_request":
        raise ValueError(f"unexpected workflow event: {event}")
    result = subprocess.run(
        ["git", "diff", "--quiet", "HEAD^1", "HEAD", "--", *CHECKER_FILES],
        cwd=root, check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git diff failed ({result.returncode})")
    return "full" if result.returncode == 1 else "normal"


def inventory(root):
    # Match verify_rigorous.all_rule_files(), not a broader recursive glob.
    return sorted(path.relative_to(root).as_posix()
                  for path in Path(root).glob("rules/*/*/*.json"))


def file_sha(root, path):
    return content_sha((Path(root) / path).read_bytes().decode("utf8"))


def estimate(root, path):
    # Past times are scheduling hints ONLY. Missing/bad timing cannot skip a
    # rule or change any verdict. A default reserves time for new rules.
    try:
        proof = json.loads((Path(root) / path).with_suffix(".proof").read_text())
        seconds = float(proof["seconds"])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("bad prior timing")
        return max(1., seconds)
    except (OSError, ValueError, TypeError, KeyError):
        return 120.


def partition(costs, shards):
    """Longest-processing-time greedy bin packing, deterministic ties."""
    if not costs or shards <= 0:
        raise ValueError("full proof plan must include nonempty shards")
    count = min(shards, len(costs))
    bins = [[] for _ in range(count)]
    heap = [(0., i) for i in range(count)]
    heapq.heapify(heap)
    for path, cost in sorted(costs.items(), key=lambda item: (-item[1], item[0])):
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError(f"invalid cost: {path}")
        load, i = heapq.heappop(heap)
        bins[i].append(path)
        heapq.heappush(heap, (load + cost, i))
    return [sorted(paths) for paths in bins]


def make_plan(root, shards=24):
    root = Path(root)
    paths = inventory(root)
    costs = {path: estimate(root, path) for path in paths}
    bins = partition(costs, shards)
    return {
        "head": git_head(root),
        "shards": [
            {"id": i, "files": paths,
             "estimated_seconds": round(sum(costs[p] for p in paths), 2)}
            for i, paths in enumerate(bins)
        ],
    }


def validate_plan(root, plan):
    if plan["head"] != git_head(root):
        raise ValueError("plan refers to a different checkout")
    shards = plan["shards"]
    if not shards or [s["id"] for s in shards] != list(range(len(shards))):
        raise ValueError("missing or irregular shard IDs")
    paths = []
    for shard in shards:
        if not shard["files"] or not all(isinstance(f, str) for f in shard["files"]):
            raise ValueError("empty or malformed shard")
        paths.extend(shard["files"])
    if sorted(paths) != inventory(root):
        raise ValueError("plan does not cover each current rule exactly once")
    return shards


def run_shard(root, plan, shard_id, report, summary):
    shards = validate_plan(root, plan)
    if not 0 <= shard_id < len(shards):
        raise ValueError("unknown shard")
    # Explicit nonempty argument list: omission would make the verifier
    # silently run every rule on this runner. Keep the former full-run flags.
    args = [sys.executable, VERIFIER, "--jobs", "0", "--fail-fast",
            "--report", str(Path(report).resolve()),
            "--summary", str(Path(summary).resolve()), *shards[shard_id]["files"]]
    subprocess.run(args, cwd=root, check=True)


def collect(root, plan, reports):
    shards = validate_plan(root, plan)
    reports = Path(reports)
    expected = {f"report-{s['id']}.json" for s in shards}
    report_paths = list(reports.glob("*.json"))
    if {p.name for p in report_paths} != expected:
        raise ValueError("missing or unexpected shard report")
    merged = []
    for shard in shards:
        path = reports / f"report-{shard['id']}.json"
        report = json.loads(path.read_text())
        if report.get("tool") != VERIFIER or not isinstance(report.get("rules"), list):
            raise ValueError(f"malformed report: {path}")
        rows = report["rules"]
        if sorted(row["file"] for row in rows) != sorted(shard["files"]):
            raise ValueError(f"missing, duplicate or unexpected rule in {path}")
        for row in rows:
            name = row["file"]
            if row["sha"] != file_sha(root, name):
                raise ValueError(f"wrong content SHA: {name}")
            # Existing all-rule checker-change path is non-strict: stored
            # failure is fatal, existence failure is recorded but not fatal.
            if row.get("ok_stored") is not True or type(row.get("ok_exist")) is not bool:
                raise ValueError(f"failed stored verdict or malformed verdict: {name}")
            if not isinstance(row.get("stored"), dict) or not isinstance(row.get("exist"), dict):
                raise ValueError(f"malformed proof details: {name}")
        merged.extend(rows)
    # The current full verifier reports rules in smallest-first order.
    by_file = {row["file"]: row for row in merged}
    return {"tool": VERIFIER, "rules": [by_file[name] for name in smallest_first(by_file)]}


def gate(mode, plan, normal, full, updates, event):
    if plan != "success":
        raise ValueError(f"proof planning did not succeed: {plan}")
    if mode == "normal" and normal == "success" and full == "skipped":
        if event == "pull_request" and updates in ("true", "false"):
            return updates
        if event == "workflow_dispatch" and updates == "":
            return "false"
        raise ValueError(f"invalid normal proof update output/event: {updates}/{event}")
    if event == "pull_request" and mode == "full" and normal == "skipped" and full == "success":
        if updates:
            raise ValueError("unexpected normal proof update output in full run")
        return "false"
    raise ValueError(f"proof branch did not succeed: {mode}, normal={normal}, full={full}")


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--event", required=True)
    p.add_argument("--shards", type=int, default=24)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p = sub.add_parser("run")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--shard", required=True, type=int)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--summary", required=True, type=Path)
    p = sub.add_parser("collect")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--reports", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    p = sub.add_parser("gate")
    p.add_argument("--event", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--plan-result", required=True)
    p.add_argument("--normal-result", required=True)
    p.add_argument("--full-result", required=True)
    p.add_argument("--has-updates", default="")
    p.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    if args.command == "plan":
        mode = classify(args.root, args.event)
        matrix = [0]  # nonempty expression even when the matrix job is skipped
        if mode == "full":
            plan = make_plan(args.root, args.shards)
            validate_plan(args.root, plan)
            write_json(args.manifest, plan)
            matrix = [s["id"] for s in plan["shards"]]
            print(f"planned {len(matrix)} shards for {len(inventory(args.root))} rules")
            for shard in plan["shards"]:
                print(f"shard {shard['id']}: {len(shard['files'])} rules, "
                      f"estimated {shard['estimated_seconds'] / 3600:.2f} h")
        with args.output.open("a") as fh:
            print(f"mode={mode}", file=fh)
            print("matrix=" + json.dumps(matrix), file=fh)
    elif args.command == "run":
        run_shard(args.root, json.loads(args.manifest.read_text()), args.shard,
                  args.report, args.summary)
    elif args.command == "collect":
        merged = collect(args.root, json.loads(args.manifest.read_text()), args.reports)
        write_json(args.report, merged)
        print(f"verified complete reports for {len(merged['rules'])} exact rule files")
    else:
        updates = gate(args.mode, args.plan_result, args.normal_result,
                       args.full_result, args.has_updates, args.event)
        with args.output.open("a") as fh:
            print(f"has_updates={updates}", file=fh)


if __name__ == "__main__":
    main()
