"""Classify data-only PR snapshots before expensive checkout and setup.

This never certifies a rule. Deferred build/family checks run on the next
commit containing terminal search rows and proof-ready rule data. Unknown or
mixed changes take the normal path; only same-repository CI calls this gate.
"""
import argparse
import json
import re
import subprocess

from search_request_schema import parse_ledger, RULE_FILENAME

PART = r"[A-Za-z0-9_-]+"
ATLAS_DIR = rf"rules/atlas/(?:sym|asym)/{PART}/{PART}"
LITERATURE_DIR = rf"rules/literature/[1-4]d/{PART}/(?:sym|asym|interpolation)/{PART}"
LEDGER = re.compile(ATLAS_DIR + r"/search\.jsonl")
RULE = re.compile(rf"(?:{ATLAS_DIR}|{LITERATURE_DIR})/(CA-[A-Za-z0-9_-]+)\.(json|proof)")


def git(*args):
    return subprocess.check_output(["git", *args])


def blob(commit, path):
    return git("show", f"{commit}:{path}").decode("utf8")


def exists(commit, path):
    # A tree lookup does not need to fetch the proof blob in a partial clone.
    return git("ls-tree", "-z", commit, "--", path).startswith(b"100644 blob ")


def pending_searches(base, head="HEAD"):
    """Read changed canonical ledgers even on mixed or fork PRs."""
    paths = git("diff", "--name-only", "--no-renames", "--diff-filter=AMT", "-z", base, head)
    pending = []
    for raw_path in paths.split(b"\0"):
        path = raw_path.decode("utf8")
        if not LEDGER.fullmatch(path):
            continue
        if not exists(head, path):
            raise ValueError("search ledger is not a regular file: " + path)
        for row in parse_ledger(blob(head, path)):
            if row["status"] == "requested":
                pending.append(f"{path}: degree {row['degree']}")
    return pending


def classify(base, head="HEAD"):
    raw = git("diff", "--raw", "--no-renames", "-z", base, head).split(b"\0")
    if raw.pop() != b"":
        raise ValueError("malformed Git diff")
    changes = []
    for meta, name in zip(raw[::2], raw[1::2], strict=True):
        path = name.decode("utf8")
        old, new, _, _, status = meta.removeprefix(b":").split()
        ledger = LEDGER.fullmatch(path)
        rule = RULE.fullmatch(path)
        if not ledger and (not rule or not RULE_FILENAME.fullmatch(rule[1] + ".json")):
            return "normal"
        if status not in (b"A", b"M", b"D") or old not in (b"000000", b"100644") or new not in (b"000000", b"100644"):
            return "normal"
        changes.append((path, bool(ledger), status))
    if not changes:
        return "normal"

    pending = False
    outcomes_only = True
    for path, ledger, status in changes:
        if not ledger:
            continue
        if status == b"D" or not exists(head, path.rsplit("/", 1)[0] + "/search.py"):
            raise ValueError("missing canonical search ledger or wrapper: " + path)
        old = parse_ledger(blob(base, path)) if status == b"M" else []
        rows = parse_ledger(blob(head, path))
        previous = {r["degree"]: r for r in old}
        if not previous.keys() <= {r["degree"] for r in rows}:
            raise ValueError("search ledger deletes degrees: " + path)
        if any(r["seed"] >= 2**32 for r in rows):
            raise ValueError("search seed is outside uint32 range: " + path)
        pending |= any(r["status"] == "requested" for r in rows)
        for row in rows:
            if row != previous.get(row["degree"]) and (row["status"] != "searched" or
                    row.get("result") or not row.get("run_id")):
                outcomes_only = False
    if pending:
        return "search_pending"
    if all(ledger for _, ledger, _ in changes) and outcomes_only:
        return "ledger_only"

    # No proof or a plainly proposed same-ID replacement: the interval job
    # must create the final snapshot. Do not fetch a full tree just to find it.
    paths = {path for path, _, _ in changes}
    for path, ledger, status in changes:
        if ledger or status == b"D" or not path.endswith(".json"):
            continue
        proof = path[:-5] + ".proof"
        if not exists(head, proof):
            return "rule_pending"
        if proof not in paths and json.loads(blob(head, path)).get("status") != "proven":
            return "rule_pending"
    return "normal"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--require-search-complete", action="store_true",
                        help="fail a PR check while any changed ledger has a requested row")
    args = parser.parse_args()
    if args.require_search_complete:
        pending = pending_searches(args.base)
        if pending:
            print("Requested searches must finish before merging:")
            for entry in pending:
                print("  " + entry)
            raise SystemExit(1)
        print("No outstanding requested searches in changed ledgers.")
    else:
        print("stage=" + classify(args.base))


if __name__ == "__main__":
    main()
