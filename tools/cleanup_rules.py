"""Daily cleanup: delete own atlas rules that a better rule of the same family makes unnecessary.

Rules (AGENTS.md, decisions of the maintainer):
- Only rules below rules/atlas are candidates, and only within one directory (one family) and one domain.
- A rule X is superseded by a rule R of the same family and domain if
  - R has the same degree and fewer nodes, or the same nodes and a strictly smaller sum of squared weights, or
  - R has a higher degree and at most as many nodes (cross-degree).
- A PO rule is also superseded by a PI rule of ANY family, same domain and degree, with at most as many nodes.
- Literature rules and rules with source, license, reference or locked are never removed.
- Never removed: copy sources (copied_from of another rule), rules named in tests, tools, code or workflows,
  rules touched by an open pull request.
- No degree cell may lose its last rule (family, domain, degree), except PO cells.
- A rule that is the only one with embedding / interpolation in its domain and degree is kept.

Default is a dry run that prints a markdown table; --apply deletes the .json and .proof files.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ID_RE = re.compile(r"CA-[A-Za-z0-9]+-\d+-\d+-[A-Za-z0-9_-]+")
PROTECT_FIELDS = ("source", "license", "reference", "locked")
SCAN_DIRS = ("tests", "tools", "code", "code_gpu", ".github")


def load_rules():
    rules = []
    for pattern, own in (("rules/atlas/**/CA-*.json", True), ("rules/literature/**/CA-*.json", False)):
        for path in glob.glob(os.path.join(ROOT, pattern), recursive=True):
            with open(path, encoding="utf8") as fh:
                data = json.load(fh)
            weights = [row[-1] for row in data["nodes"]]
            rules.append({
                "id": data["id"], "path": os.path.relpath(path, ROOT).replace(os.sep, "/"), "own": own,
                "family": data["family"], "domain": data["domain"], "degree": data["degree"],
                "n": data["points"], "quality": data["quality"], "origin": data.get("origin"),
                "w2": sum(w * w for w in weights), "copied_from": data.get("copied_from"),
                "protected_field": any(k in data for k in PROTECT_FIELDS) or data.get("origin") == "literature",
                "emb": (data.get("embedding") or {}).get("status") == "found",
                "interp": bool(data.get("interpolation")),
            })
    return rules


def referenced_ids():
    """Rule ids named in tests, programs, code and workflows."""
    found = set()
    for d in SCAN_DIRS:
        for base, _, names in os.walk(os.path.join(ROOT, d)):
            for name in names:
                if name.endswith((".pyc", ".gz", ".npy", ".png")):
                    continue
                try:
                    with open(os.path.join(base, name), encoding="utf8") as fh:
                        found.update(ID_RE.findall(fh.read()))
                except (UnicodeDecodeError, OSError):
                    pass
    return found


def open_pr_paths():
    """Rule paths touched by open pull requests (needs the gh CLI and a token); None if unavailable."""
    try:
        numbers = json.loads(subprocess.check_output(
            ["gh", "api", "--paginate", "repos/{owner}/{repo}/pulls?state=open&per_page=100", "--jq", "[.[].number]"],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL).replace("][", ","))
        paths = set()
        for number in numbers:
            out = subprocess.check_output(
                ["gh", "api", "--paginate", "repos/{owner}/{repo}/pulls/%d/files?per_page=100" % number, "--jq", ".[].filename"],
                cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
            paths.update(out.split())
        return paths
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return None


def superseder(x, kept, family_index, pi_index):
    """Best kept rule that makes x unnecessary, with the reason, or None."""
    best = None
    for r in family_index[(x["family"], x["domain"])]:
        if r["id"] == x["id"] or r["id"] not in kept:
            continue
        if r["degree"] == x["degree"]:
            ok = r["n"] < x["n"] or (r["n"] == x["n"] and r["w2"] < x["w2"])
            reason = "same degree, fewer nodes" if r["n"] < x["n"] else "same degree and nodes, smaller sum of w^2"
        else:
            ok = r["degree"] > x["degree"] and r["n"] <= x["n"]
            reason = "higher degree, at most as many nodes"
        if ok and (best is None or (r["n"], -r["degree"]) < (best[0]["n"], -best[0]["degree"])):
            best = (r, reason)
    if best is None and x["quality"] == "PO":
        for r in pi_index[(x["domain"], x["degree"])]:
            if r["id"] in kept and r["n"] <= x["n"]:
                return r, "PI rule of the same degree with at most as many nodes"
    return best


def plan(rules, open_paths):
    refs = referenced_ids()
    sources = {os.path.basename(r["copied_from"])[:-5] for r in rules if r["copied_from"]}
    by_id = {r["id"]: r for r in rules}
    candidates = [r for r in rules if r["own"]]
    family_index = defaultdict(list)
    pi_index = defaultdict(list)
    cell_count = defaultdict(int)
    flag_count = defaultdict(int)
    for r in rules:
        if r["own"]:
            family_index[(r["family"], r["domain"])].append(r)
            cell_count[(r["family"], r["domain"], r["degree"])] += 1
        if r["quality"] == "PI":
            pi_index[(r["domain"], r["degree"])].append(r)
        for flag in ("emb", "interp"):
            if r[flag]:
                flag_count[(flag, r["domain"], r["degree"])] += 1
    kept = {r["id"] for r in candidates}
    removed, skipped = [], []
    # Process the clearly worst rules first (most nodes), so chains resolve to the best rule.
    for x in sorted(candidates, key=lambda r: (-r["n"], r["id"])):
        sup = superseder(x, kept, family_index, pi_index)
        if sup is None:
            continue
        why = None
        if x["protected_field"]:
            why = "literature or foreign rule"
        elif x["id"] in sources:
            why = "source of a copy"
        elif x["id"] in refs:
            why = "named in tests, programs or workflows"
        elif open_paths is not None and x["path"] in open_paths:
            why = "touched by an open pull request"
        elif x["quality"] != "PO" and cell_count[(x["family"], x["domain"], x["degree"])] <= 1:
            why = "last rule of its degree cell"
        else:
            for flag, label in (("emb", "embedded"), ("interp", "interpolation")):
                if x[flag] and flag_count[(flag, x["domain"], x["degree"])] <= 1:
                    why = "only %s rule of its degree" % label
        if why:
            skipped.append((x, sup[0], why))
            continue
        kept.discard(x["id"])
        cell_count[(x["family"], x["domain"], x["degree"])] -= 1
        for flag in ("emb", "interp"):
            if x[flag]:
                flag_count[(flag, x["domain"], x["degree"])] -= 1
        removed.append((x, sup[0], sup[1]))
    return removed, skipped


def report(removed, skipped, open_paths):
    lines = ["Removes %d own rules that a rule of the same family makes unnecessary." % len(removed), ""]
    if open_paths is None:
        lines += ["Warning: open pull requests could not be read, rules touched by them were not excluded.", ""]
    lines += ["| removed | superseded by | reason |", "|---|---|---|"]
    for x, r, reason in sorted(removed, key=lambda t: t[0]["id"]):
        lines.append("| `%s` (%d nodes) | `%s` (%d nodes) | %s |" % (x["id"], x["n"], r["id"], r["n"], reason))
    if skipped:
        lines += ["", "Superseded but kept (%d):" % len(skipped), "", "| kept | superseded by | why kept |", "|---|---|---|"]
        for x, r, why in sorted(skipped, key=lambda t: t[0]["id"]):
            lines.append("| `%s` | `%s` | %s |" % (x["id"], r["id"], why))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="delete the files (default: dry run)")
    ap.add_argument("--report", help="write the markdown report to this file")
    ap.add_argument("--no-open-prs", action="store_true", help="do not ask GitHub for open pull requests")
    args = ap.parse_args()
    open_paths = None if args.no_open_prs else open_pr_paths()
    removed, skipped = plan(load_rules(), open_paths)
    text = report(removed, skipped, open_paths)
    if args.report:
        with open(args.report, "w", encoding="utf8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    if args.apply:
        for x, _, _ in removed:
            for path in (x["path"], x["path"][:-5] + ".proof"):
                if os.path.exists(os.path.join(ROOT, path)):
                    os.remove(os.path.join(ROOT, path))
    print("removed %d, kept despite supersession %d" % (len(removed), len(skipped)), file=sys.stderr)


if __name__ == "__main__":
    main()
