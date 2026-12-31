"""Daily cleanup: delete own atlas rules that a better rule of the same family makes unnecessary.

Rules (AGENTS.md, decisions of the maintainer):
- Only rules below rules/atlas are candidates, and only within one directory (one family) and one domain.
- A rule X is superseded by a rule R of the same family and domain if
  - R has the same degree and fewer nodes, or the same nodes and a strictly smaller sum of squared weights, or
  - R has a higher degree and at most as many nodes (cross-degree).
- Only the own directory counts: a PO rule is not removed because of a PI rule in another directory.
- Only rules below rules/literature are never removed; a rule below rules/atlas is removed even if it comes
  from the literature, when a better rule lies in the same directory.
- No degree cell may lose its last rule (family, domain, degree).
- A rule that is the only one with embedding / interpolation in its domain and degree is kept.
- Rules touched by an open pull request are kept for now.
- Tests must not load atlas rules directly: they copy what they need to tests/fixtures (the cleanup does not
  look at tests; a red test in the cleanup pull request shows that one still does).
- When the source of a copy (copied_from) is removed, the copy loses its copied_from line and takes over
  source, license and reference of the source, so the provenance stays. The proof stays valid, its hash
  covers only domain, degree, quality, nodes and weights.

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
PROVENANCE_FIELDS = ("source", "license", "reference")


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
                "provenance": {k: data[k] for k in PROVENANCE_FIELDS if k in data},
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
        out = subprocess.check_output(
            ["gh", "api", "--paginate", "repos/{owner}/{repo}/pulls?state=open", "--jq", ".[].number"],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
        numbers = [int(n) for n in out.split()]
        paths = set()
        for number in numbers:
            out = subprocess.check_output(
                ["gh", "api", "--paginate", "repos/{owner}/{repo}/pulls/%d/files" % number, "--jq", ".[].filename"],
                cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
            paths.update(out.split())
        return paths
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return None


def superseder(x, kept, family_index):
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
    return best


def plan(rules, open_paths):
    candidates = [r for r in rules if r["own"]]
    family_index = defaultdict(list)
    cell_count = defaultdict(int)
    flag_count = defaultdict(int)
    for r in rules:
        if r["own"]:
            family_index[(r["family"], r["domain"])].append(r)
            cell_count[(r["family"], r["domain"], r["degree"])] += 1
        for flag in ("emb", "interp"):
            if r[flag]:
                flag_count[(flag, r["domain"], r["degree"])] += 1
    kept = {r["id"] for r in candidates}
    removed, skipped = [], []
    # Process the clearly worst rules first (most nodes), so chains resolve to the best rule.
    for x in sorted(candidates, key=lambda r: (-r["n"], r["id"])):
        sup = superseder(x, kept, family_index)
        if sup is None:
            continue
        why = None
        if open_paths is not None and x["path"] in open_paths:
            why = "touched by an open pull request"
        elif cell_count[(x["family"], x["domain"], x["degree"])] <= 1:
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


def detach_copies(rules, removed):
    """Remove copied_from from copies of removed rules and keep the provenance of the source in the copy."""
    gone = {x["id"]: x for x, _, _ in removed}
    changed = []
    for r in rules:
        if not r["own"] or not r["copied_from"] or r["id"] in gone:
            continue
        src = gone.get(os.path.basename(r["copied_from"])[:-5])
        if src is None:
            continue
        path = os.path.join(ROOT, r["path"])
        with open(path, encoding="utf8") as fh:
            lines = fh.read().split("\n")
        data = json.loads("\n".join(lines))
        lines = [ln for ln in lines if not ln.startswith(' "copied_from"')]
        extra = [' %s: %s,' % (json.dumps(k), json.dumps(v, ensure_ascii=False))
                 for k, v in src["provenance"].items() if k not in data]
        at = next(i for i, ln in enumerate(lines) if ln.startswith(' "method"'))
        lines[at:at] = extra
        with open(path, "w", encoding="utf8", newline="") as fh:
            fh.write("\n".join(lines))
        changed.append((r, src))
    return changed


def short(rule):
    """Path of the rule file below rules/atlas."""
    return rule["path"][len("rules/atlas/"):]


def report(removed, skipped, open_paths):
    lines = ["Removes %d own rules that a rule of the same family makes unnecessary." % len(removed), ""]
    if open_paths is None:
        lines += ["Warning: open pull requests could not be read, rules touched by them were not excluded.", ""]
    lines += ["| removed | superseded by | reason |", "|---|---|---|"]
    for x, r, reason in sorted(removed, key=lambda t: t[0]["path"]):
        lines.append("| `%s` (%d nodes) | `%s` (%d nodes) | %s |" % (short(x), x["n"], short(r), r["n"], reason))
    if skipped:
        lines += ["", "Superseded but kept (%d):" % len(skipped), "", "| kept | superseded by | why kept |", "|---|---|---|"]
        for x, r, why in sorted(skipped, key=lambda t: t[0]["path"]):
            lines.append("| `%s` | `%s` | %s |" % (short(x), short(r), why))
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
        for r, src in detach_copies(load_rules(), removed):
            print("detached %s from %s" % (r["id"], src["id"]), file=sys.stderr)
    print("removed %d, kept despite supersession %d" % (len(removed), len(skipped)), file=sys.stderr)


if __name__ == "__main__":
    main()
