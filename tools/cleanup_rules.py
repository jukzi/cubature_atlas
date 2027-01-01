"""Daily cleanup: delete own atlas rules that a better rule of the same family makes unnecessary.

Rules (AGENTS.md, decisions of the maintainer):
- Only rules below rules/atlas are candidates, and only within one directory (one family) and one domain.
- A rule X is superseded by a rule R of the same family and domain if
  - R has the same degree and fewer nodes, or the same nodes and a strictly smaller sum of squared weights, or
  - R has a higher degree and at most as many nodes (cross-degree).
- Only the own directory counts: a PO rule is not removed because of a PI rule in another directory.
- Only rules below rules/literature are never removed; a rule below rules/atlas is removed even if it comes
  from the literature, when a better rule lies in the same directory.
- A rule that is the only one with embedding / interpolation in its domain and degree is kept.
- Rules touched by an open pull request are kept for now.
- A fully symmetric rule in an asym family is kept if it would improve or fill its sym counterpart.
  PI rules can also improve sym/PI. Report pending exact-copy candidates instead of deleting them;
  copy via the normal rule PR and proof pipeline before the next cleanup.
- Move a superseded rule which strictly improves another eligible symmetric,
  embedded or interpolation family in a separate rule PR. Preserve exact
  coordinates, weights and provenance; use the standard copy/proof pipeline.
  Pure cleanup must exclude all sources reserved for those moves.

Default is a dry run; --apply deletes only redundant rules, --apply-moves creates separate exact-copy relocations.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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
                "locked": bool(data.get("locked")),
                "emb": (data.get("embedding") or {}).get("status") == "found",
                "interp": bool(data.get("interpolation")),
                "pair_cost": (data["points"] + len((data.get("embedding") or {}).get("extra_nodes", [])),
                              (data.get("embedding") or {}).get("points", float("inf"))),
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
                ["gh", "api", "--paginate", "repos/{owner}/{repo}/pulls/%d/files" % number, "--jq", ".[] | .filename, (.previous_filename // empty)"],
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
        if x["family"] in ("embedded", "symmetric_embedded"):
            if r["degree"] != x["degree"]:
                continue
            a = r.get("pair_cost", (r["n"], float("inf")))
            b = x.get("pair_cost", (x["n"], float("inf")))
            ok = a < b or (a == b and r["w2"] < x["w2"])
            reason = "same embedded degrees, fewer evaluations or lower nodes" if a < b else "same pair cost, smaller sum of w^2"
        elif r["degree"] == x["degree"]:
            ok = r["n"] < x["n"] or (r["n"] == x["n"] and r["w2"] < x["w2"])
            reason = "same degree, fewer nodes" if r["n"] < x["n"] else "same degree and nodes, smaller sum of w^2"
        else:
            ok = r["degree"] > x["degree"] and r["n"] <= x["n"]
            reason = "higher degree, at most as many nodes"
        if ok and (best is None or (r["n"], -r["degree"]) < (best[0]["n"], -best[0]["degree"])):
            best = (r, reason)
    return best

def symmetric_targets(rule):
    """Corresponding symmetric families for a candidate, using actual weighted symmetry."""
    parts = rule["path"].split("/")
    if parts[:3] != ["rules", "atlas", "asym"]:
        return []
    if rule["domain"] in ("interval", "line_gauss"):
        return []
    from atlas_symmetry import best_symmetric_rule
    from rule_io import load_rule
    data = load_rule(os.path.join(ROOT, rule["path"]))
    if not best_symmetric_rule(data):
        return []
    family = parts[3]
    targets = []
    if family == "embedded":
        from symmetric_embedding import is_symmetric_embedded
        if is_symmetric_embedded(data):
            targets.append(family)
    else:
        targets.append(family)
    if rule["quality"] == "PI" and family != "PI":
        targets.append("PI")
    return targets


def covers_symmetric(x, r, target):
    """A retained symmetric rule covers x's quality and count (equality is enough)."""
    if x["quality"] != r["quality"]:
        return False
    if target == "embedded":
        if r["degree"] != x["degree"]:
            return False
        a = r.get("pair_cost", (r["n"], float("inf")))
        b = x.get("pair_cost", (x["n"], float("inf")))
        return a < b or (a == b and r["w2"] <= x["w2"])
    if r["degree"] > x["degree"]:
        return r["n"] <= x["n"]
    return r["degree"] == x["degree"] and (
        r["n"] < x["n"] or (r["n"] == x["n"] and r["w2"] <= x["w2"]))


def symmetric_protection(x, kept, symmetric_index):
    """Keep the original until an equally good symmetric counterpart is retained."""
    for target in symmetric_targets(x):
        if not any(r["id"] in kept and covers_symmetric(x, r, target)
                   for r in symmetric_index[target, x["domain"]]):
            return "copy to sym/%s before deletion (no equally good retained rule)" % target
    return None


def plan(rules, open_paths):
    candidates = [r for r in rules if r["own"]]
    family_index = defaultdict(list)
    symmetric_index = defaultdict(list)
    flag_count = defaultdict(int)
    for r in rules:
        if r["own"]:
            family_index[(r["family"], r["domain"])].append(r)
            parts = r["path"].split("/")
            if parts[:3] == ["rules", "atlas", "sym"]:
                symmetric_index[parts[3], r["domain"]].append(r)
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
        if x.get("locked"):
            why = "locked rule"
        elif open_paths is not None and (x["path"] in open_paths or x["path"][:-5] + ".proof" in open_paths):
            why = "touched by an open pull request"
        else:
            for flag, label in (("emb", "embedded"), ("interp", "interpolation")):
                if x[flag] and flag_count[(flag, x["domain"], x["degree"])] <= 1:
                    why = "only %s rule of its degree" % label
        if why is None:
            why = symmetric_protection(x, kept, symmetric_index)
        if why:
            skipped.append((x, sup[0], why))
            continue
        kept.discard(x["id"])
        for flag in ("emb", "interp"):
            if x[flag]:
                flag_count[(flag, x["domain"], x["degree"])] -= 1
        removed.append((x, sup[0], sup[1]))
    return removed, skipped

def promotion_targets(x):
    """Eligible cross-family targets from the proved source, never guessed metadata."""
    from atlas_symmetry import best_symmetric_rule
    from rule_io import load_rule
    from prepare_pr_rules import has_matching_proof
    from symmetric_embedding import is_symmetric_embedded
    from add_interpolation import space_dimension
    from verify_embedding import valid_certificate
    from build_atlas import valid_interpolation
    if x["domain"] in ("interval", "line_gauss"):
        return []
    source = Path(ROOT) / x["path"]
    if not has_matching_proof(source):
        return []
    rule = load_rule(source)
    parts = x["path"].split("/")
    group, family = parts[2:4]
    full = best_symmetric_rule(rule)
    targets = set()
    if group == "asym" and full:
        for folder in symmetric_targets(x):
            targets.add(("sym", folder))
    if full and rule["quality"] == "PI":
        targets.add(("sym", "PI"))
    if rule["quality"] == "PI":
        e = rule.get("embedding") or {}
        if e.get("status") == "found" and e.get("quality") == "PI" and valid_certificate(rule, path=source):
            targets.add(("asym", "embedded"))
            if full and is_symmetric_embedded(rule):
                targets.add(("sym", "embedded"))
        info = rule.get("interpolation")
        if (valid_interpolation(info) and info["degree"] == rule["degree"]
                and rule["points"] == space_dimension(rule["domain"], rule["degree"])):
            targets.add(("asym", "interpolation"))
            if full:
                targets.add(("sym", "interpolation"))
    targets.discard((group, family))
    # A PO rule must still meet the destination's point-saving condition.
    if ("sym", "PO") in targets:
        from family_checks import beats_pi
        try:
            beats_pi(rule)
        except ValueError:
            targets.discard(("sym", "PO"))
    return sorted(targets)


def target_cost(rule, target):
    if target == "embedded":
        return (*rule["pair_cost"], rule["w2"])
    return (rule["n"], rule["w2"])


def plan_moves(rules, removed, skipped, open_paths):
    """Select the best strictly improving promotion per destination cell.

    A source is only moved if its original family already has a superseder.
    Open-PR destinations reserve their source instead of allowing deletion.
    """
    index = defaultdict(list)
    for r in rules:
        if r["own"]:
            parts = r["path"].split("/")
            index[parts[2], parts[3], r["domain"]].append(r)
    best = {}
    reserved = set()
    for x, superseding, reason in removed + skipped:
        if x.get("locked") or (open_paths is not None and (x["path"] in open_paths or x["path"][:-5] + ".proof" in open_paths)):
            continue
        if reason == "touched by an open pull request":
            continue
        targets = promotion_targets(x)
        if reason.startswith("only embedded") and not any(f == "embedded" for _, f in targets):
            continue
        if reason.startswith("only interpolation") and not any(f == "interpolation" for _, f in targets):
            continue
        for group, family in targets:
            if any(covers_symmetric(x, r, family) for r in index[group, family, x["domain"]]):
                continue
            folder = Path(ROOT) / "rules" / "atlas" / group / family
            if not (folder / "family.json").is_file():
                reserved.add(x["path"])
                continue
            meta = json.loads((folder / "family.json").read_text(encoding="utf8"))
            ident = x["id"].rsplit("-", 1)[0] + "-" + meta["tag"]
            path = (folder / x["path"].split("/")[4] / (ident + ".json")).relative_to(ROOT).as_posix()
            if open_paths is not None and (path in open_paths or path[:-5] + ".proof" in open_paths):
                reserved.add(x["path"])
                continue
            cell = (group, family, x["domain"], x["degree"])
            rank = target_cost(x, family)
            if cell not in best or rank < best[cell][0]:
                best[cell] = (rank, x, superseding, path, ident, meta["id"])
    moves = [entry[1:] for _, entry in sorted(best.items())]
    # If two destinations need the same source, relocate to both before deleting once.
    reserved.update(x["path"] for x, _, _, _, _ in moves)
    return moves, reserved


def move_report(moves):
    lines = ["Moves %d rule(s) to improving families; exact nodes and weights unchanged." % len(moves), "",
             "| source | destination | superseded in original family by |", "|---|---|---|"]
    for x, r, path, _, _ in moves:
        lines.append("| `%s` | `%s` | `%s` |" % (short(x), path[len("rules/atlas/"):], short(r)))
    return "\n".join(lines) + "\n"


def apply_moves(moves):
    """Write all exact copies, then remove each original once; CI will prove them."""
    from prepare_pr_rules import copy_rule_text
    prepared = []
    for x, _, path, ident, family_id in moves:
        source = Path(ROOT) / x["path"]
        target = Path(ROOT) / path
        text = copy_rule_text(source.read_text(encoding="utf8"), x["path"], ident, family_id)
        prepared.append((target, text, source))
    for target, text, _ in prepared:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf8")
        target.with_suffix(".proof").unlink(missing_ok=True)
    for source in {s for _, _, s in prepared}:
        source.unlink()
        source.with_suffix(".proof").unlink(missing_ok=True)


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
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="delete only redundant files")
    mode.add_argument("--apply-moves", action="store_true", help="relocate improving rules only")
    ap.add_argument("--report", help="write the markdown cleanup report to this file")
    ap.add_argument("--move-report", help="write the separate move report")
    ap.add_argument("--no-open-prs", action="store_true", help="do not ask GitHub for open pull requests")
    args = ap.parse_args()
    open_paths = None if args.no_open_prs else open_pr_paths()
    if (args.apply or args.apply_moves) and open_paths is None and not args.no_open_prs:
        ap.error("cannot read open pull requests; refusing to change rule files")
    rules = load_rules()
    removed, skipped = plan(rules, open_paths)
    moves, reserved = plan_moves(rules, removed, skipped, open_paths)
    skipped.extend((x, r, "reserved for separate move PR") for x, r, _ in removed if x["path"] in reserved)
    removed = [(x, r, why) for x, r, why in removed if x["path"] not in reserved]
    text = report(removed, skipped, open_paths)
    mt = move_report(moves)
    if args.move_report:
        Path(args.move_report).write_text(mt, encoding="utf8")
    elif not args.report:
        sys.stdout.write(mt)
    if args.apply_moves:
        apply_moves(moves)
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
