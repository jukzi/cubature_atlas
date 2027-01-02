"""Daily import: copy better literature rules into the atlas families.

For every atlas family (rules/atlas/*/*) and every domain and degree, a proven literature rule
(rules/literature/...) is copied into the family if it is better than the best rule the family has
for that domain, degree and quality, and if it really satisfies the conditions of the family:

- better means fewer nodes, or the same number of nodes and a strictly smaller sum of squared weights
  (AGENTS.md); a cell where the family has no rule of that degree and quality is filled;
- the conditions are those of the family's own check.py (symmetry, equal weights, theoretical density,
  boundary quadrature, embedding, quality, ...), applied to the copy under its new id; the name of the family is not enough;
- the copy is an exact copy (`copied_from` the literature file, nodes, weights, source, license and reference unchanged,
  see CONTRIBUTING.md and tools/prepare_pr_rules.py::copy_rule_text). The literature files themselves are never changed.
  CI writes the proof and the final metadata of the copy.

The job never deletes anything. Own rules that a copy makes superfluous are removed by tools/cleanup_rules.py,
which never removes copies (origin literature, copied_from, source, license, reference).

Default is a dry run that prints a markdown table; --apply writes the copies (and checks them with
prepare_pr_rules.validate_copied_rule against --base).
"""
import argparse
import importlib.util
import json
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import build_atlas as atlas  # noqa: E402
import family_checks  # noqa: E402
from rule_io import load_rule  # noqa: E402
from rule_paths import domain_directory, family_directories  # noqa: E402

ROOT = TOOLS.parent
RULES = ROOT / "rules"
CODE_DOMAIN = {code: dom for dom, code in atlas.SYM.items()}


def parse(path):
    m = atlas.ID_RE.match(Path(path).stem)
    if not m:
        return None
    return {"path": Path(path), "dom": CODE_DOMAIN[m[1]], "deg": int(m[2]), "n": int(m[3]), "q": m[4], "tag": m[5]}


def w2_of(path, cache={}):
    if path not in cache:
        rule = load_rule(path)
        cache[path] = sum(float(w) ** 2 for w in rule["weights"])
    return cache[path]


def key(entry):
    return (entry["n"], w2_of(entry["path"]))


def better(a, b):
    """a is better than b: fewer nodes, or equal nodes and a strictly smaller sum of squared weights."""
    if a["n"] != b["n"]:
        return a["n"] < b["n"]
    wa, wb = w2_of(a["path"]), w2_of(b["path"])
    return wa < wb * (1 - 1e-9)   # rounding noise is no improvement


def dominated(rules, c):
    """The family already has a rule that makes c unnecessary in the sense of tools/cleanup_rules.py
    (same degree and better, or a higher degree with at most as many nodes), so the cleanup would not
    be in conflict with this import."""
    for r in rules:
        if r["deg"] > c["deg"] and r["n"] <= c["n"]:
            return True
        if r["deg"] == c["deg"] and not better(c, r):
            return True
    return False


def already_copied(fam, lit):
    """The family already holds an exact copy of this literature rule."""
    src = lit["path"].relative_to(ROOT).as_posix()
    for r in fam["rules"]:
        if r["dom"] == lit["dom"] and r["deg"] == lit["deg"] and r["n"] == lit["n"]:
            try:
                if json.loads(r["path"].read_text(encoding="utf8")).get("copied_from") == src:
                    return True
            except (OSError, ValueError):
                pass
    return False


def atlas_families():
    out = []
    for family, folder in family_directories(RULES):
        folder = Path(folder)
        if not folder.is_relative_to(RULES / "atlas") or not (folder / "check.py").is_file():
            continue
        meta = json.loads((folder / "family.json").read_text(encoding="utf8"))
        spec = importlib.util.spec_from_file_location("check_" + family, folder / "check.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        files = [parse(p) for p in folder.glob("*/CA-*.json")]
        out.append({"id": family, "folder": folder, "meta": meta, "check": module.check,
                    "rules": [f for f in files if f]})
    return out


def literature_rules():
    out = []
    for path in sorted((RULES / "literature").rglob("CA-*.json")):
        entry = parse(path)
        if entry and entry["dom"] != "interval":
            proof = path.with_suffix(".proof")
            if proof.is_file():
                out.append(entry)
    return out


def copy_text(source, fam, new_id):
    from prepare_pr_rules import copy_rule_text
    raw = source["path"].read_text(encoding="utf8")
    rel = source["path"].relative_to(ROOT).as_posix()
    return copy_rule_text(raw, rel, new_id, fam["id"])


def passes_family(fam, source, new_id, tmp):
    """Apply the check of the family to the copy; return None if it passes, else the reason."""
    raw = source["path"].read_text(encoding="utf8")
    if json.loads(raw).get("status") != "proven":
        return "literature rule not proven"
    candidate = Path(tmp) / (new_id + ".json")
    candidate.write_text(copy_text(source, fam, new_id), encoding="utf8")
    try:
        family_checks.check_file(fam["folder"], candidate, fam["check"])
    except Exception as error:  # noqa: BLE001
        text = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        return text.split(".json: ", 1)[-1][:160]
    return None


def plan(only_family=None, only_domain=None, log=lambda *a: None):
    families = [f for f in atlas_families() if only_family in (None, f["id"])]
    lits = literature_rules()
    found, rejected = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for fam in families:
            fq = fam["meta"].get("quality")
            qualities = {fq} if fq else {r["q"] for r in fam["rules"]}
            current = defaultdict(list)
            by_domain = defaultdict(list)
            for r in fam["rules"]:
                current[(r["dom"], r["deg"], r["q"])].append(r)
                by_domain[r["dom"]].append(r)
            cells = defaultdict(list)
            for lit in lits:
                if lit["q"] in qualities and only_domain in (None, lit["dom"]):
                    cells[(lit["dom"], lit["deg"], lit["q"])].append(lit)
            for cell, cands in sorted(cells.items()):
                have = current.get(cell, [])
                best = min(have, key=key) if have else None
                good = [c for c in cands if (best is None or better(c, best)) and not dominated(by_domain[c["dom"]], c)
                        and not already_copied(fam, c)]
                if not good:
                    continue
                good.sort(key=key)
                for c in good:
                    new_id = "CA-%s-%02d-%d-%s-%s" % (atlas.SYM[c["dom"]], c["deg"], c["n"], c["q"], fam["meta"]["tag"])
                    why = passes_family(fam, c, new_id, tmp)
                    if why is None:
                        found.append({"fam": fam, "src": c, "id": new_id, "replaces": best, "cell": cell})
                        log("take", fam["id"], new_id, c["path"].name)
                        break
                    rejected.append((fam["id"], c["path"].name, why))
                    log("reject", fam["id"], c["path"].name, why)
    return found, rejected


def rel(p):
    return p.relative_to(RULES).as_posix() if p else None


def report(found, rejected, show_rejected=True):
    lines = ["Copies %d literature rules into atlas families (the literature files stay unchanged)." % len(found), "",
             "| new rule (path below rules/) | copy of | degree | nodes | sum w^2 | replaces / better than |",
             "|---|---|---|---|---|---|"]
    for f in sorted(found, key=lambda f: (f["fam"]["id"], f["cell"])):
        dest = domain_directory(RULES, f["fam"]["id"], f["cell"][0]) / (f["id"] + ".json")
        old = f["replaces"]
        lines.append("| `%s` | `%s` | %d | %d | %.6g | %s |" % (
            rel(dest), rel(f["src"]["path"]), f["cell"][1], f["src"]["n"], w2_of(f["src"]["path"]),
            ("`%s` (%d nodes, %.6g)" % (rel(old["path"]), old["n"], w2_of(old["path"]))) if old else "empty cell"))
    if show_rejected and rejected:
        counts = defaultdict(int)
        for fam, name, why in rejected:
            counts[(fam, re.sub(r"\(spread [^)]*\)|[0-9.]+e[-+]?[0-9]+", "", why).strip())] += 1
        lines += ["", "Literature rules that are better but do not meet the conditions of the family (%d):" % len(rejected), "",
                  "| family | reason | rules |", "|---|---|---|"]
        for (fam, why), n in sorted(counts.items()):
            lines.append("| %s | %s | %d |" % (fam, why.replace("|", "/"), n))
    return "\n".join(lines) + "\n"


def apply(found, base):
    from prepare_pr_rules import validate_copied_rule
    done, failed = [], []
    for f in found:
        dest_dir = domain_directory(RULES, f["fam"]["id"], f["cell"][0])
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / (f["id"] + ".json")
        old_text = dest.read_text(encoding="utf8") if dest.exists() else None
        old_proof = dest.with_suffix(".proof")
        old_proof_text = old_proof.read_text(encoding="utf8") if old_proof.exists() else None
        dest.write_text(copy_text(f["src"], f["fam"], f["id"]), encoding="utf8")
        try:
            validate_copied_rule(str(dest), base)
            if old_proof_text is not None:
                old_proof.unlink()   # the proof of the replaced rule does not fit; CI writes a new one
            done.append(f)
        except Exception as error:  # noqa: BLE001
            if old_text is None:
                dest.unlink()
            else:
                dest.write_text(old_text, encoding="utf8")
            failed.append((f["fam"]["id"], f["src"]["path"].name, "copy validation: " + str(error)[:160]))
    return done, failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the copies (default: dry run)")
    ap.add_argument("--base", default="origin/main", help="trusted revision for validating the copies (--apply)")
    ap.add_argument("--family")
    ap.add_argument("--domain")
    ap.add_argument("--report", help="write the markdown report to this file")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    log = (lambda *a: print(*a, file=sys.stderr, flush=True)) if args.verbose else (lambda *a: None)
    found, rejected = plan(args.family, args.domain, log)
    if args.apply:
        found, failed = apply(found, args.base)
        rejected += failed
    text = report(found, rejected)
    if args.report:
        Path(args.report).write_text(text, encoding="utf8")
    else:
        sys.stdout.write(text)
    print("copies %d, better but not eligible %d" % (len(found), len(rejected)), file=sys.stderr)
    if args.apply and found and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as fh:
            fh.write("count=%d\n" % len(found))


if __name__ == "__main__":
    main()
