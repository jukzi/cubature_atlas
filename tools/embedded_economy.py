"""Bound the total cost of new embedded pairs by independent proved rules."""
import json
from pathlib import Path

from rule_io import content_sha, unpack_rule

EMBEDDED = frozenset(("embedded", "symmetric_embedded"))
COMPATIBLE = {
    "PI": frozenset(("PI",)),
    "PO": frozenset(("PI", "PO")),
    "NI": frozenset(("PI", "NI")),
    "NO": frozenset(("PI", "PO", "NI", "NO")),
}


def independent_choices(rows, verified, domain, degree, upper_quality="PI",
                        lower_quality="PI", symmetric=False, exclude=None):
    """Return the two proved independently admissible (path, rule) choices.

    Rules exact at a higher degree satisfy the requested moments too. A
    dedicated embedded pair is not an independent baseline, and a proposed
    rule or misleading metadata cannot establish a bound.
    """
    if degree < 3 or upper_quality not in COMPATIBLE or lower_quality not in COMPATIBLE:
        return None
    target = ((degree, upper_quality), (degree-2, lower_quality))
    winners = [None, None]
    for key, path in sorted(rows, key=lambda row: (row[0][3], -row[0][2], str(row[1]))):
        family, dom, p, count, quality = key
        if dom != domain or family in EMBEDDED or path == exclude:
            continue
        eligible = [i for i, (q, required) in enumerate(target)
                    if winners[i] is None and p >= q and quality in COMPATIBLE[required]]
        if not eligible:
            continue
        rule = verified(path, key)
        if rule is None:
            continue
        if symmetric:
            from atlas_symmetry import best_symmetric_rule
            try:
                if not best_symmetric_rule(unpack_rule(rule)):
                    continue
            except (ValueError, KeyError, TypeError, ArithmeticError):
                continue
        for i in eligible:
            winners[i] = path, rule, count
        if all(winners):
            return tuple(winners)
    return None

def independent_limit(rows, verified, domain, degree, upper_quality="PI",
                      lower_quality="PI", symmetric=False, exclude=None):
    """Return (sum, upper id, lower id), or None without two proved baselines."""
    choices = independent_choices(rows, verified, domain, degree, upper_quality,
                                  lower_quality, symmetric, exclude)
    if choices is None:
        return None
    a, b = choices
    return a[2]+b[2], a[1]["id"], b[1]["id"]



def pair_limit(rule, rows, verified, exclude=None):
    """Compatible independent upper/lower baselines for a dedicated pair."""
    if rule.get("family") not in EMBEDDED:
        return None
    info = rule.get("embedding") or {}
    if info.get("status") != "found":
        return None
    return independent_limit(rows, verified, rule["domain"], rule["degree"],
                             rule["quality"], info.get("quality"),
                             rule["family"] == "symmetric_embedded", exclude)


def excess_message(rule, limit):
    if limit is None:
        return None
    total = rule["points"]+len(rule["embedding"].get("extra_nodes", []))
    if total > limit[0]:
        return (f"{total} distinct embedded evaluations exceed {limit[0]} for "
                f"independent compatible rules {limit[1]} + {limit[2]}")
    return None


def working_choices(rules, domain, degree, symmetric=False):
    """Use only canonical, matching proved files in a local search checkout."""
    from rule_paths import domain_rule_files
    from submit_found_rules import rule_key
    from prepare_pr_rules import read_rule_proof_status
    rules = Path(rules)
    rows = []
    for path in domain_rule_files(rules, domain):
        key = rule_key("rules/"+path.relative_to(rules).as_posix())
        if key and path.with_suffix(".proof").is_file():
            rows.append((key, path))
    def verified(path, key):
        metadata, valid = read_rule_proof_status(path)
        if not valid:
            return None
        rule = json.loads(path.read_text(encoding="utf8"))
        family, dom, p, count, quality = key
        if (rule.get("id"), rule.get("family"), rule.get("domain"), rule.get("degree"),
                rule.get("points"), rule.get("quality")) != (path.stem, family, dom, p, count, quality):
            return None
        return rule
    return independent_choices(rows, verified, domain, degree, symmetric=symmetric)

def working_limit(rules, domain, degree, symmetric=False):
    choices = working_choices(rules, domain, degree, symmetric)
    if choices is None:
        return None
    a, b = choices
    return a[2]+b[2], a[1]["id"], b[1]["id"]



def unchanged_pair(old, new):
    """Certificates and other metadata may change without creating a pair."""
    if content_sha(old) != content_sha(new):
        return False
    def core(raw):
        rule = json.loads(raw, parse_float=str, parse_int=str)
        info = dict(rule.get("embedding") or {})
        info.pop("certificate", None)
        return rule.get("family"), info
    return core(old) == core(new)


def check_changed(root, base, paths):
    """Check only new/changed own embedded pairs against immutable base files.

    Full main checks must not retroactively fail upon a better ordinary rule
    being merged. Literature is never modified, and certificate-only edits
    of already admitted pairs remain valid.
    """
    from submit_found_rules import ProvenCatalog, tree_files, git, rule_key
    root = Path(root)
    catalog = None
    rejected = []
    for path in paths:
        path = Path(path)
        rel = path.relative_to(root).as_posix()
        key = rule_key(rel)
        if key is None or key[0] not in EMBEDDED:
            continue
        raw = path.read_text(encoding="utf8")
        rule = json.loads(raw)
        if rule.get("family") not in EMBEDDED or (rule.get("embedding") or {}).get("status") != "found":
            continue
        old = git(root, "show", f"{base}:{rel}", check=False)
        if old.returncode == 0 and unchanged_pair(old.stdout.decode("utf8"), raw):
            continue
        if catalog is None:
            catalog = ProvenCatalog(root, base, tree_files(root, base))
        message = excess_message(rule, pair_limit(rule, catalog.rows, catalog.verified, rel))
        if message:
            rejected.append(f"{rel}: {message}")
    return rejected
