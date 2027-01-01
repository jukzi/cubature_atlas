"""Seed symmetric Atlas families with exact copies of eligible proved rules.

Dry run by default. Keep the unrestricted families and source provenance intact.
Select the smallest eligible rule per domain and declared exact degree (the
union size for embedded pairs). CI independently checks each resulting copy.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import build_atlas as atlas
from prepare_pr_rules import copy_rule_text, is_proven_and_ready
from rule_io import load_rule
from rule_paths import domain_directory, rule_files

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "rules"
FAMILIES = {
    "symmetric_equal_weights": ("SEQW", "PI"),
    "symmetric_theoretical_weights": ("STW", "PI"),
    "symmetric_embedded": ("SEMB", "PI"),
    "symmetric_interpolation": ("SINTP", "PI"),
    "symmetric_pointcount_for_degree_n_PO": ("SMPCPO", "PO"),
    "symmetric_pointcount_for_degree_n_NI": ("SMPCNI", "NI"),
    "symmetric_pointcount_for_degree_n_NO": ("SMPCNO", "NO"),
}


def eligible(rule, family, path=None):
    if rule["quality"] != FAMILIES[family][1]:
        return False
    if rule["domain"] not in ("disk", "plane_gauss", *atlas.AXIAL_DOMAINS) and rule.get("symmetry") != "full":
        return False
    weights = np.asarray(rule["weights"], dtype=float)
    if family == "symmetric_equal_weights":
        if np.ptp(weights) > 1e-15 * weights.max():
            return False
    elif family == "symmetric_theoretical_weights":
        if not atlas.theoretical_weight_deviation(rule["domain"], np.asarray(rule["nodes"]), weights) <= atlas.THEO_WEIGHT_TOL:
            return False
    elif family == "symmetric_embedded":
        from symmetric_embedding import is_symmetric_embedded
        from verify_embedding import valid_certificate
        if not is_symmetric_embedded(rule) or not valid_certificate(rule, path=path):
            return False
    elif family == "symmetric_interpolation":
        from add_interpolation import space_dimension
        info = rule.get("interpolation")
        if not (atlas.valid_interpolation(info) and info["degree"] == rule["degree"]
                and rule["points"] == space_dimension(rule["domain"], rule["degree"])):
            return False
    elif family.endswith("_PO"):
        from family_checks import beats_pi
        try:
            beats_pi(rule)
        except ValueError:
            return False
    return atlas.best_symmetric_rule(rule)


def rank(rule, family):
    count = rule["points"]
    if family == "symmetric_embedded":
        info = rule.get("embedding", {})
        return count + len(info.get("extra_nodes", [])), info.get("points", float("inf"))
    return count, float(np.dot(rule["weights"], rule["weights"]))


def plan(family, domain=None):
    tag, quality = FAMILIES[family]
    cells = defaultdict(list)
    for path in rule_files(RULES):
        match = atlas.ID_RE.fullmatch(path.stem)
        if match is None or match[4] != quality:
            continue
        d = next(k for k, code in atlas.SYM.items() if code == match[1])
        if d in ("interval", "line_gauss") or domain not in (None, d):
            continue
        if family == "symmetric_theoretical_weights" and d in atlas.GAUSSIAN:
            continue
        if path.with_suffix(".proof").is_file():
            cells[d, int(match[2])].append((int(match[3]), path))
    for (d, degree), candidates in sorted(cells.items()):
        home = domain_directory(RULES, family, d)
        incumbent = min((rank(load_rule(p), family) for p in home.glob(f"CA-*-{degree:02d}-*-{quality}-*.json")),
                        default=(float("inf"), float("inf")))
        best = None
        for count, path in sorted(candidates):
            if count > min(incumbent[0], best[0][0] if best else float("inf")):
                break
            rule = load_rule(path)
            if rule["family"] == family or not eligible(rule, family, path) or not is_proven_and_ready(path):
                continue
            key = rank(rule, family)
            if key < incumbent and (best is None or key < best[0]):
                best = (key, path, count)
        if best:
            _, path, count = best
            ident = f"CA-{atlas.SYM[d]}-{degree:02d}-{count}-{quality}-{tag}"
            source = path.relative_to(ROOT).as_posix()
            destination = home / (ident + ".json")
            # Never overwrite an existing same-ID rule in the bulk backfill.
            if not destination.exists():
                yield destination, source, copy_rule_text(path.read_text(encoding="utf8"), source, ident, family)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--domain", choices=atlas.DOMAINS)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    count = 0
    for path, source, text in plan(args.family, args.domain):
        print(path.relative_to(ROOT).as_posix(), "<-", source, flush=True)
        if args.apply:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf8") as handle:
                handle.write(text)
        count += 1
    print(f"{count} eligible copies", flush=True)


if __name__ == "__main__":
    main()
