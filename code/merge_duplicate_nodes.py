"""Combine repeated nodes before full-symmetry orbit elimination."""
import argparse
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import load_rule, write_rule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rule = load_rule(args.source)
    if rule["family"] != "minimal_fully_symmetric":
        parser.error("Expected a minimal_fully_symmetric rule")
    # Use exact coordinate equality. Insertion order preserves the solver start.
    weights = {}
    for node, weight in zip(rule["nodes"], rule["weights"], strict=True):
        point = tuple(node)
        weights[point] = weights.get(point, 0) + weight
    old = rule["id"]
    fields = old.split("-")
    fields[3] = str(len(weights))
    rule.update(id="-".join(fields), points=len(weights), nodes=list(weights),
                weights=list(weights.values()), status="proposed", author="OpenAI Codex (AI-assisted)")
    rule["method"] = f"Summed weights of identical nodes in {old}. " + rule["method"]
    rule["reproduce"]["command"] += " && python " + shlex.join(sys.argv)
    rule["reproduce"]["script"] = "code/merge_duplicate_nodes.py"
    write_rule(args.out, rule)


if __name__ == "__main__":
    main()
