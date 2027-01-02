"""Check the published averaged Gauss and anti-Gauss square family."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "square", "domain outside this publication")
    checks.require(rule["quality"] == "PI", "positive interior upper rule required")
    checks.full(rule)
    embedding = rule.get("embedding", {})
    checks.require(embedding.get("status") == "found", "embedded Gaussian companion required")
    checks.require(embedding.get("degree") == rule["degree"] - 2, "degree gap must be two")
    checks.require(embedding.get("quality") == "PI", "positive interior lower rule required")
    checks.require(not embedding.get("extra_nodes"), "all lower nodes must be in upper rule")
    weights = embedding.get("weights", [])
    checks.require(0 < len(weights) < rule["points"], "smaller companion required")
    lower = dict(rule, nodes=[rule["nodes"][i] for i, _ in weights], weights=[w for _, w in weights])
    checks.full(lower)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
