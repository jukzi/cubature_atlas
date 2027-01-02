"""Check the published positive disk cubature pairs."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "disk", "disk required")
    checks.require(rule["quality"] == "PI", "positive interior upper rule required")
    embedding = rule.get("embedding", {})
    checks.require(embedding.get("status") == "found", "embedded companion required")
    checks.require(embedding.get("degree") == rule["degree"] - 2, "degree gap must be two")
    checks.require(embedding.get("quality") == "PI", "positive interior lower rule required")
    checks.symmetric_embedded(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
