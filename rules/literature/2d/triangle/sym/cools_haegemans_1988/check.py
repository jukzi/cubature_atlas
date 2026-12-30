"""Check the published Cools–Haegemans (1988) family."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "triangle", "domain outside this publication")
    checks.full(rule)
    checks.require(rule.get("embedding", {}).get("status") == "found",
                   "a published embedded companion is required")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
