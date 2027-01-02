"""Check Mysovskikh's published symmetric ball formulas."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] in ("ball", "hyperball"), "expected ball or hyperball")
    checks.require(rule["quality"] == "PI", "positive weights and inside nodes required")
    checks.full(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
