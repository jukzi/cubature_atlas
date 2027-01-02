"""Check An–Ge literature rules."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "disk", "expected unit disk")
    checks.require(rule["quality"] == "PI", "expected positive interior rule")
    checks.require(rule.get("reference") == 246, "expected An–Ge 2026 reference")
    checks.require(checks.atlas.rule_symmetry_key(rule) == "d2", "expected twofold dihedral symmetry")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
