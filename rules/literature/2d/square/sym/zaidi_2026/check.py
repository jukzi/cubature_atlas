"""Check candidate or stored rules for zaidi_2026."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Check Zaidi's fully symmetric square formulas."""
    checks.literature(rule)
    checks.require(rule["domain"] == "square", "domain outside this publication")
    checks.full(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
