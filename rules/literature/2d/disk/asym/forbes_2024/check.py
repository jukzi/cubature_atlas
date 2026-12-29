"""Check candidate or stored rules for forbes_2024."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Check Forbes's unit disk rules."""
    checks.literature(rule)
    checks.require(rule["domain"] == "disk", "domain outside this publication")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
