"""Check candidate or stored rules for gauss_hermite_1952."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Check Gauss-Hermite after the atlas moment, dimension and quality tests."""
    checks.literature(rule)
    checks.require(rule["domain"] == "line_gauss", "domain outside this publication")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
