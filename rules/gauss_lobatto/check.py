"""Check candidate or stored rules for gauss_lobatto."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Gauss–Lobatto after the atlas moment, dimension and quality tests."""
    x = checks.interval(rule)
    n = len(x)
    checks.require(n >= 2 and rule["degree"] == 2 * n - 3, "incorrect Lobatto degree")
    checks.grid(x[[0, -1]], [-1.0, 1.0])


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
