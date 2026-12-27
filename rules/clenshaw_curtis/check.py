"""Check candidate or stored rules for clenshaw_curtis."""

from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Clenshaw–Curtis after the atlas moment, dimension and quality tests."""
    x = checks.interval(rule)
    n = len(x)
    checks.require(n >= 2 and rule["degree"] == n - 1 + n % 2, "incorrect interpolatory degree")
    checks.grid(x, -np.cos(np.linspace(0, np.pi, n)))


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
