"""Check candidate or stored rules for symmetric_equal_weights."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))

import family_checks as checks


def check(rule):
    """Check Equal weights after the atlas moment, dimension and quality tests."""
    checks.equal(rule)
    checks.best_symmetric(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
