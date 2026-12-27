"""Check candidate or stored rules for equal_weights."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Equal weights after the atlas moment, dimension and quality tests."""
    checks.equal(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
