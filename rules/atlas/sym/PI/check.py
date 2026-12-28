"""Check candidate or stored rules for minimal_fully_symmetric."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))

import family_checks as checks


def check(rule):
    """Check Minimal symmetric after the atlas moment, dimension and quality tests."""
    # Include reflections and require equal weights within each symmetry orbit.
    checks.best_symmetric(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
