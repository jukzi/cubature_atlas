"""Check candidate or stored rules for diallo_worku_2026."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))

import family_checks as checks


def check(rule):
    """Check Diallo–Worku after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('square', 'cube', 'prism', 'pyramid'), "domain outside this publication")
    # Include reflections and require equal weights within each symmetry orbit.
    checks.full(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
