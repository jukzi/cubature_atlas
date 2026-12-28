"""Check candidate or stored rules for frontin_2021."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Frontin after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('pentatope', 'tesseract'), "domain outside this publication")
    # Include reflections and require equal weights within each symmetry orbit.
    checks.full(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
