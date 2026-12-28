"""Check candidate or stored rules for albrecht_collatz_1958."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Albrecht–Collatz after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('triangle',), "domain outside this publication")
    # Include reflections and require equal weights within each symmetry orbit.
    checks.full(rule)
    checks.require((rule["degree"], rule["points"]) == (3, 6), "incorrect degree or size for this publication")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
