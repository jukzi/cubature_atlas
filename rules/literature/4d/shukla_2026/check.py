"""Check candidate or stored rules for shukla_2026."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Shukla after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('tesseract',), "domain outside this publication")
    checks.require((rule["degree"], rule["points"]) == (7, 52), "incorrect degree or size for this publication")
    checks.central(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
