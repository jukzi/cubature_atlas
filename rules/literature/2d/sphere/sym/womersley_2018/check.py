"""Check candidate or stored rules for womersley_2018."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Check Womersley after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('sphere', 'sphere3'), "domain outside this publication")
    checks.equal(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
