"""Check candidate or stored rules for stroud_1971."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Check Stroud after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('ball', 'hyperball', 'space_gauss', 'hyperspace_gauss'), "domain outside this publication")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
