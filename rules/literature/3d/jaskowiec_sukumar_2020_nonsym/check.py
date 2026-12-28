"""Check candidate or stored rules for jaskowiec_sukumar_2020_nonsym."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Jaśkowiec–Sukumar 2020 after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('tetra',), "domain outside this publication")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
