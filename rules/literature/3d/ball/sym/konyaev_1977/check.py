"""Check candidate or stored rules for konyaev_1977."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Check Konyaev after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ("ball", "space_gauss"), "domain outside this publication")
    counts = (45, 53, 55, 63, 71, 73, 81) if rule["domain"] == "ball" else (45,)
    checks.require(rule["degree"] == 9 and rule["points"] in counts, "incorrect degree or size for this publication")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
