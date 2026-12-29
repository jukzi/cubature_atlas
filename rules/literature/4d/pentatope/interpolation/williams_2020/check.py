"""Check candidate or stored rules for williams_2020."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Check Williams et al. after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('pentatope',), "domain outside this publication")
    # Include reflections and require equal weights within each symmetry orbit.
    counts = {1: 1, 2: 5, 3: 15, 5: 35, 6: 70, 8: 126}
    checks.require(counts.get(rule["degree"]) == rule["points"], "unexpected Williams degree or point count")
    checks.full(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
