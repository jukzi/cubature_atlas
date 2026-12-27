"""Check candidate or stored rules for patterson_1968."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Patterson after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('interval',), "domain outside this publication")
    x = checks.interval(rule)
    n = len(x)
    checks.require(n & (n + 1) == 0, "expected 2^k - 1 nodes")
    degree = 1 if n == 1 else (3 * n + 1) // 2
    checks.require(rule["degree"] == degree, "incorrect Patterson degree")
    if n > 1:
        checks.patterson_parent(x)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
