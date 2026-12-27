"""Check candidate or stored rules for gauss_kronrod."""

from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Gauss–Kronrod after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('interval',), "domain outside this publication")
    x = checks.interval(rule)
    n = len(x)
    # The inner Gauss nodes alternate with the added Kronrod nodes.
    order = n // 2
    checks.require(n >= 3 and n % 2 == 1, "expected 2m+1 nodes")
    checks.require(rule["degree"] == 3 * order + 1 + order % 2, "incorrect Kronrod degree")
    checks.grid(x[1::2], np.polynomial.legendre.leggauss(order)[0])


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
