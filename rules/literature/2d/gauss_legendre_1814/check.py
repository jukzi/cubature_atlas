"""Check candidate or stored rules for gauss_legendre."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))

import family_checks as checks


def check(rule):
    """Check Gauss after the atlas moment, dimension and quality tests."""
    # The atlas product verifier checks the Legendre and Jacobi factors.
    order = (rule["degree"] + 1) // 2
    checks.require(rule["degree"] % 2 == 1, "Gauss degree must be odd")
    checks.require(rule["points"] == order ** rule["dimension"], "incorrect product size")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
