"""Check Zhang–Cui–Liu literature rules."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Require the publication's full symmetry and simplex domains."""
    checks.literature(rule)
    checks.require(rule["domain"] in ("triangle", "tetra"), "domain outside this publication")
    checks.require(rule["quality"] == "PI", "PI rule required")
    checks.full(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
