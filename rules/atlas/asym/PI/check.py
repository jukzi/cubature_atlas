"""Check candidate or stored rules for minimal_pointcount_for_degree_n_PI."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))

import family_checks as checks


def check(rule):
    """Check Numerical search PI after the atlas moment, dimension and quality tests."""
    # The atlas derives the class from the minimum weight and the domain margin.
    checks.require(rule["_q"] == "PI", "wrong weight signs or containment")
    if rule["domain"] == "interval":
        checks.require(rule["points"] == rule["degree"] // 2 + 1, "expected the minimal interval count")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
