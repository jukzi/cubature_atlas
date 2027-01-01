"""Check candidate or stored rules for minimal_pointcount_for_degree_n_NI."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))

import family_checks as checks


def check(rule):
    """Check Numerical search NI after the atlas moment, dimension and quality tests."""
    checks.require(rule["_minw"] < 0, "at least one weight must be negative")
    # The atlas derives the class from the minimum weight and the domain margin.
    checks.require(rule["_q"] == "NI", "wrong weight signs or containment")

    checks.best_symmetric(rule)

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
