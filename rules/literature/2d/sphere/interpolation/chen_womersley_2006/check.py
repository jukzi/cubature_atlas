"""Check the positive equal-stored-weight spherical interpolation family."""

import math
from pathlib import Path
import sys
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks
from add_interpolation import interpolation_metrics, memory_budget


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "sphere" and rule["quality"] == "PI",
                   "positive sphere rule required")
    checks.require(rule.get("reference") == 242, "Chen–Womersley reference required")
    q = rule["degree"]
    checks.require(2 <= q <= 18 and rule["points"] == (q + 1)**2,
                   "square spherical interpolation system required")
    checks.equal(rule)
    metric = interpolation_metrics("sphere", np.asarray(rule["nodes"]), memory_budget())
    info = rule.get("interpolation", {})
    checks.require(metric["degree"] == q == info.get("degree"), "wrong interpolation degree")
    checks.require(math.isclose(metric["condition"], info.get("condition", 0), rel_tol=1e-5),
                   "wrong interpolation condition")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
