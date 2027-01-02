"""Check Glaubitz positive complete-polynomial interpolation rules."""
import math
from pathlib import Path
import sys
import numpy as np
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks
from add_interpolation import evaluation_matrix

def check(rule):
    checks.literature(rule)
    checks.require(rule.get("reference") == 244, "Glaubitz reference required")
    domain = rule["domain"]
    checks.require(domain in ("ball", "cube"), "unexpected domain")
    checks.require(rule["quality"] == "PI", "positive closed-domain rule required")
    info = rule.get("interpolation", {})
    degree = info.get("degree")
    condition = info.get("condition")
    checks.require(type(degree) is int and degree == rule["degree"], "missing interpolation degree")
    checks.require(rule["points"] == math.comb(degree + 3, 3), "square total-degree interpolation matrix required")
    checks.require(isinstance(condition, (float, int)) and math.isfinite(condition) and condition >= 1, "invalid interpolation condition")
    x = np.asarray(rule["nodes"], dtype=float)
    measured = float(np.linalg.cond(evaluation_matrix(domain, degree, x)))
    checks.require(math.isclose(condition, measured, rel_tol=1e-8, abs_tol=1e-10), "interpolation condition mismatch")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
