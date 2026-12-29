"""Check Xu disk interpolation rules."""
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
    checks.require(rule["domain"] == "disk", "disk required")
    checks.require(rule["quality"] in ("PI", "NI"), "interior nodes required")
    checks.require(rule.get("reference") == 146, "Xu reference required")
    info = rule.get("interpolation")
    checks.require(isinstance(info, dict), "interpolation metadata required")
    q = info.get("degree")
    checks.require(type(q) is int and q == rule["degree"], "invalid interpolation degree")
    checks.require(rule["points"] == math.comb(q + 2, 2), "square evaluation matrix required")
    kappa = info.get("condition")
    checks.require(type(kappa) in (float, int) and math.isfinite(kappa) and kappa >= 1, "invalid interpolation condition")
    x = np.asarray(rule["nodes"], dtype=float)
    B = evaluation_matrix("disk", q, x)
    measured = float(np.linalg.cond(B))
    checks.require(math.isclose(kappa, measured, rel_tol=1e-8, abs_tol=1e-10),
                   "interpolation condition does not match the orthonormal disk basis")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
