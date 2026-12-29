"""Check the published interpolation and cubature rule family."""
from pathlib import Path
import math
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] in ("triangle", "tetra"), "domain outside this publication")
    checks.full(rule)
    checks.require(rule["quality"] == "PI", "positive weights and interior nodes required")
    interpolation = rule.get("interpolation", {})
    degree = interpolation.get("degree")
    condition = interpolation.get("condition")
    checks.require(type(degree) is int and degree >= 0, "missing interpolation degree")
    checks.require(rule["points"] == math.comb(degree + rule["dimension"], rule["dimension"]), "nodes must match total-degree interpolation space")
    checks.require(isinstance(condition, (float, int)) and math.isfinite(condition) and condition >= 1, "invalid interpolation condition")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
