"""Check published positive mass-lumped triangular nodal quadrature."""
from pathlib import Path
import math
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.full(rule)
    checks.require(rule["domain"] == "triangle", "triangle required")
    checks.require(rule["quality"] == "PI", "positive in-domain rule required")
    interpolation = rule.get("interpolation", {})
    degree = interpolation.get("degree")
    condition = interpolation.get("condition")
    checks.require(type(degree) is int and degree >= 1, "invalid interpolation degree")
    checks.require((degree + 1) * (degree + 2) // 2 <= rule["points"], "insufficient polynomial reconstruction points")
    checks.require(type(condition) in (float, int) and math.isfinite(condition) and condition >= 1, "invalid interpolation condition")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
