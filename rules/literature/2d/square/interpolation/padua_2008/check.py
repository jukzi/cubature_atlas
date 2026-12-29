"""Published uniform-measure Padua cubature rules."""
from pathlib import Path
import math
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "square", "square required")
    interpolation = rule.get("interpolation", {})
    degree = interpolation.get("degree")
    condition = interpolation.get("condition")
    checks.require(type(degree) is int and degree >= 1, "missing interpolation degree")
    checks.require(rule["points"] == (degree + 1) * (degree + 2) // 2, "wrong Padua cardinality")
    checks.require(rule["degree"] == degree, "interpolatory uniform-measure Padua exactness required")
    checks.require(isinstance(condition, (float, int)) and math.isfinite(condition) and condition >= 1, "invalid interpolation condition")
    checks.require(rule["quality"] in ("PI", "NI"), "nodes must lie in the closed domain")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
