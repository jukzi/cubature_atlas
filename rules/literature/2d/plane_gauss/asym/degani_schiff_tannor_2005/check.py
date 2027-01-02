"""Check immutable imported published quadratures (Degani and Schiff, weight exp(-r^2))."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require((rule["domain"], rule["degree"], rule["points"], rule["quality"]) in [("plane_gauss", 11, 26, "PI"), ("plane_gauss", 13, 35, "PI"), ("plane_gauss", 15, 46, "PI"), ("plane_gauss", 17, 57, "PI")], "unexpected published rule")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
