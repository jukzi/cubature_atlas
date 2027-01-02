"""Check immutable imported published quadratures for the weight exp(-r^2)."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require((rule["domain"], rule["degree"], rule["points"], rule["quality"]) in [('hyperspace_gauss', 4, 16, 'PI'), ('hyperspace_gauss', 5, 23, 'PI'), ('hyperspace_gauss', 6, 43, 'PI'), ('hyperspace_gauss', 8, 105, 'NI'), ('hyperspace_gauss', 9, 124, 'NI'), ('hyperspace_gauss', 9, 125, 'NI'), ('hyperspace_gauss', 10, 213, 'NI'), ('plane_gauss', 2, 3, 'PI'), ('plane_gauss', 3, 4, 'PI'), ('plane_gauss', 4, 6, 'PI'), ('plane_gauss', 5, 7, 'PI'), ('plane_gauss', 6, 10, 'PI'), ('plane_gauss', 7, 12, 'PI'), ('plane_gauss', 8, 17, 'PI'), ('plane_gauss', 10, 24, 'NI'), ('space_gauss', 4, 10, 'PI'), ('space_gauss', 6, 22, 'PI'), ('space_gauss', 8, 43, 'PI'), ('space_gauss', 14, 220, 'NI'), ('space_gauss', 15, 234, 'NI')], "unexpected published rule")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
