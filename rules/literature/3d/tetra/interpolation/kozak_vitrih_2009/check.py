from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks
import math

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] in ("tetra", "pentatope"), "simplex domain required")
    checks.full(rule)
    p = rule["interpolation"]["degree"]
    checks.require(math.comb(p + rule["dimension"], rule["dimension"]) == rule["points"], "complete interpolation grid required")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
