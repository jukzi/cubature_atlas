"""Check immutable imported rules of CubatureRules.jl (MIT licence)."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] in ("triangle", "square", "disk", "ball"), "domain outside this source")
    checks.require(rule["quality"] == "PI", "unexpected quality")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
