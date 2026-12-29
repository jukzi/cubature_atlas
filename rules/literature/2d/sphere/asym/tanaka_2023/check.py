"""Check the published positive spherical quadrature family."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "sphere", "domain outside this publication")
    checks.require(rule["quality"] == "PI", "positive spherical rule required")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
