"""Check Cools--Haegemans literature membership."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] in ("square", "cube", "plane_gauss"), "domain outside this family")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
