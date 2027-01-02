"""Check Wang–Papanicolopulos after Atlas moments and quality checks."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]/"tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "tetra", "domain outside this publication")
    checks.full(rule)

if __name__ == "__main__":
    sys.exit(checks.main(__file__,check))
