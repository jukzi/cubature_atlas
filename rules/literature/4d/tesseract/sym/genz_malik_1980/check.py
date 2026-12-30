"""Check Genz–Malik's orthotope rules."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] in ('square', 'cube', 'tesseract'), "domain outside this family")
    checks.full(rule)

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
