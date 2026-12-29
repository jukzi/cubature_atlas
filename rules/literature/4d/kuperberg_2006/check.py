from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import family_checks as checks

def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] in ('tesseract',), "domain outside this publication")
    checks.equal(rule)
    checks.require(rule["degree"] == 3 and rule["points"] == 8, "wrong code size")

if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
