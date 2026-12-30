"""Check Easwaran–Fialkow–Petrović (2006) rules."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require((rule["domain"], rule["degree"], rule["points"], rule["quality"]) in [("disk", 6, 10, "PO"), ("triangle", 6, 10, "PO")], "unexpected published rule")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
