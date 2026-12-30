"""Check Wissmann–Becker (1986) rules."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require((rule["domain"], rule["degree"], rule["points"], rule["quality"]) in [("square", 4, 6, "PI"), ("square", 6, 10, "PI"), ("square", 8, 16, "PI")], "unexpected published rule")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
