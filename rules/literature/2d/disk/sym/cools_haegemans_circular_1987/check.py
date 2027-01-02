"""Check the circular Cools–Haegemans literature rules."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] in ("disk", "plane_gauss"), "domain outside this publication")
    checks.require(rule["degree"] == 9 and rule["points"] == 19, "incorrect degree or size for the imported construction")
    checks.require(rule["quality"] == "PI", "expected positive interior rule")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
