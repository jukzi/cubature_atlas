"""Check Stoyanova's published degree-nine formulas."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require((rule["domain"],rule["degree"],rule["points"],rule["quality"]) in
                   (("cube",9,53,"NO"),("tesseract",9,145,"NI")), "incorrect published rule")


if __name__ == "__main__":
    sys.exit(checks.main(__file__,check))
