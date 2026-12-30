"""Check Stoyanova's published degree-fifteen spherical formulas."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Require the published signed, fully symmetric configurations."""
    checks.literature(rule)
    checks.require((rule["domain"], rule["degree"], rule["points"], rule["quality"]) in
                   (("sphere", 15, 98, "NI"), ("sphere3", 15, 384, "NI")),
                   "incorrect published rule")
    checks.full(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
