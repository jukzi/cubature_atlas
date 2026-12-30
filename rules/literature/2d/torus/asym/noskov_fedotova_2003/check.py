"""Check the torus rules of Noskov and Fedotova (2003)."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "torus", "domain outside this publication")
    checks.require(rule["quality"] == "PI", "positive on-surface weights required")
    checks.require((rule["degree"], rule["points"]) in ((5, 24), (7, 48),), "incorrect degree or size for this publication")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
