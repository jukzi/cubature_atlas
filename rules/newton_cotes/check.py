"""Check candidate or stored rules for newton_cotes."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Equidistant after the atlas moment, dimension and quality tests."""
    # The common decimal check verifies equidistance, reflected weights and moments.
    checks.require(rule["domain"] == "interval", "closed interval required")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
