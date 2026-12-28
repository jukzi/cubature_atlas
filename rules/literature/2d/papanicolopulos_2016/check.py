"""Check candidate or stored rules for papanicolopulos_2016."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))

import family_checks as checks


def check(rule):
    """Check Papanicolopulos (2016) after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('triangle',), "domain outside this publication")
    checks.require(checks.atlas.rule_symmetry_key(rule) in ("full", "chiral"), "expected threefold rotation")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
