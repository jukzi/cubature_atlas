"""Check candidate or stored rules for piessens_haegemans_jcam_1975."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Check Piessens after the atlas moment, dimension and quality tests."""
    # Verify the source declaration and the domains covered by this publication.
    checks.literature(rule)
    checks.require(rule["domain"] in ('square', 'disk', 'plane_gauss'), "domain outside this publication")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
