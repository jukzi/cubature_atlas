"""Check candidate or stored rules for boundary_collocated_recursive."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import family_checks as checks


def check(rule):
    """Check Collocated, recursive after the atlas moment, dimension and quality tests."""
    # Facet weights may differ from the volume weights at the same nodes.
    checks.boundary(rule, recursive=True)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
