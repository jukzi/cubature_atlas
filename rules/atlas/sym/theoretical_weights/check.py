"""Check candidate or stored rules for symmetric_theoretical_weights."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))

import family_checks as checks


def check(rule):
    """Check Theoretical weights after the atlas moment, dimension and quality tests."""
    supported = ("interval", "triangle", "square", "cube", "tetra", "pyramid", "prism", "sphere", "ball", "disk",
                 "tesseract", "pentatope", "hyperball", "sphere3", "shell", "torus", "cylinder", "cone")
    checks.require(rule["domain"] in supported, "no density defined for this domain")
    checks.density(rule)
    checks.best_symmetric(rule)


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
