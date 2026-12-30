"""Check Kotelina's published sphere rule."""

from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

from atlas_symmetry import sorted_rows
import family_checks as checks


def check(rule):
    """Check the publication and the weighted square-axis symmetry."""
    checks.literature(rule)
    checks.require((rule["domain"], rule["degree"], rule["points"], rule["quality"]) ==
                   ("sphere", 7, 22, "PI"), "incorrect published rule")
    X = np.asarray(rule["nodes"])
    W = np.asarray(rule["weights"])
    direct = sorted_rows(np.column_stack((X, W)))
    for axis in range(3):
        reflected = X.copy()
        reflected[:, axis] *= -1
        checks.require(np.allclose(direct, sorted_rows(np.column_stack((reflected, W))), rtol=0, atol=1e-12),
                       "coordinate reflection required")
    swapped = X[:, [1, 0, 2]]
    checks.require(np.allclose(direct, sorted_rows(np.column_stack((swapped, W))), rtol=0, atol=1e-12),
                   "x/y exchange required")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
