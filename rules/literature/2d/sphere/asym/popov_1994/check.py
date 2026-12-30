"""Check Popov's compact sphere formulas of degrees four and six."""
from pathlib import Path
import math
import sys

import numpy as np
from scipy.spatial import cKDTree

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    """Require the order-eight weighted rotoreflection of the source."""
    checks.literature(rule)
    checks.require((rule["domain"], rule["degree"], rule["points"], rule["quality"]) in
                   (("sphere", 4, 10, "PI"), ("sphere", 6, 18, "PI")),
                   "incorrect published rule")
    X = np.asarray(rule["nodes"])
    W = np.asarray(rule["weights"])
    tree = cKDTree(np.column_stack((X, W)))
    x, y, z = X.T
    r = math.sqrt(0.5)
    rotated = np.column_stack((r*(x-y), r*(x+y), -z, W))
    dist, ix = tree.query(rotated, p=np.inf)
    checks.require(np.max(dist) <= 1e-12 and len(set(ix)) == len(X),
                   "weighted order-eight rotoreflection required")


if __name__ == "__main__":
    sys.exit(checks.main(__file__,check))
