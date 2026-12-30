"""Check the positive staggered interpolation family."""

import math
from pathlib import Path
import sys
import numpy as np
from scipy.special import roots_legendre

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))
import family_checks as checks
from add_interpolation import interpolation_metrics, memory_budget


def check(rule):
    checks.literature(rule)
    q = rule["degree"]
    checks.require(
        rule["domain"] == "sphere" and rule["quality"] == "PI",
        "positive sphere rule required",
    )
    checks.require(rule.get("reference") == 168, "Prestin–Roşca reference required")
    checks.require(
        q > 0 and q % 2 == 0 and rule["points"] == q * q,
        "even degree and square interpolation system required",
    )
    X, W = np.asarray(rule["nodes"]), np.asarray(rule["weights"])
    z, w = roots_legendre(q)
    for i, (zz, ww) in enumerate(zip(z[::-1], w[::-1])):
        ring = np.isclose(X[:, 2], zz, rtol=0, atol=2e-14)
        checks.require(int(ring.sum()) == q, "incorrect latitude occupancy")
        expected = np.exp(1j * (2 * np.arange(1, q + 1) - (i % 2)) * math.pi / q)
        ang = (X[ring, 0] + 1j * X[ring, 1]) / math.sqrt(1 - zz * zz)
        checks.require(
            np.max(np.min(abs(ang[:, None] - expected[None, :]), axis=1)) <= 2e-13,
            "incorrect stagger",
        )
        checks.require(
            np.max(abs(W[ring] - 2 * math.pi * ww / q)) <= 2e-14, "incorrect weights"
        )
    metric = interpolation_metrics("sphere", X, memory_budget())
    info = rule.get("interpolation", {})
    checks.require(
        metric["degree"] == q - 1 == info.get("degree"), "wrong interpolation degree"
    )
    checks.require(
        math.isclose(metric["condition"], info.get("condition", 0), rel_tol=1e-5),
        "wrong interpolation condition",
    )


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
