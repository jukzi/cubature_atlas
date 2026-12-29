"""Check Sloan–Womersley spherical interpolation rules."""
import math
from pathlib import Path
import sys
import numpy as np
from scipy.special import eval_legendre
from scipy.linalg import eigvalsh

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "sphere", "sphere required")
    checks.require(rule["quality"] == "PI", "positive weights and spherical nodes required")
    checks.require(rule.get("reference") == 131, "Sloan–Womersley reference required")
    info = rule.get("interpolation")
    checks.require(isinstance(info, dict), "interpolation metadata required")
    q = info.get("degree")
    checks.require(type(q) is int and q >= 0 and q <= rule["degree"], "invalid interpolation degree")
    checks.require(rule["points"] == (q + 1)**2, "square evaluation matrix required")
    kappa = info.get("condition")
    checks.require(type(kappa) in (float, int) and math.isfinite(kappa) and kappa >= 1, "invalid interpolation condition")
    x = np.asarray(rule["nodes"], dtype=float)
    x = x / np.linalg.norm(x, axis=1)[:, None]
    # The addition theorem gives the Gram matrix of an L²-orthonormal
    # spherical harmonic evaluation matrix up to a common factor 4π.
    dots = np.clip(x @ x.T, -1.0, 1.0)
    gram = np.zeros_like(dots)
    for l in range(q + 1):
        gram += (2*l + 1) * eval_legendre(l, dots)
    eig = eigvalsh(gram, check_finite=False)
    checks.require(eig[0] > 0, "interpolation matrix rank deficient")
    measured = math.sqrt(eig[-1] / eig[0])
    checks.require(math.isclose(kappa, measured, rel_tol=1e-8, abs_tol=1e-10),
                   "interpolation condition does not match the spherical harmonic basis")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
