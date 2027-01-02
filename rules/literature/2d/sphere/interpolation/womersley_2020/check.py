"""Check the Womersley 2020 spherical interpolation family."""
import math
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigvalsh

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "tools"))

import family_checks as checks
from spherical_harmonic_gram import harmonic_gram


def check(rule):
    checks.literature(rule)
    checks.require(rule["domain"] == "sphere", "sphere required")
    checks.require(rule["quality"] == "PI", "positive weights and spherical nodes required")
    checks.require(rule.get("reference") == 245, "Womersley 2020 archive reference required")
    info = rule.get("interpolation")
    checks.require(isinstance(info, dict), "interpolation metadata required")
    p = rule["degree"]
    checks.require(type(p) is int and p >= 0 and info.get("degree") == p,
                   "complete spherical interpolation degree required")
    checks.require(rule["points"] == (p + 1)**2, "square evaluation matrix required")
    kappa = info.get("condition")
    checks.require(isinstance(kappa, (float, int)) and math.isfinite(kappa) and kappa >= 1,
                   "invalid interpolation condition")
    x = np.asarray(rule["nodes"], dtype=float)
    x = x / np.linalg.norm(x, axis=1)[:, None]
    dots = np.clip(x @ x.T, -1.0, 1.0)
    # Complete harmonic evaluation Gram from the addition theorem.
    gram = harmonic_gram(dots, p)
    eig = eigvalsh(gram, check_finite=False)
    checks.require(eig[0] > 0, "interpolation matrix rank deficient")
    measured = math.sqrt(eig[-1] / eig[0])
    checks.require(math.isclose(kappa, measured, rel_tol=1e-8, abs_tol=1e-10),
                   "interpolation condition does not match the spherical harmonic basis")


if __name__ == "__main__":
    sys.exit(checks.main(__file__, check))
