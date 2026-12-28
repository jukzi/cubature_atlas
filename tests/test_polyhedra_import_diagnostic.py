"""Numerical Table 7 diagnostics use the cited real orthonormal harmonics."""
import importlib.util
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import sph_harm_y

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("polyhedra_import", ROOT / "code" / "import_symmetric_polyhedra.py")
imp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imp)


class PolyhedraImportDiagnosticTests(unittest.TestCase):
    def test_paper_error_uses_absolute_real_orthonormal_basis(self):
        X = imp.normalized([[1, 2, 3], [-2, 3, 5], [4, -2, 1]])
        W = np.array([3., 4., 5.])
        complex_errors, real_errors = imp.harmonic_residual(X, W, 4, include_real=True)
        theta = np.arccos(X[:, 2])
        phi = np.arctan2(X[:, 1], X[:, 0])
        for l in range(5):
            direct = []
            for m in range(-l, l + 1):
                y = sph_harm_y(l, abs(m), theta, phi)
                if m == 0:
                    y = y.real
                elif m < 0:
                    y = math.sqrt(2) * y.imag
                else:
                    y = math.sqrt(2) * y.real
                exact = math.sqrt(4 * math.pi) if l == 0 else 0.
                direct.append(abs(W @ y - exact))
            self.assertAlmostEqual(real_errors[l], max(direct), places=13)
        self.assertEqual(complex_errors, imp.harmonic_residual(X, W, 4))

    def test_only_cubed_sphere_next_degree_diagnostic_changes(self):
        # Mock only the expensive residual evaluation. Geometry, uniqueness,
        # symmetry and the unmodified through-degree thresholds still execute.
        c = next(c for c in imp.exact_candidates() if c[0] == "octahedron")
        name, q, X, W, author, source, method = c
        tabulated = (name, q, X, W, author, imp.CUBED_NUMERICAL, method)
        through = [2e-16] * (q + 1)
        paper_through = [3e-15] * (q + 1)

        def diagnostic(x, w, degree, *, include_real=False):
            normalized = through + [4.879e-11]
            paper_absolute = paper_through + [7e-10]
            return (normalized, paper_absolute) if include_real else normalized

        with patch.object(imp, "harmonic_residual", side_effect=diagnostic):
            r, _ = imp.validate(tabulated)
            self.assertEqual(r["degree"], q)
            self.assertEqual(r["nodes"], X.tolist())
            self.assertEqual(r["weights"], W.tolist())
            self.assertEqual(r["numerical_check"]["next_degree_harmonic_max_normalized"], 4.879e-11)
            self.assertTrue(r["numerical_check"]["next_degree_harmonic_exceeds_atlas_tolerance"])
            self.assertEqual(r["numerical_check"]["next_degree_published_real_harmonic_max_absolute"], 7e-10)
            with self.assertRaises(AssertionError):
                imp.validate(c)

        with patch.object(imp, "harmonic_residual", return_value=(through + [5e-14], paper_through + [5e-13])):
            r, _ = imp.validate(tabulated)
            self.assertFalse(r["numerical_check"]["next_degree_harmonic_exceeds_atlas_tolerance"])
        for bad in (([2e-11] + through[1:] + [4.879e-11], paper_through + [7e-10]),
                    (through + [1e-16], paper_through + [9e-15])):
            with patch.object(imp, "harmonic_residual", return_value=bad):
                with self.assertRaises(AssertionError):
                    imp.validate(tabulated)


if __name__ == "__main__":
    unittest.main()
