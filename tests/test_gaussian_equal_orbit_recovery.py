"""Small regressions for numerical-failure isolation in fixed-mass orbit search."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

import gaussian_equal_orbits as ge
from rule_io import load_rule


class GaussianEqualOrbitRecoveryTests(unittest.TestCase):
    def arguments(self, out):
        return ["--domain", "plane_gauss", "--degree", "3", "--min-n", "4",
                "--max-n", "4", "--seconds", "30", "--out", str(out)]

    def test_svd_failure_does_not_prevent_later_valid_rule(self):
        # The second real axial configuration integrates degree three exactly.
        good = SimpleNamespace(x=np.array([1.0]))
        with tempfile.TemporaryDirectory() as out:
            log = io.StringIO()
            with patch.object(ge, "layouts", return_value=iter([[(1,)], [(1,)]])), \
                 patch.object(ge, "least_squares", side_effect=[np.linalg.LinAlgError("SVD did not converge"), good]) as solver, \
                 contextlib.redirect_stdout(log):
                ge.main(self.arguments(out))
            self.assertEqual(solver.call_count, 2)
            result = load_rule(Path(out) / "CA-E2-03-4-PI-EQW.json")
            self.assertEqual(result["points"], 4)
            self.assertIsNotNone(ge.validated("plane_gauss", 3, np.array(result["nodes"]),
                                             np.asarray(result["weights"])/ge.atlas.VOL["plane_gauss"],
                                             "PI", "equal_weights"))
            self.assertIn("trying next layout", log.getvalue())

    def test_all_numerical_failures_remain_technical_failure(self):
        with tempfile.TemporaryDirectory() as out:
            with patch.object(ge, "layouts", return_value=iter([[(1,)], [(1,)]])), \
                 patch.object(ge, "least_squares", side_effect=np.linalg.LinAlgError("SVD did not converge")), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "no valid numerical orbit fit completed"):
                    ge.main(self.arguments(out))
            self.assertEqual(list(Path(out).iterdir()), [])

    def test_unrelated_error_not_swallowed(self):
        with tempfile.TemporaryDirectory() as out:
            with patch.object(ge, "layouts", return_value=iter([[(1,)]])), \
                 patch.object(ge, "least_squares", side_effect=ValueError("unexpected configuration")):
                with self.assertRaisesRegex(ValueError, "unexpected configuration"):
                    ge.main(self.arguments(out))

    def test_nonfinite_jacobian_rejected_before_optimizer_acceptance(self):
        with patch.object(ge, "invariant_system",
                          return_value=(np.zeros(2), np.full((2, 2), np.nan))):
            with self.assertRaisesRegex(FloatingPointError, "nonfinite invariant"):
                ge.fit_layout([(1,)], 2, 3, 4, ge.equations(2, 3),
                              np.random.default_rng(42))


if __name__ == "__main__":
    unittest.main()
