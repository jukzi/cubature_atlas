"""Signed moment-rank bound and genuinely exterior initial layouts."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
import gap_search
import neg_weight_search as nws


class SignedSearchStartsTests(unittest.TestCase):
    def test_signed_rank_bound_precedes_solver_construction(self):
        for domain, q, lower in (("triangle", 3, 4), ("square", 5, 7),
                                 ("tetra", 3, 5), ("cube", 5, 11)):
            self.assertEqual(nws.signed_point_lower_bound(domain, q), lower)
            with patch.object(nws, "build_basis_and_group") as build:
                self.assertEqual(nws.search_rules(domain, q, lower-1,
                                                 quality="NO", verbose=False), [])
                build.assert_not_called()
            with patch.object(gap_search.atlas, "monomials") as moments:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertIsNone(gap_search.search(domain, q, "MPC", [lower-1],
                                                        0, 1, None, quality="NO"))
                moments.assert_not_called()

    def test_mixed_starts_guarantee_exterior_and_negative_mass_within_leash(self):
        for domain in nws.DOMAIN_SPECS:
            group, _ = nws.build_basis_and_group(domain, 3, "full")
            catalog = nws.orbit_catalog(domain, "full", group)
            # One fixed centroid and one nontrivial orbit.
            counts = (1, 1) + (0,) * (len(catalog)-2)
            rng = np.random.default_rng(42)
            orbits = nws.build_initial_orbits(domain, catalog, counts, rng)
            p = nws.mixed_exterior_start(domain, orbits, rng, bound=0.8)
            self.assertIsNotNone(p)
            reps, weights, sizes = nws.decode_unconstrained(orbits, p)
            self.assertAlmostEqual(min(nws.point_margin(domain, x) for x in reps), -0.25)
            self.assertLess(float(weights.min()), 0)
            self.assertAlmostEqual(float(sizes @ weights), 1)
            nodes, mass = nws.expand_unconstrained_orbits(
                orbits, p, group, nws.DOMAIN_SPECS[domain][3])
            self.assertEqual(len(nodes), int(sizes.sum()))
            self.assertLess(float(mass.min()), 0)
            self.assertLess(nws.build_atlas.margin(domain, nodes), 0)

    def test_near_deficit_structure_is_tried_not_declared_impossible(self):
        # Tetra degree 5, N=11 full: only 1+4+6 orbit layout, five unknowns
        # and six invariant moment equations. This is not a proof of
        # impossibility; actually initialize it (mock the expensive fit).
        with patch.object(nws, "solve_varpro_stage", return_value=(np.zeros(2), np.ones(3))) as vp:
            with patch.object(nws, "solve_joint_lm", return_value=(np.zeros(5), 1.0)):
                self.assertEqual(nws.search_rules("tetra", 5, 11, quality="NO",
                                                 starts=1, symmetry="full", verbose=False), [])
            vp.assert_called_once()

    def test_explicit_mixed_start_fits_square_fixture(self):
        # This is deliberately not a family submission: square q3/N5 is
        # dominated by the existing N4 PI rule. Test the numerical solver.
        result = nws.search_rules("square", 3, 5, quality="NO", symmetry="central",
                                  seed=0, starts=15, start_index=22, verbose=False)
        self.assertTrue(result)
        c = result[0]
        self.assertLess(c["monomial_residual"], nws.MONOMIAL_TOL)
        self.assertLess(c["min_weight"], -1e-5 * 4)
        self.assertLess(c["margin"], -1e-3)
        self.assertEqual(c["quality"], "NO")


if __name__ == "__main__":
    unittest.main()
