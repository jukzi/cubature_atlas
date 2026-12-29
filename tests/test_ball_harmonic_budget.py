"""Preflight guards for oversized fully symmetric ball searches."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
import ball_harmonic_search as h


class BallHarmonicBudgetTests(unittest.TestCase):
    def test_invariant_count_matches_basis(self):
        for degree in (1,2,3,7,21,51,67,121):
            self.assertEqual(h.invariant_count(degree),len(h.bs.invariant_exponents(degree)))

    def test_large_degree_skips_before_system_or_starters(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'out'
            for degree in (67,121):
                with patch('search_memory.available_ram_bytes',return_value=128*2**20), \
                     patch.object(h,'HarmonicSystem',side_effect=AssertionError('unexpected allocation')), \
                     patch.object(h,'mixed_shell',side_effect=AssertionError('unexpected start')), \
                     contextlib.redirect_stdout(io.StringIO()) as log:
                    h.main(['--degree',str(degree),'--start-points','84024','--out',str(out),
                            '--family','minimal_fully_symmetric','--seconds','1'])
                self.assertIn('no dense harmonic fit attempted',log.getvalue())
                self.assertIn(f'{h.invariant_count(degree)} invariant equations',log.getvalue())
                self.assertFalse(out.exists())

    def test_layout_budget_matches_dense_guard(self):
        orbits=[h.bs.Orbit('axis',[.5],.1), h.bs.Orbit('abc',[.2,.3,.4],.01)]
        K=h.invariant_count(3)
        unknowns,elems=h.layout_budget(orbits,K)
        self.assertEqual(unknowns,len(h.pack(orbits)))
        self.assertEqual(elems,K*unknowns+K*K+4*K*len(orbits))
        self.assertLess(h.minimum_dense_elements(K),h.memory_limit())
        system=h.HarmonicSystem(3)
        r,J=system.residual_jacobian(orbits,h.pack(orbits))
        self.assertEqual(J.shape,(K,unknowns))
        self.assertTrue(np.all(np.isfinite(J)))
        self.assertTrue(np.all(np.isfinite(r)))

if __name__=='__main__':
    unittest.main()
