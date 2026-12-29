"""Memory-aware, certified streamed D3h prism proof regressions."""
from fractions import Fraction as Q
import importlib.util
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import prism_equal_sym_proof as P
import prism_proof as F
import verify_rigorous as V


class PrismLargeProofTests(unittest.TestCase):
    def test_workspace_is_ram_based_not_previous_fixed_element_cap(self):
        pairs = [(2061,2504), (2565,3385), (2845,3771), (3145,4233)]
        self.assertTrue(all(m*q > 5_000_000 for m,q in pairs))
        with patch.object(P,"workspace_budget_bytes",return_value=4*1024**3):
            self.assertTrue(all(P.system_fits(m,q) for m,q in pairs))
            self.assertFalse(P.system_fits(4,3))
        with patch.object(P,"workspace_budget_bytes",return_value=1):
            self.assertFalse(P.system_fits(2061,2504))
        with patch("search_memory.workspace_budget_bytes",return_value=4*1024**3):
            # The unrestricted 4N-column matrix is a different calculation.
            self.assertFalse(F.full_system_fits(49,7308,exact_product=False))
            self.assertFalse(F.full_system_fits(49,7308))
            self.assertTrue(F.full_system_fits(9,60))

    @unittest.skipUnless(importlib.util.find_spec("flint"),"python-flint not installed")
    def test_outward_blas_enclosure_and_block_partition(self):
        f=F._flint()
        A=np.array([[.75,-.125],[.125,.75]])
        J=f.arb_mat(2,2,[f.arb("1.2 +/- 0.01"),f.arb("0.1 +/- 0.001"),
                         f.arb("-0.1 +/- 0.001"),f.arb("1.2 +/- 0.01")])
        blocks=[(i,f.arb_mat(2,1,[J[0,i],J[1,i]])) for i in range(2)]
        sums=P.float_row_sums(A,blocks)
        # Exact products at all corners of the interval box; convexity
        # of the absolute row sum bounds every interior matrix as well.
        Ac=f.arb_mat(2,2,map(float,A.ravel()))
        for bits in itertools.product((0,1),repeat=4):
            corner=f.arb_mat(2,2,[v.upper() if b else v.lower()
                                  for v,b in zip(J.entries(),bits)])
            prod=Ac*corner
            for i in range(2):
                want=sum(abs(f.arb(i==j)-prod[i,j]) for j in range(2))
                self.assertTrue(f.arb(float(sums[i])) >= want)
        with self.assertRaises(ValueError):
            P.float_row_sums(A,blocks[:1])

    @unittest.skipUnless(importlib.util.find_spec("flint"),"python-flint not installed")
    def test_real_rule_through_certified_float_and_small_column_blocks(self):
        path=ROOT/"rules/literature/3d/prism/sym/diallo_worku_2026/CA-W3-09-60-PI-DW.json"
        # Force the float path and multiple small blocks without requiring a
        # huge fixture. The full strict verifier cannot fall back.
        with patch.object(P,"COLUMN_BLOCK",4), patch.object(P,"system_fits",side_effect=lambda m,q,exact_product=False: not exact_product), patch.object(V,"prove",side_effect=AssertionError("unexpected full proof")):
            result=V.check_rule(path)
        self.assertEqual(V.verdict(result),(True,True))
        self.assertEqual(result["exist"]["mode"],"prism-d3h-variable")

    def test_failed_reduced_proof_reports_memory_instead_of_attempting_unrestricted(self):
        path=ROOT/"rules/literature/3d/prism/sym/diallo_worku_2026/CA-W3-09-60-PI-DW.json"
        with patch.object(P,"prove",return_value=dict(proved=False,reason="a reduced failure")), patch.object(F,"full_system_fits",return_value=False), patch.object(V,"rational_witness",return_value=None), patch.object(V,"prove",side_effect=AssertionError("unexpected full proof")), patch.object(F,"check",side_effect=AssertionError("unexpected orthogonal proof")):
            result=V.check_rule(path)
        self.assertEqual(V.verdict(result),(True,False))
        self.assertEqual(result["exist"]["reason"],"a reduced failure")
        self.assertIn("workspace",result["exist"]["unrestricted_fallback"])


if __name__=="__main__":
    unittest.main()
