"""Orthogonal Ball fixed-mass solver regression."""
import json
import math
import os
from pathlib import Path
import tempfile
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"tools")]
import ball_equal_free_search as b
from rule_io import write_rule
import verify_rigorous as vr


class BallEqualFreeTests(unittest.TestCase):
    def test_cartesian_basis_and_mapped_jacobian(self):
        rng=np.random.default_rng(42)
        p=rng.normal(size=(12,3))*.4
        direction=rng.normal(size=p.shape)
        for central in (False,True):
            s=b.System(5,central)
            res,J=s.eval(p)
            h=1e-6
            numeric=(s.eval(p+h*direction)[0]-s.eval(p-h*direction)[0])/(2*h)
            np.testing.assert_allclose(J@direction.ravel(),numeric,atol=2e-8,rtol=2e-7)
            if central:
                self.assertTrue(np.all(s.rows.sum(1)%2==0))
            else:
                self.assertEqual(len(res),math.comb(8,3)-1)
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA")=="1":
            self.assertIsNotNone(b._basis_fast)
            self.assertTrue(b._basis_fast.nopython_signatures)
            # Cached enclosing kernels need not initialize the helper dispatcher
            # again. Test the compiled helper directly against its Python recurrence.
            for fast, reference in zip(b._tables_fast(.2, .8, 5, 1.5),
                                       b._tables(.2, .8, 5, 1.5)):
                np.testing.assert_array_equal(fast, reference)
            self.assertTrue(b._tables_fast.nopython_signatures)
            self.assertTrue(all(len(sig) == 4 for sig in b._basis_fast.signatures))

    def test_ball_equal_weights_and_count_budget(self):
        X=b.halton_points(20,42)
        w=b.fixed_weights(len(X))
        self.assertEqual(len(set(w)),1)
        self.assertAlmostEqual(w.sum(),b.VOLUME)
        self.assertEqual(b.count_ladder(338,4),[338,372,400,440])

    def test_matching_sidecar_required_for_equal_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"CA-B3-03-6-PI-EQW.json"
            X=np.r_[np.eye(3),-np.eye(3)]*np.sqrt(.6)
            W=b.fixed_weights(6)
            r=dict(id=p.stem,domain="ball",family="equal_weights",dimension=3,
                   degree=3,points=6,quality="PI",origin="found",status="proven",
                   nodes=X.tolist(),weights=W.tolist())
            write_rule(p,r)
            self.assertIsNone(b.ready_equal_source(p,10))
            proof=vr.check_rule(p);ok1,ok2=vr.verdict(proof)
            self.assertTrue(ok1 and ok2)
            proof.update(ok_stored=ok1,ok_exist=ok2)
            p.with_suffix(".proof").write_text(json.dumps(proof))
            self.assertIsNotNone(b.ready_equal_source(p,10))
            self.assertIsNone(b.ready_equal_source(p,5))
            r["weights"]=[float(v)*1.00001 for v in W]
            write_rule(p,r)
            self.assertIsNone(b.ready_equal_source(p,10))


if __name__=="__main__":
    unittest.main()
