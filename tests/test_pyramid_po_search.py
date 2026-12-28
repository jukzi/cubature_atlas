"""Regression for positive-exterior pyramid continuation and cubic impossibility."""
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
sys.path.insert(0,str(ROOT/"code"))
import family_search as search
import pyramid_po_search as po


class PyramidPOTests(unittest.TestCase):
    def source(self):
        return ROOT/"rules/atlas/asym/PI/pyramid/CA-P3-07-30-PI-MPC.json"

    def test_exact_cubic_positive_commutator_certificate(self):
        gram,C=search._pyramid_cubic_commutators()
        expected=[F(4,3),F(4,15),F(4,15),F(1,20)]
        self.assertEqual(gram,[[expected[i] if i==j else 0 for j in range(4)] for i in range(4)])
        for (i,j),matrix,upper,lower in zip(((1,2),(1,3),(2,3)),C,
                (F(32,135),F(1,60),F(1,60)),(F(-32,135),F(-4,45),F(-4,45))):
            want=[[F(0)]*4 for _ in range(4)]
            want[i][j],want[j][i]=upper,lower
            self.assertEqual(matrix,want)
        self.assertEqual(search._pyramid_cubic_positive_lower(),6)
        self.assertEqual(search.admissible_lower_bound("x","pyramid",3,"PO")[0],6)

    def test_actual_impossible_degree_three_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"minimal_pointcount_for_degree_n_PO"
            folder.mkdir()
            for fn in ("family.json","check.py"):
                shutil.copyfile(search.family_directory(search.RULES,folder.name)/fn,folder/fn)
            job=search.Search(folder,"pyramid",3,SimpleNamespace(tries=1,timeout=10,seed=42),Path(tmp))
            self.assertEqual((job.lower,job.upper),(6,5))
            with patch.object(job,"free_search") as fit:
                self.assertIsNone(job.solve())
            fit.assert_not_called()

    def test_mirror_basis_and_jacobian(self):
        r=po.fromsource(self.source(),7)
        res,J=po.system(7,r.typ,r.X,r.w)
        self.assertLess(np.max(abs(res)),1e-13)
        self.assertEqual(J.shape,(70,72))
        h=1e-6
        plus=po.Rule(r.typ,r.X.copy(),r.w.copy())
        minus=po.Rule(r.typ,r.X.copy(),r.w.copy())
        # First orbit is fixed in x=y: both coordinates move together.
        plus.X[0,:2]+=h;minus.X[0,:2]-=h
        fd=(po.system(7,plus.typ,plus.X,plus.w)[0]-po.system(7,minus.typ,minus.X,minus.w)[0])/(2*h)
        np.testing.assert_allclose(fd,J[:,0],rtol=1e-5,atol=1e-8)

    def test_actual_positive_exterior_continuation_and_cap(self):
        source=self.source()
        r=po.fromsource(source,7)
        self.assertIsNone(po.candidate(r,7,30,source,()))
        fit,err,_=po.fit(po.replace(r,(6,)),7,.35,time.monotonic()+15)
        self.assertLess(err,1e-11)
        candidate=po.candidate(fit,7,29,source,(6,))
        self.assertIsNotNone(candidate)
        self.assertEqual((candidate["points"],candidate["quality"]),(29,"PO"))
        self.assertGreater(min(candidate["weights"]),0)
        self.assertLess(search.atlas.margin("pyramid",np.asarray(candidate["nodes"])),-.01)
        self.assertIsNone(po.candidate(fit,7,28,source,(6,)))

    def test_dispatch_uses_proved_source_and_real_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"minimal_pointcount_for_degree_n_PO"
            folder.mkdir()
            for fn in ("family.json","check.py"):
                shutil.copyfile(search.family_directory(search.RULES,folder.name)/fn,folder/fn)
            job=search.Search(folder,"pyramid",7,SimpleNamespace(tries=1,timeout=50,seed=42),Path(tmp))
            with patch.object(job,"run") as run:
                self.assertFalse(job.pyramid_po_warm())
            call=run.call_args.args
            self.assertEqual(call[0],"pyramid_po_search.py")
            self.assertEqual(call[call.index("--max-points")+1],29)
            self.assertIn(self.source(),call)

if __name__=="__main__":
    unittest.main()
