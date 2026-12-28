"""Exact low-degree rank certificates and compact sibling starts."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations, product
from math import factorial
from types import SimpleNamespace
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import family_search as s

class SignedParityTests(unittest.TestCase):
    def test_exact_hammer_tensor_and_kruskal_columns(self):
        cols=[[F(1,2) if i==j else F(1,6) for i in range(4)] for j in range(4)]+[[F(1,4)]*4]
        weights=[F(9,20)]*4+[F(-4,5)]
        for idx in product(range(4),repeat=3):
            lhs=sum(w*c[idx[0]]*c[idx[1]]*c[idx[2]] for w,c in zip(weights,cols))
            rhs=F(factorial(3)*np.prod([factorial(idx.count(k)) for k in range(4)]).item(),factorial(6))
            self.assertEqual(lhs,rhs)
        for subset in combinations(range(5),4):
            for weighted in (False,True):
                A=[[cols[j][i]*(weights[j] if weighted else 1) for j in subset] for i in range(4)]
                self.assertEqual(s._eliminate(A,4)[0],4)
        self.assertTrue(all(sum(c)==1 and min(c)>0 for c in cols))
        self.assertEqual(s.admissible_lower_bound("x","tetra",3,"NI")[0],5)
        for q in ("PI","NO","PO"):
            self.assertEqual(s.admissible_lower_bound("x","tetra",3,q)[0],6)

    def test_exact_parity_bound_and_degree_seven_commutator(self):
        for quality in ("PI","NI","NO","PO"):
            for domain,degree,expected in (("cube",5,13),("cube",7,26),("square",7,12),
                                           ("square",9,17),("triangle",7,12),("tetra",7,24)):
                self.assertEqual(s.admissible_lower_bound("x",domain,degree,quality)[0],expected)
        self.assertEqual(s._commutator_bound("triangle",7),12)

    def test_compact_proved_sibling_is_not_accepted_without_fit(self):
        source=s.family_directory(s.RULES,s.PI[:-2]+"PO")/"tetra"/"CA-T3-06-22-PO-MPC.json"
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/(s.PI[:-2]+"NO")
            folder.mkdir()
            for fn in ("family.json","check.py"):
                shutil.copyfile(s.family_directory(s.RULES,folder.name)/fn,folder/fn)
            opts=SimpleNamespace(tries=1,timeout=10,seed=42)
            job=s.Search(folder,"tetra",6,opts,Path(tmp))
            self.assertEqual(job.upper,21)
            starts,labels=job.cross_quality_starts(21,np.random.default_rng(42))
            self.assertTrue(any(label.endswith(source.name) for label in labels))
            self.assertTrue(any(np.min(w)<0 for _,w in starts))
            self.assertTrue(all(len(x)==len(w)==21 for x,w in starts))
            self.assertIsNone(job.best)
            with patch.object(job,"fit") as fit, patch.object(job,"run") as run:
                job.free_search()
            self.assertTrue(fit.call_args_list[0].kwargs["warm_only"])
            self.assertIn("source_labels",fit.call_args_list[0].kwargs)
            self.assertTrue(run.called)
            self.assertIsNone(job.best)
if __name__=="__main__":
    unittest.main()
