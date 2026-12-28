"""Regression tests for fixed uniform spherical harmonic searches."""
import itertools
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"),str(ROOT/"tools")]
import sphere_grid_search as sg
from rule_io import load_rule,write_rule


class SphereGridWarmTests(unittest.TestCase):
    def fit_tetrahedron(self,source_degree):
        # Tetrahedron is an exact 2-design but has only 8 spherical
        # coordinates, versus 9 moment rows including the fixed constant.
        X=np.array([p for p in itertools.product((-1,1),repeat=3)
                    if math.prod(p)==1],float)/math.sqrt(3)
        W=np.full(4,math.pi)
        self.assertTrue(sg.valid(2,X,W,True))
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            source=folder/"source.json"
            write_rule(source,dict(id=f"CA-S2-{source_degree:02}-4-PI-EQW",
                                   domain="sphere",degree=source_degree,points=4,
                                   dimension=3,family="equal_weights",quality="PI",
                                   status="proposed",origin="found",
                                   nodes=X.tolist(),weights=W.tolist()))
            sg.main(["--degree","2","--family","theoretical_weights","--mode","free",
                     "--from-rule",str(source),"--points","4","--tries","1",
                     "--seconds","2","--out",str(folder/"out")])
            files=list((folder/"out").glob("CA-*.json"))
            self.assertEqual(len(files),1)
            r=load_rule(files[0])
            self.assertEqual((r["family"],r["degree"],r["points"]),
                             ("theoretical_weights",2,4))
            self.assertTrue(sg.valid(2,np.asarray(r["nodes"]),np.asarray(r["weights"]),True))

    def test_fixed_coordinate_count_excludes_constant(self):
        self.fit_tetrahedron(1)

    def test_valid_warm_incumbent_is_written_before_reduction(self):
        self.fit_tetrahedron(2)


if __name__=="__main__":
    unittest.main()
