"""Regression tests for fixed uniform spherical harmonic searches."""
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"),str(ROOT/"tools")]
import sphere_grid_search as sg
from rule_io import _Number,content_sha,load_rule,write_rule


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
                                   status="proposed",origin="literature",
                                   author="Regression fixture author",reference=7,
                                   source="Regression fixture citation",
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
            self.assertEqual(r["reference"],7)
            self.assertNotIn("copied_from",r)
            if source_degree==2:
                self.assertEqual(r["origin"],"literature")
                self.assertEqual(r["author"],"Regression fixture author")
                self.assertEqual(r["source"],"Regression fixture citation")
                self.assertEqual(content_sha(source.read_text()),content_sha(files[0].read_text()))
            else:
                self.assertEqual(r["origin"],"found")
                self.assertEqual(r["author"],"Cubature Atlas numerical search")
                self.assertIn("Regression fixture author",r["source"])
                self.assertIn("Regression fixture citation",r["source"])

    def test_fixed_coordinate_count_excludes_constant(self):
        self.fit_tetrahedron(1)

    def test_valid_warm_incumbent_is_written_before_reduction(self):
        self.fit_tetrahedron(2)

    def test_exact_canonical_copy_retains_literal_provenance(self):
        # The decimal tokens intentionally have more digits than binary64.
        # The synthetic matching proof sidecar tests metadata routing only;
        # CI independently authenticates the real base proof for actual copies.
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            relative=Path("rules/atlas/asym/equal_weights/sphere/CA-S2-02-4-PI-EQW.json")
            source=folder/relative
            source.parent.mkdir(parents=True)
            X=[[_Number(("-" if s<0 else "")+"0.5773502691896257645") for s in signs]
               for signs in itertools.product((-1,1),repeat=3) if math.prod(signs)==1]
            W=[_Number("3.1415926535897932384626")]*4
            write_rule(source,dict(id=source.stem,domain="sphere",degree=2,points=4,
                                  dimension=3,family="equal_weights",quality="PI",
                                  status="proven",origin="literature",
                                  author="Regression fixture author",reference=7,
                                  source="Regression fixture citation",
                                  reproduce=dict(script="code/source.py",seed=37,command="python code/source.py"),
                                  nodes=X,weights=W))
            sha=content_sha(source.read_text())
            source.with_suffix(".proof").write_text(json.dumps(dict(
                sha=sha,ok_stored=True,ok_exist=True,exist=dict(quality_proved="PI"))))
            with patch.object(sg,"ROOT",folder):
                sg.main(["--degree","2","--family","theoretical_weights","--mode","free",
                         "--from-rule",str(source),"--points","4","--tries","1",
                         "--seconds","2","--out",str(folder/"out")])
            target=next((folder/"out").glob("CA-*.json"))
            r=load_rule(target)
            self.assertEqual(content_sha(target.read_text()),sha)
            self.assertEqual(r["copied_from"],relative.as_posix())
            self.assertEqual(r["origin"],"literature")
            self.assertEqual(r["author"],"Regression fixture author")
            self.assertEqual(r["source"],"Regression fixture citation")
            self.assertEqual(r["reference"],7)
            self.assertEqual(r["reproduce"]["script"],"code/source.py")
            self.assertEqual(r["reproduce"]["seed"],37)
            self.assertTrue(r["reproduce"]["command"].startswith("python code/source.py && "))


if __name__=="__main__":
    unittest.main()
