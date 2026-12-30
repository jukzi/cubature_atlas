"""Actual numerical search routes and family dispatch for the new domains."""
import json
from pathlib import Path
import tempfile
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"),str(ROOT/"code")]
import time
import unittest

import numpy as np
import family_search as driver
import build_atlas as atlas
import gap_search
import new_domain_symmetric


class NewDomainSearchTests(unittest.TestCase):
    def test_domain_and_family_dispatch(self):
        for family in (driver.PI, "equal_weights", "theoretical_weights", "minimal_fully_symmetric"):
            self.assertTrue(set(driver.NEW_DOMAINS) <= set(driver.DOMAINS[family]))
        self.assertIn("shell",driver.DOMAINS["boundary_collocated"])
        self.assertNotIn("torus",driver.DOMAINS["boundary_collocated"])
        self.assertEqual(driver.size("sphere3",2),14)

    def test_actual_family_entrypoint(self):
        for domain in ("cylinder","cone","hyperball","sphere3"):
            with self.subTest(domain=domain), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)/driver.PI
                folder.mkdir()
                (folder/"family.json").write_text(json.dumps(
                    dict(id=driver.PI,role="own",quality="PI",tag="MPC")),encoding="utf8")
                (folder/"check.py").write_text('def check(rule): assert rule["quality"]=="PI"\n',encoding="utf8")
                rc = driver.main(folder,["--domain",domain,"--degree","1","--tries","2","--timeout","8"])
                self.assertEqual(rc,0)
                self.assertEqual(len(list(folder.rglob("CA-*.json"))),1)

    def test_projected_and_fixed_weight_fits(self):
        fixtures = [("shell",3,6,"MPC",True),("torus",1,2,"MPC",True),
                    ("cylinder",2,5,"MPC",False),("cone",2,5,"TW",False),
                    ("sphere3",3,8,"EQW",True),("hyperball",3,9,"MPC",True)]
        for dom,n,N,tag,central in fixtures:
            with self.subTest(domain=dom):
                result = gap_search.search(dom,n,tag,[N],42,4,None,central=central,deadline=time.monotonic()+8)
                self.assertIsNotNone(result)
                X,W = result
                self.assertEqual(atlas.quality(W.min(),atlas.margin(dom,X)),"PI")
                self.assertLess(atlas.moment_residual(dom,n,X,W),atlas.RES_TOL)
                if tag == "EQW":
                    self.assertEqual(W.max(),W.min())
                if tag == "TW":
                    self.assertLess(atlas.theoretical_weight_deviation(dom,X,W),atlas.THEO_WEIGHT_TOL)

    def test_full_orbit_candidates(self):
        for dom,n,cap in (("cone",1,5),("cylinder",3,20),("hyperball",3,30),("sphere3",3,20)):
            with self.subTest(domain=dom):
                result = new_domain_symmetric.search(dom,n,42,3,8,cap)
                self.assertIsNotNone(result)
                X,W = result
                self.assertLess(atlas.moment_residual(dom,n,X,W),atlas.RES_TOL)
                self.assertGreater(W.min(),0)
                if dom in ("hyperball","sphere3"):
                    self.assertEqual(atlas.rule_symmetry_key(dict(domain=dom,nodes=X,weights=W)),"full")


if __name__=="__main__":
    unittest.main()
