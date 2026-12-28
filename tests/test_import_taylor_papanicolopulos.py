"""Unit tests for the Taylor (2008) and Papanicolopulos (2015, 2016) literature families."""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import build_atlas
from rule_io import unpack_rule
from rule_paths import family_directory, domain_directory


class TaylorPapanicolopulosTests(unittest.TestCase):
    """Verify metadata, counts, and moment accuracy for TA, PP15, and PP16."""

    def test_family_metadata_and_readmes_exist(self):
        expected = {
            "taylor_2008": ("TA", "literature", "PI"),
            "papanicolopulos_2015": ("PP15", "literature", "PI"),
            "papanicolopulos_2016": ("PP16", "literature", "PI"),
        }
        for fid, (tag, role, qual) in expected.items():
            fdir = str(family_directory(os.path.join(ROOT, "rules"), fid))
            fp = os.path.join(fdir, "family.json")
            rp = os.path.join(fdir, "README.md")
            self.assertTrue(os.path.isfile(fp), fp)
            self.assertTrue(os.path.isfile(rp), rp)
            with open(fp, encoding="utf8") as fh:
                meta = json.load(fh)
            self.assertEqual(meta["id"], fid)
            self.assertEqual(meta["tag"], tag)
            self.assertEqual(meta["role"], role)
            self.assertEqual(meta["quality"], qual)
            self.assertTrue(meta["name"]["en"] and meta["name"]["de"])
            self.assertTrue(meta["description"]["en"] and meta["description"]["de"])

    def test_expected_rule_counts_and_proofs_present(self):
        expected_counts = {
            ("taylor_2008", "square"): 2,
            ("taylor_2008", "triangle"): 3,
            ("papanicolopulos_2015", "triangle"): 8,
            ("papanicolopulos_2016", "triangle"): 13,
        }
        for (fid, dom), count in expected_counts.items():
            ddir = str(domain_directory(os.path.join(ROOT, "rules"), fid, dom))
            jsons = sorted(f for f in os.listdir(ddir) if f.endswith(".json"))
            self.assertEqual(len(jsons), count, f"{fid}/{dom}")
            for fn in jsons:
                jp = os.path.join(ddir, fn)
                pp = os.path.splitext(jp)[0] + ".proof"
                self.assertTrue(os.path.isfile(pp), pp)
                with open(jp, encoding="utf8") as fh:
                    rule = unpack_rule(json.load(fh))
                self.assertEqual(rule["status"], "proven")
                X = np.array(rule["nodes"], dtype=float)
                W = np.array(rule["weights"], dtype=float)
                res = build_atlas.moment_residual(dom, rule["degree"], X, W)
                self.assertLess(res, 1e-13, fn)
                self.assertGreater(float(W.min()), 0.0, fn)
                self.assertGreaterEqual(build_atlas.margin(dom, X), -build_atlas.INSIDE_TOL, fn)


if __name__ == "__main__":
    unittest.main()
