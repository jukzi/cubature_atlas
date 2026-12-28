"""Disk Best symmetric uses the D2 convention, without changing true group keys."""
import runpy
import math
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import atlas_symmetry as sym
import build_atlas as atlas
import family_checks as checks

FAMILY_CHECK=runpy.run_path(str(ROOT/"rules/minimal_fully_symmetric/check.py"),run_name="best_symmetric_check")["check"]


def disk(points, weights=None):
    n=len(points)
    rid=f"CA-B2-01-{n}-PI-MSYM"
    return dict(id=rid,domain="disk",family="minimal_fully_symmetric",degree=1,
                points=n,dimension=2,quality="PI",origin="found",status="proven",
                nodes=[list(p) for p in points],
                weights=weights if weights is not None else [math.pi/n]*n,
                _path=str(ROOT/"rules/minimal_fully_symmetric/disk"/(rid+".json")))


def regular(k):
    return disk([(0.6*math.cos(2*math.pi*i/k),0.6*math.sin(2*math.pi*i/k)) for i in range(k)])


class DiskBestSymmetricTests(unittest.TestCase):
    def assert_disposition(self,rule,key,eligible):
        self.assertEqual(sym.rule_symmetry_key(rule),key)
        self.assertEqual(sym.best_symmetric_rule(rule),eligible)
        rule["symmetry"]=key
        if eligible:
            FAMILY_CHECK(rule)
        else:
            with self.assertRaisesRegex(ValueError,"even dihedral"):
                FAMILY_CHECK(rule)
        errors=atlas._check_rule_data("minimal_fully_symmetric","MSYM","PI","disk",rule,rule["id"]+".json",require_proof=True)
        if eligible:
            self.assertEqual(errors,[])
        else:
            self.assertTrue(any("even dihedral" in e for e in errors),errors)
        # actual labels stay unchanged, not coerced to "full"
        self.assertEqual(rule["symmetry"],key)

    def test_weighted_axes_and_even_higher_groups(self):
        self.assert_disposition(disk([(x,y) for x in (-0.3,0.3) for y in (-0.5,0.5)]),"d2",True)
        self.assert_disposition(regular(4),"d4",True)
        self.assert_disposition(regular(6),"d6",True)
        self.assert_disposition(regular(3),"d3",False)

    def test_pure_central_symmetry_does_not_qualify(self):
        r=disk([(0.18,0.21),(-0.18,-0.21),(0.5,0.06),(-0.5,-0.06)],
               [math.pi/6,math.pi/6,math.pi/3,math.pi/3])
        self.assert_disposition(r,"c2",False)

    def test_exact_centre_special_case(self):
        self.assert_disposition(disk([(0.,0.)]),"none",True)
        self.assertFalse(sym.best_symmetric_rule(disk([(1e-14,0.)])))

    def test_symmetry_workspace_cites_disk_convention_in_all_languages(self):
        for lang in ("en","de","ru","zh"):
            strings=json.loads((ROOT/"i18n"/(lang+".json")).read_text(encoding="utf-8"))
            note=strings["symDiskRead"]
            self.assertIn("D<sub>2</sub>",note)
            self.assertIn('href="#r45"',note)
            self.assertIn("C<sub>2</sub>",note)

    def test_ordinary_full_checker_and_other_domains_unchanged(self):
        disk_rule=regular(4)
        with self.assertRaisesRegex(ValueError,"full symmetry required"):
            checks.full(disk_rule)
        r=dict(domain="square",nodes=[[x,y] for x in (-0.4,0.4) for y in (-0.4,0.4)],weights=[1.0]*4)
        self.assertEqual(sym.rule_symmetry_key(r),"full")
        self.assertTrue(sym.best_symmetric_rule(r))
        r2=dict(domain="square",nodes=[[x,y] for x in (-0.3,0.3) for y in (-0.5,0.5)],weights=[1.0]*4)
        self.assertFalse(sym.best_symmetric_rule(r2))


if __name__=="__main__":
    unittest.main()
