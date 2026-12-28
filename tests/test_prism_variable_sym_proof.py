"""Variable D3h masses: exact orbit matching and strict positive interval proof."""
from fractions import Fraction as Q
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import prism_equal_sym_proof as P
import verify_rigorous as V


def load_exact(path):
    r = json.loads(path.read_text(encoding="utf-8"), parse_float=Q)
    nodes = [tuple(Q(v) for v in row[:-1]) for row in r["nodes"]]
    weights = [Q(row[-1]) for row in r["nodes"]]
    return nodes, weights


@unittest.skipUnless(importlib.util.find_spec("flint"), "python-flint not installed")
class PrismVariableD3hTests(unittest.TestCase):
    def test_existing_literature_rules_and_wrong_orbit_weights(self):
        for degree,count in [(9,60),(17,299)]:
            with self.subTest(degree=degree):
                path=ROOT/f"rules/literature/3d/diallo_worku_2026/prism/CA-W3-{degree:02d}-{count}-PI-DW.json"
                x,w=load_exact(path)
                result=P.prove(degree,x,w,variable_weights=True)
                self.assertTrue(result["proved"],result)
                self.assertEqual(result["mode"],"prism-d3h-variable")
                self.assertEqual(result["equations"],len(P.invariant_rows(degree))+1)
                self.assertTrue(result["pos"])
                self.assertLess(result["dist"],1e-8)
                # Change one but not all equal-image weights; exact match guard
                # must reject rather than silently average an asymmetric rule.
                orbits=P.detect_orbits(x)
                large=next(o for o in orbits if len(o.match)>1)
                idx=x.index(tuple(large.match[0][1]))
                wrong=list(w)
                wrong[idx]+=Q(1,1000)
                self.assertFalse(P.prove(degree,x,wrong,variable_weights=True)["proved"])

    def test_strict_verifier_selects_variable_weight_route(self):
        path=ROOT/"rules/literature/3d/diallo_worku_2026/prism/CA-W3-09-60-PI-DW.json"
        with patch.object(V,"prove",side_effect=AssertionError("unexpected full-system proof")):
            result=V.check_rule(path)
        self.assertEqual(V.verdict(result),(True,True))
        self.assertEqual(result["exist"]["mode"],"prism-d3h-variable")
        self.assertEqual(result["exist"]["quality_proved"],"PI")
