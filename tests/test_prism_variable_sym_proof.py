"""Variable D3h masses: exact orbit matching and strict interval sign proof."""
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
                path=ROOT/f"rules/literature/3d/prism/sym/diallo_worku_2026/CA-W3-{degree:02d}-{count}-PI-DW.json"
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

    def test_exterior_signed_or_positive_rule_uses_invariant_proof(self):
        for quality, nodes, weights in (
            ("PO", [(Q(1,3),Q(1,3),Q(-6,5)),(Q(1,3),Q(1,3),Q(6,5))],
             [Q(1,2),Q(1,2)]),
            ("NO", [(Q(1,3),Q(1,3),Q(-6,5)),(Q(1,3),Q(1,3),Q(0)),(Q(1,3),Q(1,3),Q(6,5))],
             [Q(1),Q(-1),Q(1)]),
            ("NI", [(Q(1,3),Q(1,3),Q(-4,5)),(Q(1,3),Q(1,3),Q(0)),(Q(1,3),Q(1,3),Q(4,5))],
             [Q(1),Q(-1),Q(1)]),
        ):
            with self.subTest(quality=quality), tempfile.TemporaryDirectory() as tmp:
                rule = dict(id="CA-W3-01-%d-%s-TEST"%(len(weights),quality), family="test",
                            domain="prism", dimension=3, degree=1, points=len(weights),
                            quality=quality, symmetry="full", status="proposed",
                            nodes=[[float(v) for v in node]+[float(w)] for node,w in zip(nodes,weights)])
                path = Path(tmp)/"rule.json"
                path.write_text(json.dumps(rule), encoding="utf8")
                with patch.object(V, "prove", side_effect=AssertionError("unexpected full-system proof")):
                    result = V.check_rule(path)
                self.assertEqual(V.verdict(result), (True, True), result)
                self.assertEqual(result["exist"]["mode"], "prism-d3h-variable")
                self.assertEqual(result["exist"]["quality_proved"], quality)
                self.assertEqual(result["exist"]["pos"], quality[0]=="P")
                self.assertEqual(result["exist"]["neg"], quality[0]=="N")
                self.assertLess(result["exist"]["dist"],1e-12)

                if quality[0]=="N":
                    # Equal-weight route remains restricted to positive rules,
                    # and an asymmetric signed orbit must not be averaged.
                    self.assertFalse(P.prove(1,nodes,weights)["proved"])
                    wrong=list(weights)
                    wrong[-1]+=Q(1,1000)
                    self.assertFalse(P.prove(1,nodes,wrong,variable_weights=True)["proved"])

    def test_strict_verifier_selects_variable_weight_route(self):
        path=ROOT/"rules/literature/3d/prism/sym/diallo_worku_2026/CA-W3-09-60-PI-DW.json"
        with patch.object(V,"prove",side_effect=AssertionError("unexpected full-system proof")):
            result=V.check_rule(path)
        self.assertEqual(V.verdict(result),(True,True))
        self.assertEqual(result["exist"]["mode"],"prism-d3h-variable")
        self.assertEqual(result["exist"]["quality_proved"],"PI")
