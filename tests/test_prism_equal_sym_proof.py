"""Small exact D3h invariant proof and conservative failure guards."""
from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path
import sys
import unittest
import importlib.util

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import prism_equal_sym_proof as P


def product_rule():
    z=Q("0.577350269189625764509148780502")
    nodes=[(a,b,s*z) for a,b,c in set(permutations([Q(2,3),Q(1,6),Q(1,6)])) for s in (-1,1)]
    return nodes,[Q(1,6)]*6


class PrismD3hProofTests(unittest.TestCase):
    def test_exact_orbit_and_invariant_dimension(self):
        nodes, weights=product_rule()
        groups=P.detect_orbits(nodes)
        self.assertEqual(len(groups),1)
        self.assertEqual(len(groups[0].params),2)
        self.assertEqual(len(P.invariant_rows(2)),2)
        self.assertEqual(len(P.invariant_rows(21)),213)
        perturbed=list(nodes)
        x,y,z=perturbed[0]
        perturbed[0]=(x+Q(1,100),y,z)
        self.assertIsNone(P.detect_orbits(perturbed))
        self.assertIsNone(P.detect_orbits(nodes[:-1]))

    @unittest.skipUnless(importlib.util.find_spec("flint"),"python-flint not installed")
    def test_fixed_equal_weight_krawczyk(self):
        nodes,weights=product_rule()
        result=P.prove(2,nodes,weights)
        self.assertTrue(result["proved"],result)
        self.assertEqual(result["equations"],2)
        self.assertEqual(result["unknowns"],2)
        self.assertTrue(result["pos"])
        self.assertLess(result["dist"],1e-20)
        self.assertFalse(P.prove(3,nodes,weights)["proved"])
        weights[0]+=Q(1,100)
        self.assertFalse(P.prove(2,nodes,weights)["proved"])

    @unittest.skipUnless(importlib.util.find_spec("flint"),"python-flint not installed")
    def test_strict_verifier_selects_fixed_equal_weight_route(self):
        import json
        import tempfile
        from unittest.mock import patch
        import verify_rigorous as V
        nodes, weights = product_rule()
        rule = dict(id="CA-W3-02-6-PI-EQW", family="equal_weights", domain="prism", dimension=3,
                    degree=2, points=6, quality="PI", symmetry="full", status="proposed",
                    nodes=[[float(v) for v in node]+[float(w)] for node,w in zip(nodes,weights)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rule.json"
            path.write_text(json.dumps(rule),encoding="utf8")
            with patch.object(V,"prove",side_effect=AssertionError("unexpected unrestricted proof")):
                result = V.check_rule(path)
            self.assertEqual(V.verdict(result),(True,True))
            self.assertEqual(result["exist"]["mode"],"prism-d3h-equal")
            self.assertEqual(result["exist"]["quality_proved"],"PI")


if __name__=="__main__":
    unittest.main()
