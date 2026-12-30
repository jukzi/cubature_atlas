"""Strict compact-shell checks with exact full signed-permutation reconstruction."""
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import shell_proof as shell


def expand(orbits):
    X,W=[],[]
    for values,weight in orbits:
        rep=tuple(F(v) for v in values)
        nodes=sorted({tuple(s*x for s,x in zip(sign,p))
                      for p in set(permutations(rep)) for sign in product((-1,1),repeat=3)})
        X.extend(map(list,nodes))
        W.extend([F(weight)]*len(nodes))
    return X,W


class CompactShell(unittest.TestCase):
    def test_exact_orbits_and_rational_invariant_proof(self):
        for degree,count,orbits in [
            (3,6,[(("0","0","0.8150372471769093"),"0.6108652381980153")]),
            (5,14,[(("0","0","0.7255287837654639"),"0.42854430599353016"),
                   (("0.5739930491629682",)*3,"0.13674069915336381")]),
            (7,32,[(("0","0","0.6188856432333658"),"0.18765123402065997"),
                   (("0","0","0.9508031605874531"),"0.07554481052256003"),
                   (("0","0.6710177273961249","0.6710177273961249"),"0.07269340906010495"),
                   (("0.4711255055822819",)*3,"0.15171178165093904")]),
        ]:
            with self.subTest(degree=degree):
                X,W=expand(orbits)
                self.assertEqual(len(W),count)
                stored,exist=shell.compact_shell_proof(degree,X,W)
                self.assertTrue(stored["res_ok"])
                self.assertTrue(exist["proved"])
                self.assertEqual(exist["mode"],"shell-compact-oh")
                self.assertEqual(exist["quality_proved"],"PI")
                self.assertLess(exist["dist"],1e-10)
                # The exact signed/permutation proof must not silently average
                # even an extremely small discrepancy in a nonrepresentative weight.
                W[-1]+=F(1,10**18)
                self.assertIsNone(shell.compact_orbits(X,W))
                self.assertFalse(shell.compact_shell_proof(degree,X,W)[1]["proved"])

if __name__=="__main__":
    unittest.main()
