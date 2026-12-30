import sys
import json
import tempfile
import unittest
import warnings
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))

import numpy as np

import atlas_symmetry
import build_atlas
import volume_proof


def product_rule(dom, n):
    """Gauss-Legendre in z (cone: Gauss-Legendre on [0, 1] with the weight z^2 absorbed by enough nodes), Gauss-Legendre in r^2 and equally spaced angles."""
    m, K = n // 2 + 1, n + 1
    tx, tw = np.polynomial.legendre.leggauss(m)
    tx, tw = (tx + 1) / 2, tw / 2
    if dom == "cylinder":
        zx, zw = np.polynomial.legendre.leggauss(m)
    else:
        zx, zw = np.polynomial.legendre.leggauss(n // 2 + 2)
        zx, zw = (zx + 1) / 2, zw / 2
    X, W = [], []
    for z, wz in zip(zx, zw):
        for t, wt in zip(tx, tw):
            r = np.sqrt(t) * (1 if dom == "cylinder" else z)
            for j in range(K):
                a = 2 * np.pi * j / K
                X.append([r * np.cos(a), r * np.sin(a), z])
                W.append(wz * wt * np.pi / K * (1 if dom == "cylinder" else z * z))
    return X, W


class VolumeDomainsTest(unittest.TestCase):
    def test_volumes_and_moments(self):
        for dom, vol in (("cylinder", 2 * np.pi), ("cone", np.pi / 3)):
            exps, vals = build_atlas.monomials(dom, 4)
            val = {tuple(int(c) for c in e): v for e, v in zip(exps, vals)}
            self.assertAlmostEqual(val[(0, 0, 0)], vol)
            self.assertEqual(val[(1, 0, 0)], 0.0)
        exps, vals = build_atlas.monomials("cylinder", 4)
        val = {tuple(int(c) for c in e): v for e, v in zip(exps, vals)}
        self.assertAlmostEqual(val[(0, 0, 2)], 2 * np.pi / 3)
        self.assertAlmostEqual(val[(2, 0, 0)], np.pi / 2)
        exps, vals = build_atlas.monomials("cone", 4)
        val = {tuple(int(c) for c in e): v for e, v in zip(exps, vals)}
        self.assertAlmostEqual(val[(0, 0, 1)], np.pi / 4)

    def test_fixed_node_interpolatory_proof(self):
        points = [[Fraction(1,10),0,Fraction(3,4)],
                  [0,Fraction(1,10),Fraction(3,4)],
                  [Fraction(-1,10),Fraction(-1,10),Fraction(7,10)],
                  [0,0,Fraction(9,10)]]
        for dom in ("cone","cylinder"):
            X = points if dom=="cone" else [[x,y,z-Fraction(3,4)] for x,y,z in points]
            w = volume_proof.fixed_node_weights(dom,1,X)
            self.assertTrue(all(v>0 for v in w))
            W = [Fraction(float(v.mid())) for v in w]
            stored,exist = volume_proof.check(dom,1,X,W)
            self.assertTrue(stored["res_ok"] and exist["proved"],exist)
            self.assertEqual(exist["mode"],"volume-fixed-node-arb")
            self.assertEqual(exist["quality_proved"],"PI")
            W[0] += Fraction(1,10**5)
            self.assertFalse(volume_proof.prove_fixed_nodes(dom,1,X,W)["proved"])
            flat = [[x,y,0] for x,y,z in X]
            self.assertIsNone(volume_proof.fixed_node_weights(dom,1,flat))

    def test_refine_weights_preserves_coordinates(self):
        from refine_volume_interpolation import refine
        data={"id":"CA-K3-01-4-PI-INTP","origin":"found","domain":"cone",
              "degree":1,"status":"proposed","method":"Test.",
              "reproduce":{"command":"test","seed":1},
              "nodes":[[0.1,0,0.75,0.3],[0,0.1,0.75,0.3],[-0.1,-0.1,0.7,0.3],[0,0,0.9,0.1]]}
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"candidate.json"
            dst=Path(tmp)/"refined.json"
            src.write_text(json.dumps(data))
            self.assertTrue(refine(src,dst)["proved"])
            result=json.loads(dst.read_text())
            self.assertEqual([p[:3] for p in data["nodes"]],[p[:3] for p in result["nodes"]])
            self.assertTrue(result["reproduce"]["command"].startswith("test && "))
            self.assertTrue(result["method"].endswith("Test."))

    def test_margin(self):
        self.assertAlmostEqual(build_atlas.margin("cylinder", np.array([[0.5, 0, 0.5]])), 0.5)
        self.assertAlmostEqual(build_atlas.margin("cone", np.array([[0.25, 0, 0.5]])), 0.25)
        self.assertLess(build_atlas.margin("cone", np.array([[0.6, 0, 0.5]])), 0)

    def test_symmetry_of_cylinder_rule(self):
        X, W = product_rule("cylinder", 3)
        rule = dict(domain="cylinder", nodes=np.array(X), weights=np.array(W))
        # 4 rotations, 4 mirrors and z -> -z
        self.assertEqual(atlas_symmetry.rule_symmetry_key(rule), "g16")

    def test_product_rules_are_proved(self):
        for dom, n in (("cylinder", 5), ("cone", 5)):
            X, W = product_rule(dom, n)
            Xq = [[Fraction(float(c)) for c in p] for p in X]
            Wq = [Fraction(float(w)) for w in W]
            stored, exist = volume_proof.check(dom, n, Xq, Wq)
            self.assertTrue(exist["proved"], exist)
            self.assertTrue(stored["res_ok"], stored)
            Xq[0][2] += Fraction(1, 10 ** 6)
            self.assertFalse(volume_proof.check(dom, n, Xq, Wq)[1]["proved"])


    def test_axial_equal_weights_constant_is_identity(self):
        # The cone centroid has height 3/4. Two opposite points integrate
        # degree one and each weight is exactly volume/2 in the proof.
        X = [[.2, 0., .75], [-.2, 0., .75]]
        W = [np.pi/6]*2
        equal = volume_proof.prove_axial("cone", 1, X, W)
        self.assertTrue(equal["proved"], equal)
        self.assertEqual(equal["equations"], 1)
        self.assertEqual(equal["weights_proved"], "P")
        # A non-equal-weight orbit system retains its constant equation.
        # Asymmetric degree-one nodes need two different weights; sum all
        # masses exactly to the volume, and satisfy the first moments.
        X2 = [[.2, 0., .75], [-.1, 0., .75]]
        W2 = [np.pi/9, 2*np.pi/9]
        unequal = volume_proof.prove_axial("cone", 1, X2, W2)
        self.assertTrue(unequal["proved"], unequal)
        self.assertEqual(unequal["equations"], 3)
        moved = [[.2, 0., .751], [-.2, 0., .751]]
        self.assertFalse(volume_proof.prove_axial("cone", 1, moved, W)["proved"])

    def test_axial_proof(self):
        # five-fold rotation: not a group of signed permutations, so only the orbit system in cylindrical functions applies
        for dom in ("cylinder", "cone"):
            X, W = product_rule(dom, 4)
            exist = volume_proof.prove_axial(dom, 4, X, W)
            self.assertTrue(exist["proved"], exist)
            self.assertEqual(exist["rotation_order"], 5)
            moved = [list(p) for p in X]
            moved[0][2] += 1e-6
            self.assertFalse(volume_proof.prove_axial(dom, 4, moved, W)["proved"])


class SymmetricProofTest(unittest.TestCase):
    """Rules whose plain system is rank deficient are proved in the system reduced by their symmetry group (Stroud 1961)."""

    def rules(self):
        import import_stroud_1961
        return {(r["domain"], r["points"]): r for r in import_stroud_1961.rules()}

    def test_all_stroud_rules_are_proved(self):
        for key, r in self.rules().items():
            stored, exist = volume_proof.check(r["domain"], 3, r["nodes"], r["weights"])
            self.assertTrue(stored["res_ok"] and exist["proved"], key)
            self.assertEqual(exist["quality_proved"], r["quality"], key)

    def test_perturbed_rules_are_rejected(self):
        for key, r in self.rules().items():
            for what in ("nodes", "weights"):
                nodes = [list(p) for p in r["nodes"]]
                weights = list(r["weights"])
                if what == "nodes":
                    nodes[-1][2] += 1e-6
                else:
                    weights[0] += 1e-6
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    stored, exist = volume_proof.check(r["domain"], 3, nodes, weights)
                self.assertFalse(stored["res_ok"] and exist["proved"], (key, what))


if __name__ == "__main__":
    unittest.main()