import sys
import unittest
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
                stored, exist = volume_proof.check(r["domain"], 3, nodes, weights)
                self.assertFalse(stored["res_ok"] and exist["proved"], (key, what))


if __name__ == "__main__":
    unittest.main()