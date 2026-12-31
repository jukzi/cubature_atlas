"""The domains with the weight exp(-r^2): moments, symmetry aliases and the interval proof."""
import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import atlas_symmetry
import build_atlas
import gauss_weight_proof

DOMAINS = {"line_gauss": 1, "plane_gauss": 2, "space_gauss": 3, "hyperspace_gauss": 4}


def hermite_product(d, m):
    x, w = np.polynomial.hermite.hermgauss(m)
    X = np.array(list(itertools.product(x, repeat=d)))
    W = np.array([np.prod(c) for c in itertools.product(w, repeat=d)])
    return X, W


class GaussWeightDomainTests(unittest.TestCase):
    def test_moments_of_product_rules(self):
        for dom, d in DOMAINS.items():
            X, W = hermite_product(d, 3)
            self.assertAlmostEqual(W.sum(), math.pi ** (d / 2), places=12)
            for a in itertools.product(range(6), repeat=d):
                if sum(a) > 5:
                    continue
                exact = 0.0 if any(v % 2 for v in a) else math.exp(sum(math.lgamma((v + 1) / 2) for v in a))
                self.assertAlmostEqual((W * np.prod(X ** np.array(a), axis=1)).sum(), exact, places=11, msg=(dom, a))

    def test_symmetry_aliases(self):
        for dom, like in (("line_gauss", "interval"), ("space_gauss", "ball"), ("hyperspace_gauss", "hyperball")):
            X, W = hermite_product(DOMAINS[dom], 2)
            rule = {"domain": dom, "nodes": [list(map(float, x)) for x in X], "weights": [float(w) for w in W]}
            self.assertEqual(atlas_symmetry.rule_symmetry_key(rule), "full", dom)
            self.assertEqual(atlas_symmetry.LIKE[dom], like)

    def test_interval_proof_of_product_rules(self):
        for dom, d in DOMAINS.items():
            m = 2 if d == 4 else 3
            X, W = hermite_product(d, m)
            stored, exist = gauss_weight_proof.check(dom, len(W), X, W)
            self.assertTrue(exist, (dom, stored, exist))

    def test_group_closure_and_exact_equation_invariance(self):
        for d in (2, 3, 4):
            full = gauss_weight_proof.signed_perms(d)
            identity = (tuple(range(d)), (1,) * d)
            central = [identity, (tuple(range(d)), (-1,) * d)]
            for group in (full, central, [identity]):
                self.assertTrue(gauss_weight_proof.invariant_group(group, d))
                for eq in gauss_weight_proof.equations(5, d, group):
                    original = {e: c for c, e in eq}
                    for p, s in group:
                        transformed = {}
                        for coeff, exponents in eq:
                            e = [0] * d
                            for a, power in enumerate(exponents):
                                e[p[a]] = power
                                if power % 2:
                                    coeff *= s[a]
                            transformed[tuple(e)] = coeff
                        self.assertEqual(original, transformed)
        # Numerical orbit matching need not identify a closed group.
        self.assertFalse(gauss_weight_proof.invariant_group(
            [((0, 1), (1, 1)), ((0, 1), (-1, 1)), ((0, 1), (1, -1))], 2))

    def test_representative_proof_matches_explicit_images(self):
        from flint import ctx
        X, W = hermite_product(2, 2)
        identity = ((0, 1), (1, 1))
        groups = [gauss_weight_proof.signed_perms(2),
                  [identity, ((0, 1), (-1, -1))],
                  [identity]]
        for group in groups:
            ctx.prec = 200
            explicit, why1 = gauss_weight_proof.prove_group(
                3, 2, X, W, group, representative=False)
            ctx.prec = 200
            collapsed, why2 = gauss_weight_proof.prove_group(3, 2, X, W, group)
            self.assertEqual(why1, why2)
            self.assertIsNotNone(collapsed)
            for key in ("equations", "unknowns", "group", "quality_proved"):
                self.assertEqual(explicit[key], collapsed[key])
            self.assertLess(collapsed["dist"], 1e-10)

    def test_non_group_falls_back_to_explicit_images(self):
        from flint import ctx
        group = [g for g in gauss_weight_proof.signed_perms(2)
                 if not (g[0] == (1, 0) and g[1][0] != g[1][1])]
        self.assertFalse(gauss_weight_proof.invariant_group(group, 2))
        X, W = np.array([[0.0, 0.0]]), np.array([math.pi])
        ctx.prec = 200
        explicit = gauss_weight_proof.prove_group(
            1, 2, X, W, group, representative=False)
        ctx.prec = 200
        actual = gauss_weight_proof.prove_group(1, 2, X, W, group)
        self.assertIsNotNone(actual[0])
        self.assertEqual(explicit, actual)

    def test_indexed_group_matches_exact_scan(self):
        def scan(X, W, d):
            scale = max(1.0, float(np.abs(X).max()))
            out = []
            for g in gauss_weight_proof.signed_perms(d):
                y = X @ gauss_weight_proof.matrix(g, d).T
                for i in range(len(X)):
                    dist = np.abs(X - y[i]).max(axis=1)
                    j = int(np.argmin(dist))
                    if (dist[j] > gauss_weight_proof.TOL * scale or
                            abs(W[j] - W[i]) > gauss_weight_proof.TOL * max(1.0, abs(W[i]))):
                        break
                else:
                    out.append(g)
            return out

        for d in (2, 3, 4):
            X, W = hermite_product(d, 2)
            self.assertEqual(scan(X, W, d), gauss_weight_proof._rule_group_indexed(X, W, d))
            X[0, 0] += 1e-9
            self.assertEqual(scan(X, W, d), gauss_weight_proof._rule_group_indexed(X, W, d))

        # Equidistant or duplicate candidates must select the first node, not
        # the nearest candidate with a matching weight.
        for eps in (0.0, 0.9e-9, 1.0e-9, 1.1e-9):
            X = np.array([[-1., 0.], [1., eps], [1., -eps], [0., 0.]])
            W = np.array([1., 1., 2., 3.])
            for order in ([0, 1, 2, 3], [0, 2, 1, 3]):
                x, w = X[order], W[order]
                self.assertEqual(scan(x, w, 2), gauss_weight_proof._rule_group_indexed(x, w, 2))

    def test_unbounded_domain_has_no_margin(self):
        self.assertEqual(build_atlas.margin("plane_gauss", np.array([[5.0, -7.0]])), 1.0)


if __name__ == "__main__":
    unittest.main()
