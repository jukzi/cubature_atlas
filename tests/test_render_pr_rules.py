"""Unit tests for tools/render_pr_rules.py."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import render_pr_rules as rpr


class RenderPrRulesTests(unittest.TestCase):
    def test_angle_and_regular_coordinates(self):
        self.assertAlmostEqual(rpr.asin1(0.0), 0.0)
        self.assertAlmostEqual(rpr.asin1(1.0), 1.0)
        self.assertAlmostEqual(rpr.asin1(-1.0), -1.0)
        self.assertGreater(rpr.asin1(1.2), 1.0)
        self.assertLess(rpr.asin1(-1.2), -1.0)

        # Triangle centroid stays at (1/3, 1/3) in angle coordinates and maps to equilateral centroid.
        u = rpr.angle_point("triangle", [1.0 / 3.0, 1.0 / 3.0])
        self.assertAlmostEqual(u[0], 1.0 / 3.0)
        self.assertAlmostEqual(u[1], 1.0 / 3.0)
        reg = rpr.regular_point("triangle", u)
        self.assertAlmostEqual(reg[0], 0.5)
        self.assertAlmostEqual(reg[1], math.sqrt(3.0) / 6.0)

        # Tetrahedron vertices map to unit-edge regular tetrahedron.
        v3 = rpr.regular_point("tetra", [0.0, 0.0, 1.0])
        self.assertAlmostEqual(math.dist([0.0, 0.0, 0.0], v3), 1.0)
        self.assertAlmostEqual(math.dist([1.0, 0.0, 0.0], v3), 1.0)
        self.assertAlmostEqual(math.dist([0.5, math.sqrt(3.0) / 2.0, 0.0], v3), 1.0)

    def test_in_domain(self):
        self.assertTrue(rpr.in_domain("interval", [1.0]))
        self.assertFalse(rpr.in_domain("interval", [1.01]))
        self.assertTrue(rpr.in_domain("triangle", [0.2, 0.3]))
        self.assertFalse(rpr.in_domain("triangle", [0.6, 0.6]))
        self.assertTrue(rpr.in_domain("square", [-1.0, 1.0]))
        self.assertFalse(rpr.in_domain("square", [1.05, 0.0]))
        self.assertTrue(rpr.in_domain("tetra", [0.25, 0.25, 0.25]))
        self.assertFalse(rpr.in_domain("tetra", [-0.01, 0.25, 0.25]))
        self.assertTrue(rpr.in_domain("cube", [0.0, -1.0, 1.0]))
        self.assertFalse(rpr.in_domain("cube", [0.0, 0.0, -1.02]))

    def test_is_rule_path(self):
        self.assertTrue(rpr.is_rule_path("rules/atlas/asym/PI/triangle/CA-T2-03-4-PI-MPC.json"))
        self.assertFalse(rpr.is_rule_path("rules/atlas/asym/PI/family.json"))
        self.assertFalse(rpr.is_rule_path("rules/atlas/asym/PI/triangle/CA-T2-03-4-PI-MPC.proof"))
        self.assertFalse(rpr.is_rule_path("rules/atlas/asym/PI/unknown/CA-X-01-1-PI-MPC.json"))
        self.assertFalse(rpr.is_rule_path("tools/render_pr_rules.py"))

    def test_render_rules_and_manifest(self):
        sample_paths = [
            ROOT / "rules/literature/1d/interval/sym/equal_weights_1874/CA-C1-03-2-PI-EQW.json",
            ROOT / "rules/atlas/asym/PI/triangle/CA-T2-03-4-PI-MPC.json",
            ROOT / "rules/atlas/asym/PO/square/CA-C2-08-15-PO-MPC.json",
            ROOT / "rules/atlas/asym/PI/tetra/CA-T3-03-6-PI-MPC.json",
            ROOT / "rules/atlas/asym/PI/cube/CA-C3-03-6-PI-MPC.json",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rule-images"
            manifest = rpr.render_rules(sample_paths, out, max_rules=4, repo_root=ROOT)
            self.assertEqual(manifest["total"], 5)
            self.assertEqual(manifest["omitted"], 1)
            self.assertEqual(len(manifest["rules"]), 4)
            saved = json.loads((out / "manifest.json").read_text(encoding="utf8"))
            self.assertEqual(saved["total"], 5)
            for item in saved["rules"]:
                expected_prefix = Path(item["path"]).name
                self.assertEqual(item["light"], expected_prefix + "_light.png")
                self.assertEqual(item["dark"], expected_prefix + "_dark.png")
                self.assertTrue((out / item["light"]).is_file())
                self.assertTrue((out / item["dark"]).is_file())
                self.assertGreater((out / item["light"]).stat().st_size, 1000)

            # Empty list removes stale manifest.
            empty = rpr.render_rules([], out, repo_root=ROOT)
            self.assertEqual(empty["total"], 0)
            self.assertFalse((out / "manifest.json").exists())

    def test_gaussian_preview_all_dimensions(self):
        import numpy as np
        for dim, dom in enumerate(("line_gauss", "plane_gauss", "space_gauss", "hyperspace_gauss"), 1):
            nodes = np.array([[-2.0] * dim, [0.0] * dim, [2.0] * dim])
            weights = np.array([0.05, 1.0, -0.05])
            a = rpr.gaussian_angles(nodes)
            self.assertTrue(np.allclose(a[0], -a[2]))
            self.assertTrue(np.all(np.abs(a) < 1))
            self.assertTrue(np.all(np.isfinite(rpr.marker_sizes(dom, nodes, weights))))
            rule = {"id": "test-" + dom, "domain": dom, "degree": 3,
                    "points": 3, "quality": "NI", "nodes": nodes, "weights": weights}
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                entry = rpr.render_rule(rule, out)
                self.assertGreater((out / entry["light"]).stat().st_size, 1000)
                self.assertGreater((out / entry["dark"]).stat().st_size, 1000)

    def test_minimum_marker_size_at_least_one_pixel(self):
        one_px_pt2 = (72.0 / rpr.DPI) ** 2
        nodes = [[0.0, 0.0], [0.5, 0.5], [-0.999999, 0.999999]]
        weights = [3.999999, 1e-18, 0.0]
        sizes = rpr.marker_sizes("square", nodes, weights)
        self.assertTrue(all(float(s) >= one_px_pt2 for s in sizes))

        many_nodes = [[0.0, 0.0, 0.0]] * 5000
        many_weights = [1.0] + [1e-15] * 4999
        many_sizes = rpr.marker_sizes("cube", many_nodes, many_weights)
        self.assertTrue(all(float(s) >= one_px_pt2 for s in many_sizes))


if __name__ == "__main__":
    unittest.main()
