"""Regression tests for the six-family planning table."""
from collections import defaultdict
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import search_plan as planner


def record(family, domain, degree, count):
    return planner.Record(family, domain, degree, count, ROOT / "dummy.json", False)


class SearchPlanTests(unittest.TestCase):
    def test_gaussian_equal_weight_tail_bound(self):
        for dom, bound in (("plane_gauss", 4472), ("space_gauss", 9337),
                           ("hyperspace_gauss", 17538)):
            estimate, label = planner.forecast("equal_weights", dom, 13, [])
            self.assertGreaterEqual(estimate, bound)
            self.assertIn("certified Gaussian minimum", label)

    def test_triangle_moeller_floor(self):
        for family in ("symmetric", "equal_weights", "theoretical_weights", "embedded"):
            for degree, bound in ((9, 17), (11, 24), (13, 31), (19, 60)):
                self.assertEqual(planner.lower_bound(family, "triangle", degree), bound)

    def test_spherical_positive_floor(self):
        for family in ("symmetric", "equal_weights", "symmetric_equal_weights",
                       "theoretical_weights", "embedded"):
            self.assertGreaterEqual(planner.lower_bound(family, "sphere", 8), 26)
            for degree,bound in ((4,15),(5,21),(6,32),(7,41),(8,59),
                                 (9,73),(10,97),(12,149),(13,178)):
                self.assertGreaterEqual(planner.lower_bound(family,"sphere3",degree),bound)
            self.assertEqual(planner.lower_bound(family, "sphere3", 11), 120)
            self.assertGreaterEqual(planner.lower_bound(family, "sphere", 19), 115)
            self.assertGreaterEqual(planner.lower_bound(family, "sphere3", 19), 485)
            self.assertGreaterEqual(planner.forecast(family, "sphere3", 19, [])[0], 485)

    def test_circular_proven_floor(self):
        for family in ("symmetric", "equal_weights", "symmetric_equal_weights"):
            for domain in ("disk", "plane_gauss"):
                self.assertEqual(planner.lower_bound(family, domain, 9), 18)
                self.assertEqual(planner.lower_bound(family, domain, 13), 32)
                self.assertGreaterEqual(planner.forecast(family, domain, 9, [])[0], 18)

    def test_exact_interpolatory_dimensions(self):
        for dom, q, count in (("triangle", 4, 15), ("tetra", 3, 20),
                              ("sphere", 5, 36), ("sphere3", 3, 30),
                              ("torus", 4, 34), ("hyperball", 3, 35)):
            self.assertEqual(planner.forecast("interpolation", dom, q, [])[0], count)

    def test_parity_and_inapplicable_domains(self):
        for dom in ("square", "disk", "sphere", "torus", "ball", "shell", "hypersphere"):
            if dom == "hypersphere":
                dom = "sphere3"
            self.assertFalse(planner.meaningful("symmetric", dom, 2))
            self.assertTrue(planner.meaningful("equal_weights", dom, 2))
            self.assertTrue(planner.meaningful("interpolation", dom, 2))
        for dom in ("triangle", "tetra", "pyramid", "prism", "cone", "pentatope"):
            self.assertTrue(planner.meaningful("symmetric", dom, 2))
        for dom in ("sphere", "sphere3", "torus", "interval"):
            self.assertFalse(planner.meaningful("boundary-collocated", dom, 3))
        self.assertTrue(planner.meaningful("boundary-collocated", "ball", 3))

    def test_surface_symmetric_embedding_requires_exact_lower_degree(self):
        for dom in ("sphere", "sphere3"):
            self.assertFalse(planner.meaningful("symmetric_embedded", dom, 3))
            self.assertTrue(planner.meaningful("embedded", dom, 3))
            self.assertTrue(planner.meaningful("symmetric_embedded", dom, 5))
        self.assertTrue(planner.meaningful("symmetric_embedded", "ball", 3))

    def test_calibration_and_structural_minimum(self):
        self.assertGreaterEqual(planner.forecast("symmetric", "shell", 1, [])[0], 6)
        self.assertGreaterEqual(planner.forecast("symmetric", "sphere3", 1, [])[0], 8)
        self.assertGreater(planner.fixed_base("cone", 19, True),
                           planner.fixed_base("cone", 19, False))
        observations = [record("equal_weights", "torus", q, n)
                        for q, n in ((11,112), (13,160), (15,212), (17,274))]
        n, method = planner.forecast("equal_weights", "torus", 19, observations)
        self.assertIn("grades", method)
        self.assertGreater(n, 274)
        self.assertLess(n, 500)

    def test_filter_coverage_versus_exact_family(self):
        cat = defaultdict(list, {
            ("boundary_collocated", "triangle"): [record("boundary_collocated", "triangle", 7, 22)],
            ("equal_weights", "torus"): [record("equal_weights", "torus", 3, 8)],
        })
        meta = {"boundary_collocated": {"filter": {"geometry": 5}}}
        cover = planner.category_coverage(cat, meta, 20)
        self.assertEqual(cover["symmetric", "triangle"][7], 22)
        self.assertEqual(cover["interpolation", "triangle"][7], 22)
        self.assertEqual(cover["theoretical_weights", "torus"][3], 8)
        self.assertNotIn(3, cover["symmetric", "torus"])
        with patch.object(planner, "inventory", return_value=(cat, meta)):
            jobs = planner.plan(maximum=7, families=("interpolation",),
                                domains=("triangle",), coverage_only=True, copies=False)
            self.assertEqual(jobs, [])
            exact = planner.plan(maximum=7, families=("interpolation",),
                                 domains=("triangle",), exact_family=True, copies=False)
            self.assertTrue(any(j.degree == 1 and j.cover == 22 for j in exact))

    def test_embedded_is_exact_degree_and_independent_geometry(self):
        cat = defaultdict(list, {
            ("embedded", "triangle"): [record("embedded", "triangle", 7, 18)],
            ("interpolation", "triangle"): [record("interpolation", "triangle", 5, 21)],
        })
        meta = {"embedded": {"filter": {"geometry": 1, "embedded": True}},
                "interpolation": {"filter": {"geometry": 4}}}
        cover = planner.category_coverage(cat, meta, 9)
        self.assertEqual(cover["embedded", "triangle"][7], 18)
        self.assertNotIn(5, cover["embedded", "triangle"])
        self.assertNotIn(7, cover["symmetric", "triangle"])
        with patch.object(planner,"inventory",return_value=(cat,meta)):
            jobs = planner.plan(maximum=7,families=("embedded",),
                                domains=("triangle",),coverage_only=True,copies=False)
        self.assertEqual({j.degree for j in jobs},{3,4,5,6})

    def test_partial_pair_total_cost(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"pair.json"
            path.write_text(json.dumps({"points":12,"embedding":{"extra_nodes":[[0,0,1],[1,1,1]]}}))
            row = planner.Record("embedded","triangle",7,12,path,False)
            self.assertEqual(planner.best_by_degree([row]),{7:14})
            cat = defaultdict(list,{
                ("embedded","triangle"): [row],
                ("PI","triangle"): [record("PI","triangle",7,13)],
            })
            with patch.object(planner,"embedded_record",return_value=13):
                self.assertEqual(planner.category_coverage(cat,{},10)["embedded","triangle"][7],13)

    def test_hyperball_boundary_solver_capability(self):
        with patch.object(planner, "inventory", return_value=(defaultdict(list), {})), \
                patch.object(planner.search, "COLLOCATED_HYPERBALL_MAX_DEGREE", 5, create=True), \
                patch.dict(planner.search.DOMAINS, {"boundary_collocated": ("hyperball",)}):
            jobs = planner.plan(maximum=9, families=("boundary-collocated",),
                                domains=("hyperball",), copies=False)
        self.assertEqual({j.degree:j.action for j in jobs},
                         {1:"search", 3:"search", 5:"search", 7:"needs solver", 9:"needs solver"})

    def test_scheduler_uses_plan_estimates_even_degrees_and_solver_status(self):
        from itertools import islice
        tw = ROOT / "rules/atlas/asym/theoretical_weights"
        eq = ROOT / "rules/atlas/asym/equal_weights"
        bc = ROOT / "rules/atlas/sym/boundary_collocated"
        series = [("ball", tw), ("tesseract", eq), ("hyperball", bc)]
        jobs = [
            planner.Job(1, "boundary-collocated", "hyperball", 9, 163, None, None, None, "needs solver", ""),
            planner.Job(1, "theoretical_weights", "ball", 14, 230, None, None, None, "search", ""),
            planner.Job(1, "equal_weights", "tesseract", 10, 331, None, None, None, "search", ""),
            planner.Job(2, "theoretical_weights", "ball", 21, 440, None, None, None, "search", ""),
        ]
        with patch.object(planner, "plan", return_value=jobs), \
                patch.object(planner.search, "degree_present", return_value=False):
            actual = list(islice(planner.scheduled_jobs(series, continuous=True), 4))
        self.assertEqual(actual, [(14, "ball", tw, 230), (10, "tesseract", eq, 331),
                                  (21, "ball", tw, 440), (14, "ball", tw, 230)])
        self.assertTrue(planner.solver_available("equal_weights", "tesseract", 10))
        self.assertTrue(planner.solver_available("theoretical_weights", "pentatope", 12))

    def test_order_and_solver_status(self):
        with patch.object(planner, "inventory", return_value=(defaultdict(list), {})):
            jobs = planner.plan(maximum=8, priority=4,
                                families=("equal_weights","interpolation","boundary-collocated"),
                                domains=("torus","cylinder","triangle"), copies=False)
        self.assertTrue(jobs)
        self.assertEqual([j.phase for j in jobs], sorted(j.phase for j in jobs))
        for phase in (1, 2):
            costs = [j.estimate for j in jobs if j.phase == phase]
            self.assertEqual(costs, sorted(costs))
        self.assertTrue(any(j.family=="boundary-collocated" and j.domain=="cylinder"
                            and j.action=="needs solver" for j in jobs))
        self.assertFalse(any(j.family=="boundary-collocated" and j.domain=="torus" for j in jobs))


if __name__ == "__main__":
    unittest.main()
