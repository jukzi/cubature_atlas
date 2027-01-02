"""Joint shared-node fitting and planner/dispatcher checks."""
import argparse
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
sys.path.insert(0,str(ROOT/"code"))
import embedded_search as emb
import build_atlas as atlas
import family_search
import search_plan


class EmbeddedSearchTests(unittest.TestCase):
    def test_domain_charts(self):
        rng = np.random.default_rng(42)
        for domain in emb.DOMAINS:
            with self.subTest(domain=domain):
                p = rng.uniform(.05,.95,(6,emb.intrinsic_dimension(domain)))
                x = emb.map_nodes(domain,p)
                self.assertGreaterEqual(atlas.margin(domain,x),-atlas.INSIDE_TOL)
                np.testing.assert_allclose(emb.map_nodes(domain,emb.chart(domain,x)),x,atol=2e-15,rtol=0)

    def test_joint_jacobian(self):
        rng = np.random.default_rng(5)
        for domain in ("triangle","square","torus","sphere3","cone"):
            with self.subTest(domain=domain):
                system = emb.PairSystem(domain,3,5,3)
                p = rng.uniform(.1,.9,(5,system.d))
                z = system.pack(p,np.full(5,.2),np.full(3,1/3))
                direction = rng.normal(size=len(z))
                h = 1e-6
                expected = (system.evaluate(z+h*direction)-system.evaluate(z-h*direction))/(2*h)
                np.testing.assert_allclose(system.evaluate(z,True)@direction,expected,rtol=2e-7,atol=2e-7)

    def test_gaussian_analytic_jacobian_and_unbounded_chart(self):
        rng = np.random.default_rng(42)
        self.assertNotIn("line_gauss",emb.DOMAINS)
        for domain in sorted(emb.GAUSSIAN):
            for extra in (0,1):
                with self.subTest(domain=domain,extra=extra):
                    system = emb.PairSystem(domain,4,8,4,extra=extra)
                    x = rng.normal(0,1.3,(system.total,system.d))
                    np.testing.assert_array_equal(emb.chart(domain,x),x)
                    np.testing.assert_array_equal(emb.map_nodes(domain,x),x)
                    lb,ub = system.constraints()
                    self.assertTrue(np.all(np.isneginf(lb[:system.offset])))
                    self.assertTrue(np.all(np.isposinf(ub[:system.offset])))
                    self.assertTrue(np.all(lb[system.offset:]==0))
                    z = system.pack(x,np.full(8,1/8),np.full(4,1/4))
                    direction = rng.normal(size=len(z))
                    eps = 1e-6
                    expected = (system.evaluate(z+eps*direction)-system.evaluate(z-eps*direction))/(2*eps)
                    np.testing.assert_allclose(system.evaluate(z,True)@direction,expected,rtol=2e-7,atol=2e-7)
                    p,w = emb.resize(np.array([[-2.0]*system.d]),np.ones(1),2,rng,domain)
                    self.assertTrue(np.all(p<-1))
                    np.testing.assert_allclose(w.sum(),1)

    def test_gaussian_axial_pairs(self):
        # The 2d axial rule in R^d fits degree 3; opposite nodes with
        # independent weights integrate degree 1. Warm perturb only.
        from embedding import validate
        rng = np.random.default_rng(7)
        for domain in sorted(emb.GAUSSIAN):
            with self.subTest(domain=domain):
                d = emb.intrinsic_dimension(domain)
                self.assertEqual(emb.expected_counts(domain,3),(2*d,2))
                x = np.stack((np.eye(d),-np.eye(d)),axis=1).reshape(2*d,d)*np.sqrt(d/2)
                system = emb.PairSystem(domain,3,2*d,2)
                result = system.solve(x+rng.normal(0,.001,x.shape),
                                      np.full(2*d,1/(2*d)),np.full(2,.5))
                self.assertIsNotNone(result)
                self.assertTrue(emb.valid_pair(domain,3,*result))
                rule = emb.candidate_record(domain,3,result,None,"python test",7)
                self.assertEqual(validate(rule),[])

    def test_joint_square_pair(self):
        # Four Gauss product nodes integrate the square through degree 3; an
        # opposite pair of them integrates degree 1 with its own weights.
        a = 1/np.sqrt(3)
        x = np.array([[-a,-a],[a,a],[a,-a],[-a,a]])
        system = emb.PairSystem("square",3,4,2)
        p = emb.chart("square",x)+np.random.default_rng(4).normal(0,.01,x.shape)
        result = system.solve(p,np.full(4,.25),np.full(2,.5))
        self.assertIsNotNone(result)
        self.assertTrue(emb.valid_pair("square",3,*result))
        r = emb.candidate_record("square",3,result,None,"python test",4)
        self.assertEqual(r["embedding"]["degree"],1)
        self.assertEqual(r["embedding"]["points"],2)
        self.assertEqual([i for i,w in r["embedding"]["weights"]],[0,1])

    def test_partial_pair_and_jacobian(self):
        a = 1/np.sqrt(3)
        b = .8
        # First high node is also a lower node; the lower-only mirror is
        # intentionally not a high node, and receives its own nonzero weight.
        x = np.array([[a,a],[-a,-a],[a,-a],[-a,a],[-b,-b]])
        system = emb.PairSystem("square",3,4,2,extra=1)
        wl = np.array([b/(a+b),a/(a+b)])
        p = emb.chart("square",x)
        z = system.pack(p,np.full(4,.25),wl)
        direction = np.random.default_rng(42).normal(size=len(z))
        h = 1e-6
        fd = (system.evaluate(z+h*direction)-system.evaluate(z-h*direction))/(2*h)
        np.testing.assert_allclose(system.evaluate(z,True)@direction,fd,rtol=2e-7,atol=2e-7)
        result = system.solve(p+np.random.default_rng(4).normal(0,.01,p.shape),np.full(4,.25),wl)
        self.assertIsNotNone(result)
        self.assertTrue(emb.valid_pair("square",3,*result))
        self.assertEqual(emb.pair_cost(result),(5,2))
        rule = emb.candidate_record("square",3,result,None,"python test",4)
        self.assertEqual(rule["points"],4)
        self.assertEqual(len(rule["nodes"]),4)
        self.assertEqual(rule["embedding"]["points"],2)
        self.assertEqual(len(rule["embedding"]["weights"]),1)
        self.assertEqual(len(rule["embedding"]["extra_nodes"]),1)
        from embedding import validate
        self.assertEqual(validate(rule),[])
        costs = [emb.pair_cost(p) for p in emb.elimination_starts(result)]
        self.assertTrue(all(c<(5,2) for c in costs))
        self.assertIn((4,2),costs)
        with self.assertRaises(ValueError):
            emb.PairSystem("square",3,4,4,extra=1)

    def test_joint_triangle_known_pair(self):
        # Degree-3 symmetric TRI rule with six nodes; the lower rule on
        # three rotationally related nodes is a true positive degree-1 rule.
        # Use a simple stable joint layout, not the incidental ordering of
        # the stored high nodes, and check a perturbed start in the solver.
        a = .1
        b = .2
        p1 = np.array([[a,b],[b,1-a-b],[1-a-b,a]])
        p2 = np.array([[b,a],[a,1-a-b],[1-a-b,b]])
        x = np.vstack([p1,p2])
        sy = emb.PairSystem("triangle",3,6,3)
        result = sy.solve(emb.chart("triangle",x),np.full(6,1/6),np.full(3,1/3))
        self.assertIsNotNone(result)
        self.assertTrue(emb.valid_pair("triangle",3,*result))

    def test_high_degree_triangle_defect_in_orthonormal_basis(self):
        # Left Radau products on the Duffy chart: positive exact degree 18
        # and 20, with a shared origin. The next raw monomial moment is too
        # small for the absolute tolerance, although the Jacobi defect is clear.
        from scipy.special import roots_jacobi, eval_jacobi
        from embedding import validate

        def radau(n, alpha):
            x = np.r_[0., (roots_jacobi(n-1, alpha, 1)[0]+1)/2]
            basis = np.array([eval_jacobi(j, alpha, 0, 2*x-1) for j in range(n)])
            w = np.linalg.solve(basis, np.r_[1/(alpha+1), np.zeros(n-1)])
            return x, w

        def triangle(n):
            x, w = radau(n, 1)
            y, v = radau(n, 0)
            X, Y = np.meshgrid(x, y, indexing="ij")
            return np.column_stack((X.ravel(), ((1-X)*Y).ravel())), np.outer(w,v).ravel()

        high, wh = triangle(11)
        low, wl = triangle(10)
        x = np.vstack((high, low[1:]))
        self.assertLess(atlas.moment_residual("triangle", 19, low, wl), atlas.RES_TOL)
        self.assertTrue(emb.valid_pair("triangle", 20, x, wh, wl, 1))
        rule = emb.candidate_record("triangle", 20, emb.pair_result(x, wh, wl, 1), None, "test", 0)
        self.assertEqual(validate(rule), [])
        self.assertFalse(emb.distinct_lower_degree("triangle", 19, high, wh))

    def test_dispatch_plan(self):
        self.assertNotIn("interval",family_search.DOMAINS["embedded"])
        self.assertTrue(search_plan.meaningful("embedded","triangle",4))
        self.assertFalse(search_plan.meaningful("embedded","triangle",1))
        folder = ROOT/"rules/atlas/asym/embedded"
        args = argparse.Namespace(seed=4,tries=3,timeout=60,planned_estimate=5,
                                  max_dense_elements=None,author="test",solver="auto",starter="auto")
        with tempfile.TemporaryDirectory() as tmp:
            job = family_search.Search(folder,"triangle",3,args,Path(tmp))
            with patch.object(job,"run") as run:
                job.solve()
            self.assertEqual(run.call_args.args[0],"embedded_search.py")
            self.assertIn("--estimate",run.call_args.args)


if __name__=="__main__":
    unittest.main()
