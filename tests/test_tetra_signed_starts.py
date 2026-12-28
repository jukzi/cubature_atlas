"""Exact rank-aware sign starts and tetrahedral cyclic subgroup tests."""
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
import neg_weight_search as nws

class TetraSignedStartsTests(unittest.TestCase):
    def test_c3_group_is_not_a4_and_has_correct_invariants(self):
        G,B=nws.build_basis_and_group('tetra',7,'c3')
        self.assertEqual(len(G),3)
        self.assertEqual(B.num_basis,42)
        catalog=nws.orbit_catalog('tetra','c3',G)
        self.assertEqual([(r[0],r[3]) for r in catalog],[(1,1),(3,3)])
        x=np.array([[.12,.25,.18], [.18,.28,.22]])
        values=B.evaluate_values(x).copy()
        for g in G:
            y=x@g.linear.T+g.translation
            np.testing.assert_allclose(B.evaluate_values(y).copy(),values,rtol=2e-13,atol=2e-13)
        # q7 N29 can exchange a general triple for two axial nodes,
        # giving 8 triples +5 axis nodes and 42 invariant parameters.
        structures=nws.enumerate_orbit_structures(catalog,29,42,max_structures=0)
        self.assertIn((5,8),structures)

    def test_new_sign_start_replays_classical_ni_rule(self):
        # starts=2, index=5 lies in the new explicit sign-start range.
        a=nws.search_rules("tetra",3,5,quality="NI",symmetry="full",seed=0,
                           starts=2,start_index=5,verbose=False)
        b=nws.search_rules("tetra",3,5,quality="NI",symmetry="full",seed=0,
                           starts=2,start_index=5,verbose=False)
        self.assertEqual(len(a),1)
        self.assertEqual(len(b),1)
        self.assertEqual(a[0]["quality"],"NI")
        self.assertLess(a[0]["monomial_residual"],nws.MONOMIAL_TOL)
        np.testing.assert_array_equal(a[0]["nodes"],b[0]["nodes"])
        np.testing.assert_array_equal(a[0]["weights"],b[0]["weights"])

    def test_sign_seed_uses_only_rank_eligible_negative_orbit(self):
        G,_=nws.build_basis_and_group('tetra',7,'full')
        catalog=nws.orbit_catalog('tetra','full',G)
        # 3*4+6+12 = 30; the positive moment rank is 20, so a
        # 12-point negative orbit cannot appear in a valid rule at this count.
        cap=30-nws.signed_point_lower_bound('tetra',7)+1
        self.assertEqual(cap,10)
        for seed in range(12):
            rng=np.random.default_rng(seed)
            orbits=nws.build_initial_orbits('tetra',catalog,(0,3,1,1,0),rng)
            p=nws.mixed_negative_start(orbits,rng,cap)
            self.assertIsNotNone(p)
            reps,w,s=nws.decode_unconstrained(orbits,p)
            self.assertLess(w.min(),0)
            self.assertLessEqual(s[w<0].sum(),cap)
            self.assertAlmostEqual(s@w,1)
            # NO has an independent exterior orbit; it need not be the
            # negative one or satisfy the negative-orbit size cap.
            q=nws.mixed_exterior_start('tetra',orbits,rng,.8,cap)
            self.assertIsNotNone(q)
            reps,w,s=nws.decode_unconstrained(orbits,q)
            self.assertLess(min(nws.point_margin('tetra',r) for r in reps),-.001)
            self.assertLessEqual(s[w<0].sum(),cap)
        rng=np.random.default_rng(42)
        orbits=nws.build_initial_orbits('tetra',catalog,(0,0,1,2,0),rng)
        self.assertIsNone(nws.mixed_negative_start(orbits,rng,1))
        self.assertIsNone(nws.mixed_exterior_start('tetra',orbits,rng,.8,1))
