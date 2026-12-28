"""Bounded extension of parameter-count heuristics to realistic signed layouts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
import neg_weight_search as nws

class SignedNearDeficitTests(unittest.TestCase):
    def test_cube47_central_layout_is_actually_tried(self):
        group,basis=nws.build_basis_and_group('cube',9,'central')
        cat=nws.orbit_catalog('cube','central',group)
        self.assertEqual(basis.num_basis,95)
        self.assertFalse(nws.enumerate_orbit_structures(cat,47,basis.num_basis))
        rows=nws.candidate_orbit_structures(cat,47,basis.num_basis,9)
        self.assertTrue(rows)
        self.assertEqual(max(sum(c*(o[3]+1) for c,o in zip(row,cat)) for row in rows),93)
        with patch.object(nws,'solve_varpro_stage',return_value=(np.zeros(1),np.ones(1))) as vp, patch.object(nws,'solve_joint_lm',return_value=(np.zeros(1),1.0)):
            self.assertEqual(nws.search_rules('cube',9,47,quality='NI',symmetry='central',starts=1,verbose=False),[])
            vp.assert_called_once()

    def test_far_deficit_is_not_an_unbounded_search(self):
        group,basis=nws.build_basis_and_group('cube',9,'none')
        cat=nws.orbit_catalog('cube','none',group)
        self.assertEqual(basis.num_basis,220)
        self.assertFalse(nws.candidate_orbit_structures(cat,47,basis.num_basis,9))

    def test_tetra54_retains_nearly_square_unrestricted_and_central_layouts(self):
        for sym,eq,expected in (("central",110,108),("none",220,216)):
            group,basis=nws.build_basis_and_group("tetra",9,sym)
            cat=nws.orbit_catalog("tetra",sym,group)
            self.assertEqual(basis.num_basis,eq)
            self.assertFalse(nws.enumerate_orbit_structures(cat,54,eq))
            rows=nws.candidate_orbit_structures(cat,54,eq,9)
            self.assertTrue(rows)
            self.assertEqual(max(sum(c*(o[3]+1) for c,o in zip(row,cat)) for row in rows),expected)

    def test_normal_layout_indices_preserved(self):
        group,basis=nws.build_basis_and_group('cube',9,'full')
        cat=nws.orbit_catalog('cube','full',group)
        regular=nws.enumerate_orbit_structures(cat,51,basis.num_basis,max_structures=16)
        rows=nws.candidate_orbit_structures(cat,51,basis.num_basis,9,16)
        self.assertEqual(rows[:len(regular)],regular)
        self.assertLessEqual(len(rows),len(regular)+8)
        self.assertEqual(len(set(rows)),len(rows))

if __name__=='__main__':unittest.main()
