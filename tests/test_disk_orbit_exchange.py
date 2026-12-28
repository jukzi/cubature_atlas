"""Regression tests for the mass-preserving D2 orbit exchanges."""
from pathlib import Path
import copy
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"tools")]
import disk_orbit_exchange as exchange
import disk_lambert_search as disk


class DiskOrbitExchangeTests(unittest.TestCase):
    def test_split_and_demote_save_nodes_without_losing_unknowns(self):
        layout={"C":[[0.1]],"A":[],"B":[],"F":[[0.2,0.5,0.1],[0.1,0.8,0.7]]}
        trial=copy.deepcopy(layout)
        old_n=disk.orbit_count(trial)
        old_u=len(disk.pack(1,trial)[1])
        def mass(o):
            return sum(disk.sizes[k]*p[0] for k,v in o.items() for p in v)
        old_mass=mass(trial)
        exchange.demote(trial,1,"B")
        exchange.split(trial,0,1.0,"A")
        self.assertEqual(disk.orbit_count(trial),old_n-2)
        self.assertEqual(len(disk.pack(1,trial)[1]),old_u)
        self.assertAlmostEqual(mass(trial),old_mass)
        self.assertTrue(all(0 < p[1] < 1 and p[0] > 0 for k in ("A","B") for p in trial[k]))
