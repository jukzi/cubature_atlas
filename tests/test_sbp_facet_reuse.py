"""Reuse sufficiently exact tetrahedron facets and bound all volume retries."""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]

import family_search
import sbp_collocated as sbp


class FacetReuseTests(unittest.TestCase):
    def test_degree_51_tetra_uses_proven_sufficient_triangle_face(self):
        for recursive in (False, True):
            with self.subTest(recursive=recursive):
                xy, source = sbp._repo_facet_rule("triangle", 52, recursive, require_corners=True)
                self.assertGreaterEqual(int(Path(source).stem.split("-")[2]), 52)
                bary = np.column_stack([1 - xy.sum(axis=1), xy])
                fixed = sbp.build_tetra_boundary_orbits_from_face(bary)
                all_bary = np.vstack([sbp._expand_simplex_orbit(rep) for rep, _ in fixed])
                face = all_bary[abs(all_bary[:, 0]) < 1e-14, 1:3]
                self.assertEqual(len(face), len(xy))
                self.assertTrue(sbp.boundary_check.has_positive_rule(face, "simplex", 2, 52))
                self.assertTrue(sbp.boundary_check.has_corners("triangle", face))

    def test_tetra_lattice_boundary_clearance(self):
        fixed = np.sqrt(np.array([[0, .5, .5, 0], [.5, 0, 0, .5]], dtype=float))
        step = .35
        reps = sbp._tetra_lattice_reps(step, fixed)
        self.assertTrue(reps)
        for rep in reps:
            orbit = np.sqrt(np.clip(sbp._expand_simplex_orbit(rep), 0, None))
            self.assertGreater(float(np.min(np.linalg.norm(orbit[:, None] - fixed[None], axis=2))),
                               .4 * step * np.sqrt(3) / 2)

    def test_missing_face_stops_repeated_volume_ratios(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = family_search.Search.__new__(family_search.Search)
            job.tmp = Path(tmp)
            job.calls = 0
            job.family = "boundary_collocated_recursive"
            job.dom, job.n = "tetra", 51
            job.args = SimpleNamespace(tries=4, seed=42, timeout=20)
            job.skip_reason = job.dominance_source = job.count = job.best = None
            job.start, job.lower = 6000, 100
            output = "RuntimeError: failed to construct degree-52 triangle face rule\n"
            with patch.object(job, "recursive_boundary_cap", return_value=None), \
                 patch.object(family_search.subprocess, "run", return_value=subprocess.CompletedProcess(
                     [], 1, "", output)) as process:
                self.assertIsNone(job.solve())
                process.assert_called_once()
                self.assertTrue(job.facet_unavailable)
                self.assertIn("--tetra-lattice", process.call_args.args[0])

    def test_only_remaining_boundary_timeout_is_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = family_search.Search.__new__(family_search.Search)
            job.tmp = Path(tmp)
            job.calls = 0
            job.family = "boundary_collocated"
            job.dom, job.n = "tetra", 51
            job.args = SimpleNamespace(timeout=20)
            job.boundary_deadline = time.monotonic() + 2
            with patch.object(family_search.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 1, "", "RuntimeError: no tetra rule found for degree 51")) as process:
                job.run("sbp_collocated.py", "tetra", "--degree", 51)
                self.assertGreater(process.call_args.kwargs["timeout"], 0)
                self.assertLessEqual(process.call_args.kwargs["timeout"], 2)
                job.boundary_deadline = time.monotonic() - 1
                job.run("sbp_collocated.py", "tetra", "--degree", 51)
                process.assert_called_once()
                self.assertTrue(job.timed_out)
