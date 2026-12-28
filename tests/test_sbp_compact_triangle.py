"""Regression for compact degree-31 recursive triangle and orbit replacement."""
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
sys.path.insert(0,str(ROOT/"code"))
import sbp_collocated as sbp
import family_search as search
from rule_io import content_sha


class CompactTriangleTests(unittest.TestCase):
    def source(self):
        path=sbp.ROOT/"rules/atlas/sym/boundary_collocated/triangle/CA-T2-31-220-PI-SBP.json"
        self.assertTrue(sbp.is_proven_and_ready(path))
        return path,sbp.load_rule(path)

    def test_exact_warm_triangle_layout_not_in_old_count_ladder(self):
        _,source=self.source()
        fixed=sbp.build_triangle_boundary_orbits(31,"sbp-lgl")
        prob,theta=sbp._warm_triangle_problem(31,fixed,source)
        self.assertEqual((prob.total_nodes,prob.n_params,prob.m),(220,96,96))
        x,w=prob.expand_rule(theta)
        dist,idx=cKDTree(source["nodes"]).query(x)
        self.assertLess(dist.max(),1e-14)
        np.testing.assert_allclose(w,np.asarray(source["weights"])[idx],rtol=1e-13,atol=1e-15)
        self.assertLess(np.max(abs(prob.residual_only(theta))),1e-13)
        self.assertTrue(sbp.boundary_check.is_boundary_collocated("triangle",x,w,31,"full"))
        self.assertTrue(sbp.boundary_check.has_corners("triangle",x))
        dummy=sbp.CollocatedProblem("triangle",31,fixed,[])
        rank=int(np.linalg.matrix_rank(dummy.fixed_vals,tol=1e-10))
        structures=sbp._enumerate_interior_structures("triangle",dummy.m,rank,16)
        max_nodes=max(sum(sbp.SIMPLEX_ORBIT_META[2][k][0] for k in ks) for ks in structures)
        self.assertLess(max_nodes,prob.total_nodes-dummy.total_nodes)

    def test_mirror_move_attempt_reduces_one_point_without_losing_params(self):
        _,source=self.source()
        fixed=sbp.build_triangle_boundary_orbits(31,"sbp-lgl")
        prob,theta=sbp._warm_triangle_problem(31,fixed,source)
        calls=[]
        def stop(new,start,**kwargs):
            calls.append(new)
            return start,1.0
        with patch.object(sbp,"_lm_solve",side_effect=stop):
            self.assertIsNone(sbp._triangle_mirror_replacements(prob,theta,time.monotonic()+10))
        self.assertGreater(len(calls),0)
        self.assertTrue(all(new.total_nodes in (217,219) and new.n_params==96 and new.fixed_orbits==fixed for new in calls))
        self.assertEqual({new.total_nodes for new in calls},{217,219})
        self.assertTrue(all("center" not in new.free_kinds for new in calls if new.total_nodes==219))

    def test_recursive_triangle_copies_proved_compatible_incumbent_and_attempts_compact(self):
        source,_=self.source()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"boundary_collocated_recursive"
            folder.mkdir()
            for fn in ("family.json","check.py"):
                shutil.copyfile(search.family_directory(search.RULES,folder.name)/fn,folder/fn)
            opts=SimpleNamespace(tries=2,seed=42,timeout=30)
            with patch.object(search,"estimate",return_value=227):
                job=search.Search(folder,"triangle",31,opts,Path(tmp))
            with patch.object(job,"run") as run:
                candidate=job.solve()
            self.assertEqual(candidate.stem,"CA-T2-31-220-PI-SBR")
            self.assertEqual(content_sha(candidate.read_text()),content_sha(source.read_text()))
            self.assertIn("--compact-start",run.call_args.args)
            self.assertIn("--eliminate",run.call_args.args)
            self.assertEqual(run.call_args.args[run.call_args.args.index("--start-points")+1],219)

    def test_triangle_compact_cli(self):
        args=sbp.parse_args(["triangle","--degree","31","--family","recursive","--compact-start","--out","x"])
        self.assertTrue(args.compact_start)

if __name__=="__main__":
    unittest.main()
