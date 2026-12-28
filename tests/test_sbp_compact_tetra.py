"""Tetrahedral compact start regression: proved q36 rule dominates q35."""
from pathlib import Path
from types import SimpleNamespace
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
sys.path.insert(0,str(ROOT/"code"))
import sbp_collocated as sbp
import family_search as search


class CompactTetraTests(unittest.TestCase):
    def source(self):
        path=sbp.ROOT/"rules/atlas/sym/boundary_collocated/tetra/CA-T3-36-4453-PI-SBP.json"
        self.assertTrue(sbp.is_proven_and_ready(path))
        return path,sbp.load_rule(path)

    def test_exact_higher_degree_warm_layout_and_fixed_face(self):
        _,source=self.source()
        xy,_=sbp._repo_facet_rule("triangle",36,False)
        fixed=sbp.build_tetra_boundary_orbits_from_face(np.column_stack([1-xy.sum(1),xy]))
        prob,theta=sbp._warm_tetra_problem(35,fixed,source)
        self.assertEqual((prob.total_nodes,prob.n_params,prob.m),(4453,762,441))
        x,w=prob.expand_rule(theta)
        dist,idx=cKDTree(source["nodes"]).query(x)
        self.assertLess(dist.max(),1e-14)
        np.testing.assert_allclose(w,np.asarray(source["weights"])[idx],rtol=1e-12,atol=1e-15)
        self.assertLess(np.max(abs(prob.residual_only(theta))),1e-12)

    def test_higher_proved_sbp_caps_lower_degree_and_warm_attempt_first(self):
        source,_=self.source()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"boundary_collocated"
            (folder/"tetra").mkdir(parents=True)
            for fn in ("family.json","check.py"):
                shutil.copyfile(search.family_directory(search.RULES,folder.name)/fn,folder/fn)
            for path in (source,source.with_suffix(".proof")):
                shutil.copyfile(path,folder/"tetra"/path.name)
            opts=SimpleNamespace(tries=2,seed=42,timeout=30)
            job=search.Search(folder,"tetra",35,opts,Path(tmp))
            with patch.object(job,"run") as run:
                job.solve()
            self.assertEqual(job.boundary_cap,4452)
            self.assertIn("--compact-start",run.call_args_list[0].args)
            self.assertIn("--max-points",run.call_args_list[1].args)
            self.assertEqual(run.call_args_list[1].args[-1],4452)
            # Even a misleading candidate cannot be chosen over this cap.
            p=Path(tmp)/"CA-T3-35-5085-PI-SBP.json"
            with patch.object(search.family_checks,"check_file") as check:
                job.consider(p)
            check.assert_not_called()
            self.assertIsNone(job.best)

    def test_oversized_legacy_lattice_skips_nonlinear_fit(self):
        prob=SimpleNamespace(total_nodes=5085)
        with patch.object(sbp,"MAX_POINTS",4452), patch.object(sbp,"ELIMINATE",True), \
             patch.object(sbp,"_tetra_lattice_problem",return_value=(prob,None)), \
             patch.object(sbp,"_vp_solve") as vp:
            self.assertIsNone(sbp._solve_tetra_lattice(35,[]))
        vp.assert_not_called()

    def test_tetra_compact_cli(self):
        args=sbp.parse_args(["tetra","--degree","35","--compact-start","--max-points","4452","--out","x"])
        self.assertTrue(args.compact_start)
        self.assertEqual(args.max_points,4452)


if __name__=="__main__":
    unittest.main()
