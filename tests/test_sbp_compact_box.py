"""Compact recursive box starts: fixed face reuse, genuine warm interiors, budget guards."""
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
import sbp_collocated as sbp


def tensor_source(dim=3, m=3):
    x,w=sbp.gauss_lobatto_1d(m)
    arr=np.array([list(x[list(idx)]) for idx in product(range(m),repeat=dim)])
    mass=np.array([np.prod(w[list(idx)]) for idx in product(range(m),repeat=dim)])
    return dict(nodes=arr.tolist(),weights=mass.tolist(),points=len(mass))


class CompactBoxTests(unittest.TestCase):
    def test_warm_coordinates_and_matched_face_weights(self):
        for domain,dim in (("square",2),("cube",3)):
            with self.subTest(domain=domain):
                source=tensor_source(dim)
                fixed=(sbp.build_square_boundary_orbits(3,"lgl") if dim==2 else
                       sbp.build_cube_boundary_orbits(3,"lgl"))
                prob,theta=sbp._warm_box_problem(domain,3,fixed,source)
                self.assertEqual(prob.total_nodes,source["points"])
                x,w=prob.expand_rule(theta)
                delta,nearest=cKDTree(source["nodes"]).query(x)
                self.assertLess(float(delta.max()),1e-14)
                np.testing.assert_allclose(w,np.array(source["weights"])[nearest],atol=1e-14,rtol=1e-14)
                self.assertLess(float(np.max(abs(prob.residual_only(theta)))),1e-13)

    def test_replacing_face_retains_interior_not_old_boundary(self):
        source=tensor_source(3)
        fixed=sbp.build_cube_boundary_orbits(5,"lgl")
        prob,theta=sbp._warm_box_problem("cube",5,fixed,source)
        self.assertEqual(prob.n_free,1)  # only the center from the old 3^3 rule
        self.assertEqual(prob.fixed_orbits,fixed)
        self.assertEqual(prob.total_nodes,1+sum(mu for _,mu in fixed))
        _,free,_=prob.unpack(theta)
        np.testing.assert_array_equal(free,np.zeros((1,3)))
        self.assertTrue(np.all(theta[:prob.n_orbits]>0))

    def test_compact_mode_never_returns_tensor_sized_fallback(self):
        prob=SimpleNamespace(n_params=20,m=10,total_nodes=125)
        with patch.object(sbp,"_stored_box_sources",return_value=iter(())), \
             patch.object(sbp,"_compact_lattice_box",return_value=(prob,np.zeros(20))), \
             patch.object(sbp,"_lm_solve") as lm:
            self.assertIsNone(sbp._solve_compact_box("cube",7,[]))
        lm.assert_not_called()

    def test_smallest_eligible_square_face_across_families(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sbp,"ROOT",Path(tmp)):
            for family,tag,count in [("boundary_collocated","SBP",193),("boundary_collocated_recursive","SBR",201)]:
                folder=Path(tmp)/"rules"/family/"square"
                folder.mkdir(parents=True)
                (folder/f"CA-C2-27-{count}-PI-{tag}.json").write_text("{}")
            def load(path):
                return dict(domain="square",degree=27,family=path.parent.parent.name,quality="PI",symmetry="full",
                            nodes=[[0.,0.]],weights=[4.])
            with patch.object(sbp,"is_proven_and_ready",return_value=True), patch.object(sbp,"load_rule",side_effect=load), \
                 patch.object(sbp.boundary_check,"is_boundary_collocated",return_value=True), \
                 patch.object(sbp.boundary_check,"has_corners",return_value=True):
                _,path=sbp._repo_facet_rule("square",27,True)
                self.assertTrue(path.endswith("CA-C2-27-193-PI-SBP.json"))

    def test_compact_cli_options(self):
        args=sbp.parse_args(["cube","--degree","27","--compact-start","--compact-seconds","30","--out","x"])
        self.assertTrue(args.compact_start)
        self.assertEqual(args.compact_seconds,30)
        with self.assertRaises(SystemExit):
            sbp.parse_args(["cube","--degree","27","--compact-start","--tensor","--out","x"])


if __name__=="__main__":
    unittest.main()
