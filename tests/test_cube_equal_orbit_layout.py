"""Cheap structure, residual and analytic-Jacobian regression tests."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
import cube_equal_orbit_layout as solver


class CubeEqualOrbitLayoutTests(unittest.TestCase):
    def test_all_orbit_strata_and_coordinate_derivatives(self):
        layout=(1,1,1,1,1,1,1)
        s=solver.System(7,layout)
        x=np.linspace(.15,.83,s.nvar)
        nodes=s.expand(x)
        self.assertEqual(len(nodes),sum(solver.SIZES))
        self.assertEqual(len(set(map(tuple,nodes))),len(nodes))
        r,j=s.evaluate(x)
        for k in range(s.nvar):
            v=np.zeros(len(x))
            v[k]=1.e-6
            np.testing.assert_allclose(j[:,k],(s.evaluate(x+v)[0]-s.evaluate(x-v)[0])/2.e-6,atol=5.e-9,rtol=5.e-7)
        py_r,py_j=solver.residual_jac(x,s.slots,s.weights,s.terms,s.degree,s.perms)
        np.testing.assert_allclose(r,py_r,atol=1.e-13)
        np.testing.assert_allclose(j,py_j,atol=1.e-13)

    def test_degree_five_axis_diagonal_rule(self):
        s=solver.System(5,(0,2,0,1,0,0,0))
        b=np.sqrt(5./18.)
        total=10./3.-4*b
        squares=8./9.
        discriminant=np.sqrt(2*squares-total*total)
        x=np.sqrt([(total+discriminant)/2,(total-discriminant)/2,b])
        self.assertLess(np.max(np.abs(s.evaluate(x)[0])),1.e-14)
        nodes=s.expand(x)
        self.assertEqual(len(nodes),20)
        self.assertLess(np.abs(nodes).max(),1.)
        weights=np.full(20,.4)
        self.assertLess(solver.atlas.moment_residual('cube',5,nodes,weights),1.e-14)


if __name__=="__main__":
    unittest.main()
