"""Check cached cyclic complex powers and analytic Cartesian derivatives."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from hyperball_cyclic_equal import polys


class CyclicPowersTests(unittest.TestCase):
    def test_powers_and_derivatives(self):
        x=np.array([[.2,.3,-.4,.1],[0.,0.,.3,-.5],[-.6,.1,0.,0.]])
        e=np.array([[0,0,0,0],[4,2,1,1],[9,0,0,7],[0,2,3,4],[1,0,0,0]])
        im=np.array([False,True,False,True,True])
        values,jac=polys(x,e,im)
        z=np.c_[x[:,0]+1j*x[:,1],x[:,0]-1j*x[:,1],x[:,2]+1j*x[:,3],x[:,2]-1j*x[:,3]]
        for k,exp in enumerate(e):
            v=np.prod(z**exp,axis=1)
            np.testing.assert_allclose(values[k],v.imag if im[k] else v.real,atol=2e-15,rtol=2e-15)
        for j in range(4):
            plus=x.copy();minus=x.copy()
            plus[:,j]+=1e-6;minus[:,j]-=1e-6
            fd=(polys(plus,e,im)[0]-polys(minus,e,im)[0])/2e-6
            np.testing.assert_allclose(jac[:,:,j],fd,atol=3e-10,rtol=3e-7)

if __name__=='__main__':
    unittest.main()
