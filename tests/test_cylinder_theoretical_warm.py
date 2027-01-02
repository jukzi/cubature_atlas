"""Warm ring decomposition preserves a reflected polygon source layout."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
from cylinder_theoretical_warm import unpack
from cylinder_theoretical_rings import expand


class CylinderWarmTest(unittest.TestCase):
    def test_ring_decomposition(self):
        x=np.array([[.25,.4],[.6,0.],[0.,.8],[0.,0.]])
        order=np.array([8,6,1,1]);mid=np.array([False,True,False,True]);phase=np.array([0.,np.pi/6,0.,0.])
        nodes=expand(x,order,mid,phase)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'source.json';path.write_text(json.dumps({'nodes':np.c_[nodes,np.ones(len(nodes))].tolist()}))
            args=unpack(path); recovered=expand(*args)
        self.assertEqual(len(recovered),len(nodes))
        distance,idx=cKDTree(nodes).query(recovered)
        self.assertLess(float(distance.max()),1e-9)
        self.assertEqual(len(set(idx)),len(nodes))

if __name__=='__main__':unittest.main()
