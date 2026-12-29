import json, tempfile, subprocess, sys, unittest
from pathlib import Path
import numpy as np
class FourierEQW(unittest.TestCase):
 def test_moments_rank(self):
  with tempfile.TemporaryDirectory() as d:
   script=Path(__file__).resolve().parents[1]/'code/tesseract_fourier_eqw.py'
   subprocess.run([sys.executable,str(script),'--out',d],check=True)
   rows=np.array(json.loads((Path(d)/'CA-C4-02-5-PI-EQW.json').read_text())['nodes'])
   X,W=rows[:,:4],rows[:,4]
   self.assertEqual(len(X),5);self.assertTrue(np.all(np.abs(X)<1))
   np.testing.assert_equal(W,np.full(5,16/5))
   A=np.c_[np.ones(5),X]
   G=A.T@(W[:,None]*A)
   np.testing.assert_allclose(G,np.diag([16]+[16/3]*4),atol=1e-14)
   self.assertEqual(np.linalg.matrix_rank(G),5)
