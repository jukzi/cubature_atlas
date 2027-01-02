"""The streamed harmonic proof uses the complete exact chart system."""
from fractions import Fraction as F
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import null_space

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import sphere3_harmonic_proof as harmonic
import sphere3_free_proof as free
import add_interpolation as interp
from verify_embedding import stereo_eval


def simplex():
    p = null_space(np.ones((1,5)))*math.sqrt(5/4)
    return [[F(str(v)) for v in x] for x in p]


class HarmonicProofTests(unittest.TestCase):
    def test_complete_real_basis_and_analytic_chart_derivative(self):
        chart = (0,1,[1,2,3])
        t = [0.11,-0.23,0.07]
        x,_ = stereo_eval(chart,t)
        n = 4
        H = harmonic.chart_harmonics(n,chart,t)
        expected = interp.evaluation_matrix('sphere3',n,np.array([x])).ravel()*math.sqrt(2*math.pi**2)
        self.assertEqual(len(H),sum((l+1)**2 for l in range(n+1)))
        np.testing.assert_allclose([h.v for h in H],expected,atol=2e-13,rtol=2e-13)
        h = 1e-6
        for k in range(3):
            plus=t.copy()
            minus=t.copy()
            plus[k]+=h
            minus[k]-=h
            fd=(np.array([v.v for v in harmonic.chart_harmonics(n,chart,plus)])-
                np.array([v.v for v in harmonic.chart_harmonics(n,chart,minus)]))/(2*h)
            np.testing.assert_allclose([v.g[k] for v in H],fd,atol=2e-8,rtol=2e-8)

    def test_positive_simplex_strict_certificate(self):
        result=harmonic.prove(2,simplex(),[F(1,5)]*5)
        self.assertTrue(result['proved'],result)
        self.assertTrue(result['pos'])
        self.assertFalse(result['neg'])
        self.assertLess(result['dist'],1e-12)
        self.assertLess(result['contraction_bound'],1)

    def test_signed_construction_is_not_misclassified_positive(self):
        axes=[[F(s if a==b else 0) for a in range(4)] for b in range(4) for s in (-1,1)]
        result=harmonic.prove(2,simplex()+axes,[F(2,5)]*5+[F(-1,8)]*8)
        self.assertTrue(result['proved'],result)
        self.assertFalse(result['pos'])
        self.assertTrue(result['neg'])

    def test_invalid_or_inadequate_system_rejected(self):
        x=simplex()
        w=[F(1,5)]*5
        self.assertFalse(harmonic.prove(3,x,w)['proved'])
        x[0]=x[1]
        self.assertFalse(harmonic.prove(2,x,w)['proved'])
        with patch.object(interp,'memory_budget',return_value=1):
            self.assertIn('memory',harmonic.prove(2,simplex(),w)['reason'])

    def test_large_system_redirects_not_rejected_by_fixed_limit(self):
        x=[[F(1),F(0),F(0),F(0)]]*467
        w=[F(1,468)]*467
        with patch.object(harmonic,'prove',return_value={'proved':True}) as proof:
            self.assertTrue(free.prove_free(16,x,w)['proved'])
            proof.assert_called_once_with(16,x,w)
