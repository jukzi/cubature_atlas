import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import prism_proof as p
try:
    import flint
except ImportError:
    flint=None

@unittest.skipIf(flint is None,'python-flint not installed')
class PrismProofStreamTests(unittest.TestCase):
    def test_exact_row_sums(self):
        a=flint.arb
        C=flint.arb_mat(3,3,[1,2,-1,0,1,1,-1,0,2])
        J=flint.arb_mat(3,3,[2,1,0,-1,0,3,1,2,-2])
        full=flint.arb_mat(3,3,[int(i==j) for i in range(3) for j in range(3)])-C*J
        blocks=[(0,flint.arb_mat(3,2,[J[i,j] for i in range(3) for j in range(2)])),(2,flint.arb_mat(3,1,[J[i,2] for i in range(3)]))]
        got=p.krawczyk_row_sums(C,blocks)
        self.assertEqual(got,[sum(abs(full[i,j]) for j in range(3)) for i in range(3)])
        with self.assertRaises(ValueError):p.krawczyk_row_sums(C,blocks[:1])
    def test_interval_enclosures(self):
        C=flint.arb_mat(2,2,[1,-2,3,1]);a=flint.arb
        B=flint.arb_mat(2,1,[a(1,'0.01'),a(-2,'0.02')]);D=flint.arb_mat(2,1,[a(2,'0.03'),a(1,'0.04')])
        got=p.krawczyk_row_sums(C,[(0,B),(1,D)])
        for b in (-1,1):
            J=flint.arb_mat(2,2,[a(1)+a('0.009')*b,a(2)-a('0.029')*b,a(-2)+a('0.019')*b,a(1)-a('0.039')*b]);E=flint.arb_mat(2,2,[1,0,0,1])-C*J
            for i in range(2):self.assertTrue(sum(abs(E[i,j]) for j in range(2)).upper()<=got[i].upper())
