"""4D numerical search routes and unchanged rigorous certificates."""
import tempfile
from pathlib import Path
import sys
import unittest
import shutil
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'code')]
import family_search as search
import tesseract_search as tess
from verify_4d import check
from fractions import Fraction

class TesseractSearchTests(unittest.TestCase):
    def test_only_supported_families_register_4d(self):
        supported = (search.PI, *search.SYMMETRIC, *search.BOUNDARY,
                     "equal_weights", "theoretical_weights", "embedded",
                     "symmetric_equal_weights", "symmetric_theoretical_weights", "symmetric_embedded")
        for f,domains in search.DOMAINS.items():
            self.assertEqual('tesseract' in domains, f in supported)
            self.assertEqual('pentatope' in domains, f in (*supported, 'symmetric_interpolation'))
            self.assertNotIn('interval',domains)
    def test_fixed_weight_backends_dispatch_and_check_real_rules(self):
        for family in ("equal_weights", "theoretical_weights"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)/family
                folder.mkdir()
                for name in ("family.json", "check.py"):
                    shutil.copyfile(search.family_directory(search.RULES, family)/name, folder/name)
                work = Path(tmp)/"work"
                work.mkdir()
                options = SimpleNamespace(tries=3, seed=42, timeout=18,
                                          planned_estimate=16, author="test")
                job = search.Search(folder, "tesseract", 2, options, work)
                path = job.solve()
                self.assertIsNotNone(path)
                rule = search.load_rule(path)
                self.assertEqual(rule["family"], family)
                self.assertEqual(rule["degree"], 2)
                self.assertLessEqual(rule["points"], 16)
                self.assertGreater(min(rule["weights"]), 0)
                self.assertEqual(rule["reproduce"]["script"],
                                 "code/equal_lm_4d.py" if family == "equal_weights" else "code/tw4d_lm.py")
    def test_real_family_entrypoints(self):
        for family,count in [(search.PI,8),('minimal_fully_symmetric',16)]:
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/family;folder.mkdir()
                for name in ('family.json','check.py'):
                    shutil.copyfile(search.family_directory(search.RULES,family)/name,folder/name)
                with patch.object(search.Search,'compatible_symmetric_incumbent'):
                    self.assertEqual(search.main(folder,['--domain','tesseract','--degree','3','--timeout','15']),0)
                entry,=search.catalog(folder,'tesseract'); self.assertEqual(entry.count,count)
                rule=search.load_rule(entry.path)
                stored,exist=check('tesseract',3,[[Fraction(str(v)) for v in x] for x in rule['nodes']],[Fraction(str(w)) for w in rule['weights']])
                self.assertTrue(stored['res_ok']); self.assertTrue(exist['proved'])
    def test_real_pentatope_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/search.PI;folder.mkdir()
            for name in ('family.json','check.py'):
                shutil.copyfile(search.family_directory(search.RULES,search.PI)/name,folder/name)
            with patch.object(search.Search,'compatible_symmetric_incumbent'):
                self.assertEqual(search.main(folder,['--domain','pentatope','--degree','3','--tries','2','--timeout','15']),0)
            entry,=search.catalog(folder,'pentatope'); self.assertEqual(entry.count,15)
            r=search.load_rule(entry.path)
            self.assertEqual(r['family'],search.PI)
            stored,exist=check('pentatope',3,[[Fraction(str(v)) for v in x] for x in r['nodes']],[Fraction(str(w)) for w in r['weights']])
            self.assertTrue(stored['res_ok']);self.assertTrue(exist['proved'])
    def test_numba_analytic_orbit_jacobian(self):
        E=tess.basis(5); target=np.array([np.prod(1./(e+1)) for e in E]);scale=np.prod(np.sqrt(2*E+1),axis=1)
        rows=np.array([[[0,0,0,1],[0,0,1,0],[0,1,0,0],[1,0,0,0]],[[1,1,1,1]]*4]);offs=np.array([0,2,4]);sizes=np.array([4,1]);v=np.array([.3,.7,.7,.5]);r,J=tess.orbit_moments_jac(E,target,scale,rows,offs,sizes,v)
        for i in range(len(v)):
            h=1e-6;u=v.copy();u[i]+=h;z=v.copy();z[i]-=h
            fd=(tess.orbit_moments_jac(E,target,scale,rows,offs,sizes,u)[0]-tess.orbit_moments_jac(E,target,scale,rows,offs,sizes,z)[0])/(2*h)
            np.testing.assert_allclose(fd,J[:,i],rtol=1e-7,atol=1e-8)
    def test_compact_degree_five(self):
        with tempfile.TemporaryDirectory() as tmp:
            tess.main(['--degree','5','--max-nodes','24','--seconds','15','--out',tmp])
            p,=Path(tmp).glob('*.json');r=search.load_rule(p);self.assertEqual(r['points'],24)
            stored,exist=check('tesseract',5,[[Fraction(str(v)) for v in x] for x in r['nodes']],[Fraction(str(w)) for w in r['weights']]);self.assertTrue(stored['res_ok']);self.assertTrue(exist['proved'])
if __name__=='__main__':unittest.main()
