"""Smooth full-D3h mass continuation: derivative and real orbit deletion."""
from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"),str(ROOT/"tools")]
import prism_compact_fade as fade
import prism_compact_extend as compact
import prism_orthogonal_search as orthogonal


class PrismCompactFadeTests(unittest.TestCase):
    def test_fixed_mass_chain_rule(self):
        rows=np.array([[.15,.25,.6,.7,.3],
                       [.2,.2,.6,0.,.4],
                       [1/3,1/3,1/3,.3,.3]])
        s=compact.CompactSystem(9)
        f=fade.FixedMassFit(s,rows)
        f.fixed=1
        f.mass=.12
        self.assertAlmostEqual(f.decode(f.v)[2][1],.12)
        _,J=f.eval(f.v)
        active=np.arange(len(f.v))!=1
        d=np.zeros_like(f.v)
        d[active]=np.random.default_rng(42).normal(size=active.sum())*1e-7
        numeric=(f.eval(f.v+d,False)-f.eval(f.v-d,False))/2
        np.testing.assert_allclose(numeric,J@d,rtol=1e-7,atol=1e-12)

    def test_actual_compact_orbit_fading(self):
        src=compact.load_rule(ROOT/"rules/literature/3d/diallo_worku_2026/prism/CA-W3-05-16-PI-DW.json")
        rows=orthogonal.orbits(src["nodes"],src["weights"])
        s=compact.CompactSystem(3)
        sol=fade.candidate(s,rows,time.monotonic()+15,4,15)
        self.assertIsNotNone(sol)
        X,W=orthogonal.expand(sol)
        self.assertLess(len(W),16)
        self.assertGreater(W.min(),0)
        self.assertGreater(compact.atlas.margin("prism",X),0)
        self.assertEqual(compact.atlas.rule_symmetry_key(dict(domain="prism",nodes=X,weights=W)),"full")
        self.assertLess(compact.atlas.moment_residual("prism",3,X,W),3e-14)

    def test_cli_writes_both_families_and_replay_path(self):
        import tempfile
        from unittest.mock import patch
        source = ROOT/"rules/literature/3d/diallo_worku_2026/prism/CA-W3-05-16-PI-DW.json"
        label = "rules/literature/3d/diallo_worku_2026/prism/CA-W3-05-16-PI-DW.json"
        for family,tag in (("minimal_pointcount_for_degree_n_PI","MPC"),
                           ("minimal_fully_symmetric","MSYM")):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                argv=["python","--from-rule",str(source),"--source-label",label,
                      "--family",family,"--degree","3","--seconds","15",
                      "--tries","1","--out",tmp]
                with patch.object(sys,"argv",argv):
                    fade.main()
                paths=list(Path(tmp).glob("CA-*.json"))
                self.assertEqual(len(paths),1)
                rule=compact.load_rule(paths[0])
                self.assertEqual(rule["family"],family)
                self.assertEqual(rule["symmetry"],"full")
                self.assertTrue(rule["id"].endswith("-"+tag))
                self.assertIn("--from-rule "+label,rule["reproduce"]["command"])
                self.assertIn("--family "+family,rule["reproduce"]["command"])

    def test_driver_fades_only_accepted_compact_candidate_and_keeps_miss(self):
        import shutil
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        import family_search as driver

        source=driver.RULES/"literature/3d/diallo_worku_2026/prism/CA-W3-27-1080-PI-DW.json"
        opts=SimpleNamespace(tries=3, seed=42, timeout=180, solver="auto", starter="auto")
        for family,tag in ((driver.PI,"MPC"),("minimal_fully_symmetric","MSYM")):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)/family
                folder.mkdir()
                for name in ("family.json","check.py"):
                    shutil.copyfile(driver.family_directory(driver.RULES,family)/name,folder/name)
                job=driver.Search(folder,"prism",29,opts,Path(tmp))
                accepted=Path(tmp)/f"CA-W3-29-1330-PI-{tag}.json"
                load=driver.load_rule
                def run_mock(script,*args,**kwargs):
                    if script=="prism_compact_extend.py":
                        # Isolate routing from the separately tested numerical
                        # acceptance; imitate a newly accepted compact checkpoint.
                        job.best=accepted
                        job.count=1330
                def load_mock(path):
                    if path==accepted:
                        return dict(domain="prism",degree=29,family=family,
                                    quality="PI",symmetry="full")
                    return load(path)
                with patch.object(Path,"glob",return_value=[source]), \
                     patch.object(driver,"load_rule",side_effect=load_mock), \
                     patch.object(job,"run",side_effect=run_mock) as run:
                    self.assertTrue(job.prism_compact_warm())
                self.assertEqual([c.args[0] for c in run.call_args_list],
                                 ["prism_compact_extend.py","prism_compact_fade.py"])
                args=run.call_args.args
                self.assertEqual(args[args.index("--from-rule")+1],accepted)
                self.assertEqual(args[args.index("--source-label")+1],"results/"+accepted.name)
                self.assertEqual(args[args.index("--family")+1],family)
                self.assertLessEqual(args[args.index("--seconds")+1],60)
                self.assertEqual(job.best,accepted)
                # With no smaller accepted extension, never launch the fade.
                with patch.object(Path,"glob",return_value=[source]), \
                     patch.object(job,"run") as run:
                    self.assertTrue(job.prism_compact_warm())
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0],"prism_compact_extend.py")
                self.assertEqual(job.best,accepted)
