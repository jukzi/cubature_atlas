"""Regression tests for bounded explicit spherical dense search budgets."""
from pathlib import Path
import tempfile
import unittest
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"tools")]
import sphere_grid_search as sg
from rule_io import load_rule


class SphereGridBudgetTests(unittest.TestCase):
    def test_explicit_budget_is_instance_specific(self):
        default=sg.System(3,True,False)
        low=sg.System(3,True,False,max_elements=71)
        exact=sg.System(3,True,False,max_elements=72)
        v=np.r_[np.log([sg.V/2]),[1.],[.2]]
        self.assertIsNone(default.max_elements)
        with self.assertRaisesRegex(ValueError,"exceeds dense budget"):
            low.residual(v)
        np.testing.assert_array_equal(default.residual(v),exact.residual(v))
        self.assertIsNone(default.max_elements)

    def test_driver_has_no_fixed_degree_specific_cap(self):
        import shutil
        from types import SimpleNamespace
        from unittest.mock import patch
        import family_search as driver
        opts=SimpleNamespace(tries=1, seed=42, timeout=30, solver="auto", starter="auto")
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)/driver.PI
            folder.mkdir()
            for fn in ("family.json","check.py"):
                shutil.copyfile(driver.family_directory(driver.RULES,driver.PI)/fn,folder/fn)
            for degree in (51,53,65,69):
                with self.subTest(degree=degree):
                    job=driver.Search(folder,"sphere",degree,opts,Path(work))
                    with patch.object(job,"run") as run:
                        self.assertTrue(job.improved())
                    central=[call.args for call in run.call_args_list if call.args[call.args.index("--mode")+1]=="central"]
                    free=[call.args for call in run.call_args_list if call.args[call.args.index("--mode")+1]=="free"]
                    self.assertTrue(central)
                    for args in central:
                        self.assertNotIn("--max-elements",args)
                    for args in free:
                        self.assertNotIn("--max-elements",args)

    def test_cli_rejects_nonpositive_request(self):
        with tempfile.TemporaryDirectory() as work:
            for n in ("0","-1"):
                with self.assertRaises(SystemExit) as failure:
                    sg.main(["--degree","3","--points","6","--out",work,
                             "--max-elements",n])
                self.assertEqual(failure.exception.code,2)

    def test_cli_replay_records_explicit_budget(self):
        with tempfile.TemporaryDirectory() as work:
            sg.main(["--degree","3","--points","8","--mode","central",
                     "--grid","fibonacci","--seed","44","--tries","1",
                     "--seconds","15","--max-elements","20000000","--out",work])
            files=list(Path(work).glob("CA-S2-03-*-PI-MPC.json"))
            self.assertTrue(files)
            for path in files:
                rule=load_rule(path)
                self.assertIn("--max-elements 20000000",rule["reproduce"]["command"])
                self.assertTrue(sg.valid(3,np.asarray(rule["nodes"]),np.asarray(rule["weights"]),False))


if __name__=="__main__":
    unittest.main()
