"""Keep valid improvements when initial orbit removal uses the full budget."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import collocated_4d_lm as solver


class WarmStartTest(unittest.TestCase):
    def test_first_reduction_survives_deadline(self):
        args = ["solver", "tesseract", "--degrees", "3", "--seconds", "0",
                "--init", "lobatto", "--out", "unused", "--restart"]
        initial = [SimpleNamespace(size=16), SimpleNamespace(size=8)]
        reduced = initial[:1]
        with patch.object(sys, "argv", args), patch.object(solver, "Problem", **{"return_value.tol": 1e-10}), \
                patch.object(solver, "load", return_value=(initial, [], 0.)), \
                patch.object(solver, "reduce", return_value=(reduced, [])), \
                patch.object(solver, "write", return_value="candidate") as write:
            solver.main()
        write.assert_called_once()
        self.assertEqual(write.call_args.args[1], reduced)
