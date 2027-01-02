"""Exercise the same programs and directory dispatch used by Verify atlas rules."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_families
import family_checks as checks


class FamilyTests(unittest.TestCase):
    def test_every_family_has_a_program(self):
        for metadata in checks.RULES.glob("*/family.json"):
            with self.subTest(family=metadata.parent.name):
                program = runpy.run_path(str(metadata.with_name("check.py")))
                self.assertTrue(callable(program["check"]))
                self.assertTrue(program["check"].__doc__)

    def test_one_stored_rule_per_populated_family(self):
        for family, folder in checks.atlas.family_directories(checks.RULES):
            paths = list(checks.family_rule_files(checks.RULES, family))
            if not paths:
                continue
            with self.subTest(family=folder.name):
                program = runpy.run_path(str(folder / "check.py"))
                smallest = min(paths, key=lambda p: p.stat().st_size)
                checks.check_file(folder, smallest, program["check"])

    def test_dispatch_invokes_the_folder_program(self):
        path = checks.domain_directory(checks.RULES, "equal_weights", "interval") / "CA-C1-03-2-PI-EQW.json"
        with patch.object(check_families.runpy, "run_path", return_value={"check": self.fail}) as load:
            with self.assertRaises(AssertionError):
                check_families.verify([path])
            load.assert_called_once_with(str(checks.RULES / "atlas/asym/equal_weights" / "check.py"))

    def test_dispatch_fails_closed_for_missing_program(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                check_families.verify([Path(tmp) / "square" / "missing.json"])

    def test_run_reuses_locations_only_within_the_run(self):
        folder = checks.RULES / "atlas/asym/equal_weights"
        path = checks.domain_directory(checks.RULES, "equal_weights", "interval") / "CA-C1-03-2-PI-EQW.json"
        check = runpy.run_path(str(folder / "check.py"))["check"]
        with patch.object(checks, "domain_directories", wraps=checks.domain_directories) as dirs:
            self.assertEqual(checks.run(folder, [path, path], check), 0)
            self.assertEqual(dirs.call_count, 1)
            # A later invocation must discover the layout anew.
            self.assertEqual(checks.run(folder, [path], check), 0)
            self.assertEqual(dirs.call_count, 2)

    def test_degree_and_count_are_not_minimality_proofs(self):
        folder = checks.RULES / "atlas/asym/PO"
        program = runpy.run_path(str(folder / "check.py"))
        with self.assertRaisesRegex(ValueError, "no point saving"):
            program["check"](dict(_q="PO", domain="square", degree=1, points=2))

    def test_changed_rules_only(self):
        name = "rules/literature/1d/interval/sym/equal_weights_1874/CA-C1-03-2-PI-EQW.json"
        with patch.object(subprocess, "check_output", return_value=(name + "\0").encode()) as git:
            self.assertEqual(check_families.changed("HEAD^1"), [ROOT / name])
            self.assertIn("--no-renames", git.call_args.args[0])
            self.assertIn("--diff-filter=AM", git.call_args.args[0])

    def test_cli_accepts_proposal_and_rejects_bad_weights(self):
        folder = checks.RULES / "atlas/asym/equal_weights"
        original = checks.domain_directory(checks.RULES, "equal_weights", "interval") / "CA-C1-03-2-PI-EQW.json"
        data = json.loads(original.read_text())
        data.pop("symmetry", None)
        data["status"] = "proposed"
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / original.name
            command = [sys.executable, str(folder / "check.py"), str(candidate)]
            candidate.write_text(json.dumps(data))
            subprocess.run(command, cwd=tmp, check=True, capture_output=True)
            data["nodes"][0][-1] += 1e-13
            candidate.write_text(json.dumps(data))
            result = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("equal weights", result.stderr)

    def test_family_is_selected_by_directory(self):
        candidate = checks.domain_directory(checks.RULES, "equal_weights", "interval") / "CA-C1-03-2-PI-EQW.json"
        with self.assertRaisesRegex(ValueError, "wrong family"):
            checks.check_file(checks.family_directory(checks.RULES, "gauss_lobatto"), candidate, self.fail)

    def test_false_symmetry_label_is_not_enough(self):
        rule = dict(domain="square", nodes=[[0.5, 0.0]], weights=[4.0], symmetry="full")
        with self.assertRaisesRegex(ValueError, "full symmetry"):
            checks.full(rule)

    def test_boundary_nodes_alone_do_not_imply_facet_exactness(self):
        # The four vertices integrate constants, but miss the quadratic edge moments.
        x = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
        rule = dict(domain="square", nodes=x, weights=[1.0] * 4, degree=3)
        with self.assertRaisesRegex(ValueError, "every facet"):
            checks.boundary(rule, recursive=False)

    def test_nonrecursive_boundary(self):
        rule = dict(domain="square", nodes=[[1, 0], [-1, 0], [0, 1], [0, -1]],
                    weights=[1.0] * 4, degree=1)
        checks.boundary(rule, recursive=False)
        with self.assertRaisesRegex(ValueError, "corner"):
            checks.boundary(rule, recursive=True)

    def test_density(self):
        rule = dict(domain="interval", nodes=[[0.0], [0.8]], weights=[1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "theoretical weights"):
            checks.density(rule)

    def test_kernels_agree(self):
        x = np.arange(1200, dtype=float).reshape(-1, 1)
        for last in [1199, 0]:
            x[-1] = last
            order = np.lexsort(x.T)
            self.assertEqual(checks.distinct(order, x), checks._distinct(order, x))
        x, w = np.polynomial.legendre.leggauss(32)
        self.assertAlmostEqual(checks.legendre_error(x, w, 62), checks._legendre_error(x, w, 62))

    def test_literature_and_interval_constraints(self):
        with self.assertRaisesRegex(ValueError, "source"):
            checks.literature(dict(origin="literature"))
        folder = checks.family_directory(checks.RULES, "gauss_lobatto")
        check = runpy.run_path(str(folder / "check.py"))["check"]
        rule = dict(domain="interval", nodes=[[-0.5], [0.5]], weights=[1, 1], degree=1)
        with self.assertRaisesRegex(ValueError, "grid"):
            check(rule)

class DuplicateTests(unittest.TestCase):
    def test_exact_linear_rule_with_signed_zero_duplicates_fails_cli(self):
        """Two copies of the midpoint integrate linears but count as one node."""
        folder = checks.RULES / "atlas/asym/equal_weights"
        source = checks.domain_directory(checks.RULES, "equal_weights", "interval") / "CA-C1-03-2-PI-EQW.json"
        rule = json.loads(source.read_text())
        rule.update(id="CA-C1-01-2-PI-EQW", degree=1, nodes=[[0., 1.], [-0., 1.]])
        # The modified degree and nodes invalidate the source rule's derived metadata.
        rule.pop("embedding", None)
        rule.pop("interpolation", None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / (rule["id"] + ".json")
            path.write_text(json.dumps(rule))
            result = subprocess.run([sys.executable, folder / "check.py", path], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("duplicate node", result.stderr)
