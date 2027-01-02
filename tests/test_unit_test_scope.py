"""Only understood, isolated diffs can select a shorter unit test run."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from unit_test_scope import (web_test_files, proof_test_files, select_scope,
                             iter_cases, integration_ids, partition_cases)


class ScopeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name, body in {
            "test_frontend.py": "template = 'site_template/index.html'",
            "test_language_links.py": "render = 'index.html'",
            "test_build_atlas.py": "def test_math(): pass",
            "test_other_web.py": "translation = 'i18n/de.json'",
            "test_other.py": "def test_solver(): pass",
            "test_verify_rigorous.py": "def test_dispatch(): pass",
            "test_prepare_pr_rules.py": "def test_pipeline(): pass",
            "test_sphere3_stored_residual.py": "import sphere3_stored_residual",
            "test_misc.py": "import verify_sphere3",
            "test_home_static.py": "import home_static",
            "test_assemble_pages.py": "import assemble_pages",
            "test_volume.py": "import volume_proof",
            "test_4d.py": "import verify_4d",
            "test_tesseract.py": "def test_math(): pass",
        }.items():
            (self.root / name).write_text(body)

    def test_web_and_changed_test(self):
        chosen = web_test_files(["site_template/index.html"], self.root)
        self.assertIn("test_other_web.py", chosen)
        self.assertNotIn("test_other.py", chosen)
        chosen = web_test_files(["i18n/de.json", "tests/test_other.py"], self.root)
        self.assertIn("test_other.py", chosen)

    def test_numerical_or_unknown_change_is_full(self):
        for path in ("code/family_search.py", "tools/verify_rigorous.py", "requirements-search.txt",
                     "tests/helper.py", ".github/workflows/unit-tests.yml", "rules/example.json"):
            with self.subTest(path=path):
                self.assertIsNone(web_test_files(["site_template/index.html", path], self.root))

    def test_proof_scope_includes_domain_direct_imports_and_pipeline(self):
        scope, files = select_scope(["tools/verify_sphere3.py"], self.root)
        self.assertEqual(scope, "Domain-proof-only")
        self.assertIn("test_sphere3_stored_residual.py", files)
        self.assertIn("test_misc.py", files)
        self.assertIn("test_prepare_pr_rules.py", files)
        self.assertIn("test_verify_rigorous.py", files)
        self.assertNotIn("test_other.py", files)
        self.assertIsNone(proof_test_files(["tools/verify_sphere3.py", "tools/verify_rigorous.py"], self.root))
        self.assertIsNone(proof_test_files(["tools/verify_sphere3.py", "code/cubature_generic.py"], self.root))

    def test_isolated_new_helpers_select_relevant_tests(self):
        for path, target in (("tools/home_static.py","test_home_static.py"),
                             ("tools/assemble_pages.py","test_assemble_pages.py")):
            scope,files=select_scope([path],self.root)
            self.assertEqual(scope,"Website-only")
            self.assertIn(target,files)
            self.assertNotIn("test_other.py",files)
        scope,files=select_scope(["tools/volume_proof.py","tools/refine_volume_interpolation.py"],self.root)
        self.assertEqual(scope,"Domain-proof-only")
        self.assertIn("test_volume.py",files)
        self.assertIn("test_verify_rigorous.py",files)
        scope,files=select_scope(["tools/verify_4d.py"],self.root)
        self.assertEqual(scope,"Domain-proof-only")
        self.assertIn("test_4d.py",files)
        self.assertIn("test_tesseract.py",files)
        self.assertIn("test_sphere3_stored_residual.py",files)
        self.assertIsNone(proof_test_files(["tools/verify_4d.py","tools/build_atlas.py"],self.root))

    def test_missing_diff_or_test_is_full(self):
        for paths in (None, [], ["tests/test_other.py"], ["site_template/index.html", "tests/test_deleted.py"]):
            self.assertIsNone(web_test_files(paths, self.root))


class PartitionTests(unittest.TestCase):
    def test_partition_covers_every_test_and_rejects_stale_ids(self):
        class Fixture(unittest.TestCase):
            def test_fast(self):
                pass

            def test_integration(self):
                pass

        a = Fixture("test_fast")
        b = Fixture("test_integration")
        cases = list(iter_cases(unittest.TestSuite([unittest.TestSuite([a]), b])))
        fast, slow = partition_cases(cases, {b.id()})
        self.assertEqual(fast, [a])
        self.assertEqual(slow, [b])
        self.assertEqual(len(fast) + len(slow), len(cases))
        with self.assertRaisesRegex(ValueError, "unknown integration"):
            partition_cases(cases, {"deleted.test"})
        with self.assertRaisesRegex(ValueError, "duplicate discovered"):
            partition_cases([a, a], set())

    def test_manifest_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            manifest = directory / "integration-tests.txt"
            manifest.write_text("# comment\n\nmodule.Case.test_cli\n")
            self.assertEqual(integration_ids(directory), {"module.Case.test_cli"})
            manifest.write_text("module.Case.test_cli\nmodule.Case.test_cli\n")
            with self.assertRaisesRegex(ValueError, "duplicate integration"):
                integration_ids(directory)


if __name__ == "__main__":
    unittest.main()
