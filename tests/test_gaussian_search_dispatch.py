"""Exercise native Gaussian dispatch, planning and isolated family wrappers."""
from collections import defaultdict
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import family_search as search
import search_plan as planner
from rule_io import load_rule


NATIVE = {
    search.PI: "gaussian_search.py",
    search.PI[:-2]+"NI": "gaussian_search.py",
    "equal_weights": "gaussian_search.py",
    "minimal_fully_symmetric": "gaussian_symmetric_search.py",
    "interpolation": "gaussian_interpolation_search.py",
    "embedded": "embedded_search.py",
    "symmetric_equal_weights": "gaussian_equal_orbits.py",
    "symmetric_embedded": "embedded_symmetric_search.py",
}


class GaussianDispatchTests(unittest.TestCase):
    def family(self, root, family):
        folder = Path(root) / "a" / "b" / "c" / family
        folder.mkdir(parents=True)
        for name in ("family.json", "check.py"):
            shutil.copyfile(search.family_directory(search.RULES, family) / name, folder / name)
        return folder

    def test_only_implemented_families_scheduled(self):
        for dom in search.GAUSSIAN_DOMAINS:
            self.assertEqual({f for f, ds in search.DOMAINS.items() if dom in ds}, set(NATIVE))
        self.assertFalse(any("line_gauss" in ds for ds in search.DOMAINS.values()))
        with patch.object(planner, "inventory", return_value=(defaultdict(list), {})):
            jobs = planner.plan(maximum=4, domains=(*search.GAUSSIAN_DOMAINS, "line_gauss"), copies=False)
        self.assertTrue(jobs)
        self.assertTrue(all(j.action == "search" for j in jobs))
        self.assertEqual({j.family for j in jobs}, {"symmetric", "embedded", "interpolation", "equal_weights",
                                                          "symmetric_equal_weights", "symmetric_embedded"})
        self.assertFalse(any(j.family in ("symmetric", "symmetric_equal_weights", "symmetric_embedded")
                             and j.degree % 2 == 0 for j in jobs))
        self.assertEqual({j.degree for j in jobs if j.family == "embedded"}, {3, 4})
        self.assertEqual({j.degree for j in jobs if j.family == "symmetric_embedded"}, {3})
        self.assertEqual({j.estimate for j in jobs if j.family == "interpolation" and j.degree == 2}, {6, 10, 15})
        self.assertEqual(planner.forecast("symmetric", "space_gauss", 3, [])[0], 6)

    def test_mocked_family_routing_and_even_free_gaps(self):
        # These assertions describe the native legacy dispatch. NI now uses
        # free-quality reduction by default, verified separately below.
        opts = SimpleNamespace(tries=2, seed=17, timeout=25, solver="legacy")
        for domain in search.GAUSSIAN_DOMAINS:
            for family, script in NATIVE.items():
                with self.subTest(domain=domain, family=family), tempfile.TemporaryDirectory() as tmp:
                    folder = self.family(tmp, family)
                    q = 3 if family in ("embedded", "minimal_fully_symmetric",
                                       "symmetric_embedded", "symmetric_equal_weights") else 2
                    job = search.Search(folder, domain, q, opts, Path(tmp))
                    with patch.object(job, "run") as run, patch.object(search, "domain_rule_files", return_value=[]):
                        job.solve()
                    call = run.call_args.args
                    self.assertEqual(call[0], script)
                    self.assertEqual(call[call.index("--degree")+1], q)
                    self.assertEqual(call[call.index("--domain")+1], domain)
                    self.assertEqual(call[call.index("--seed")+1], 17)
                    self.assertEqual(call[call.index("--seconds")+1], 20)
                    if family == "symmetric_equal_weights":
                        self.assertGreater(call[call.index("--min-n")+1], 0)
                        self.assertGreaterEqual(call[call.index("--max-n")+1], call[call.index("--min-n")+1])
                    elif family == "symmetric_embedded":
                        self.assertNotIn("--family", call)
                        self.assertNotIn("--target", call)
                    elif family == "embedded":
                        self.assertIn("--estimate", call)
                    else:
                        self.assertEqual(call[call.index("--family")+1], family)
                        self.assertGreater(call[call.index("--target")+1], 0)
                    if family == "interpolation":
                        self.assertEqual(call[call.index("--target")+1], search.size(domain, q))
                    if family in (search.PI, search.PI[:-2]+"NI"):
                        self.assertEqual([n for n,_,_ in search.iter_jobs([(domain, folder)], maximum=4)], [1,2,3,4])

    def test_automatic_gaussian_ni_uses_free_quality_reduction(self):
        import quality_reduction_search as reduction
        opts = SimpleNamespace(tries=2, seed=17, timeout=25, solver="auto")
        family = search.PI[:-2]+"NI"
        for domain in search.GAUSSIAN_DOMAINS:
            with self.subTest(domain=domain), tempfile.TemporaryDirectory() as tmp:
                # The default cross-family path is a canonical Atlas
                # dispatch; all writes are mocked and the work dir isolated.
                folder = search.family_directory(search.RULES, family)
                job = search.Search(folder, domain, 3, opts, Path(tmp))
                source = reduction.Source(Path(tmp)/"start.json", 3, 8, "PI")
                result = SimpleNamespace(path=Path(tmp)/"result.json", quality="NI")
                with patch.object(reduction, "best_source", return_value=source) as best, \
                        patch.object(reduction, "run_cell", return_value=[result]) as run, \
                        patch.object(search, "load_rule", return_value={"family":family}), \
                        patch.object(job, "consider") as consider, patch.object(job, "gaussian") as legacy:
                    job.solve()
                best.assert_called_once_with(domain, 3, "asym", search.RULES)
                self.assertEqual(run.call_args.args[:4], (domain, 3, "asym", source))
                consider.assert_called_once_with(result.path)
                legacy.assert_not_called()

    def test_symmetric_point_cap_respects_proven_incumbent(self):
        opts = SimpleNamespace(tries=2, seed=17, timeout=25, solver="auto")
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.family(tmp, "minimal_fully_symmetric")
            job = search.Search(folder, "space_gauss", 5, opts, Path(tmp))
            def incumbent():
                job.count = 15
                job.symmetric_cap = 14
            with patch.object(job, "compatible_symmetric_incumbent", side_effect=incumbent), \
                    patch.object(job, "run") as run, \
                    patch.object(search, "domain_rule_files", return_value=[]):
                job.solve()
            call = run.call_args.args
            self.assertLessEqual(call[call.index("--target")+1], 14)
            job = search.Search(folder, "space_gauss", 3, opts, Path(tmp))
            def rank_incumbent():
                job.count = 6
            with patch.object(job, "compatible_symmetric_incumbent", side_effect=rank_incumbent), \
                    patch.object(job, "run") as run:
                job.solve()
            run.assert_not_called()

    def test_global_wrapper_dry_run_excludes_inapplicable_families(self):
        run = subprocess.run([sys.executable, str(ROOT / "rules/atlas/search.py"),
                              "--domain", "plane_gauss", "--degree", "2", "--dry-run"],
                             cwd=ROOT, capture_output=True, text=True, timeout=20)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertNotIn("minimal_fully_symmetric/", run.stdout)
        self.assertNotIn("boundary_collocated/", run.stdout)
        self.assertNotIn("theoretical_weights/", run.stdout)
        self.assertNotIn("_PO/", run.stdout)
        self.assertNotIn("_NO/", run.stdout)
        # The exact-degree interpolation job remains meaningful even when
        # higher-degree formulas also integrate quadratics.
        if not search.degree_present(search.family_directory(search.RULES, "interpolation"), "plane_gauss", 2):
            self.assertIn("interpolation/plane_gauss degree=2", run.stdout)

    def test_real_native_family_wrappers(self):
        cases = ((search.PI, "plane_gauss", 2),
                 (search.PI[:-2]+"NI", "space_gauss", 1),
                 ("equal_weights", "hyperspace_gauss", 2),
                 ("minimal_fully_symmetric", "space_gauss", 3),
                 ("interpolation", "plane_gauss", 1),
                 ("embedded", "plane_gauss", 3))
        for family, domain, degree in cases:
            with self.subTest(family=family, domain=domain), tempfile.TemporaryDirectory() as tmp:
                folder = self.family(tmp, family)
                # Exercise native cold fits rather than a literature copy.
                # The embedded solver also scans its own repository; isolate
                # that stock so future newly-certified pairs cannot turn this
                # regression into a legitimate no-improvement result.
                solver_code = search.CODE
                if family == "embedded":
                    solver_code = Path(tmp) / "code"
                    solver_code.mkdir()
                    (Path(tmp) / "rules").mkdir()
                    (solver_code / "embedded_search.py").write_text(
                        "from pathlib import Path\nimport sys\n"
                        f"sys.path.insert(0, {str(search.CODE)!r})\n"
                        "import embedded_search as solver\n"
                        f"solver.ROOT = Path({str(tmp)!r})\nsolver.main()\n",
                        encoding="utf-8")
                with patch.object(search.Search, "compatible_symmetric_incumbent"), \
                        patch.object(search, "domain_rule_files", return_value=[]), \
                        patch.object(search, "CODE", solver_code):
                    self.assertEqual(search.main(folder, ["--domain",domain,"--degree",str(degree),
                                                         "--tries","3","--seed","42","--timeout","25","--solver","legacy"]), 0)
                row, = search.catalog(folder, domain)
                rule = load_rule(row.path)
                self.assertEqual(rule["degree"], degree)
                self.assertEqual(rule["family"], family)
                self.assertEqual(rule["reproduce"]["script"], "code/"+NATIVE[family])
                self.assertEqual(rule["quality"], "NI" if family.endswith("_NI") else "PI")


if __name__ == "__main__":
    unittest.main()
