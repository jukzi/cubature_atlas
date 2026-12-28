"""Integration tests use isolated family folders and real numerical checks."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
import family_search as search
import gap_search


class SearchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def family(self, name):
        folder = self.root/name
        folder.mkdir()
        for filename in ("family.json", "check.py"):
            shutil.copyfile(search.RULES/name/filename, folder/filename)
        return folder

    def test_empty_series_does_not_import_foreign_starts(self):
        folder = self.family("minimal_fully_symmetric")
        with patch.object(search, "catalog", wraps=search.catalog) as catalog:
            opts = SimpleNamespace(tries=1, seed=42, timeout=30, solver="auto", starter="auto")
            job = search.Search(folder, "sphere", 3, opts, self.root)
            with patch.object(job, "run") as run:
                job.symmetric()
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], "sphere_grid_search.py")
                self.assertNotIn("--from-rule", run.call_args.args)
            search.estimate("minimal_pointcount_for_degree_n_NI", "sphere", 3, [])
            catalog.assert_called_once_with(folder, "sphere")

    def test_advanced_native_family_search_smoke(self):
        for family,domain,degree,remaining in (("minimal_fully_symmetric","disk",9,19),
                                                ("minimal_fully_symmetric","sphere",3,6),
                                                ("minimal_fully_symmetric","ball",3,6),
                                                ("equal_weights","sphere",3,6)):
            with self.subTest(family=family,domain=domain):
                with tempfile.TemporaryDirectory() as tmp:
                    folder = Path(tmp)/family
                    folder.mkdir()
                    for fn in ("family.json","check.py"):
                        shutil.copyfile(search.RULES/family/fn,folder/fn)
                    argv = ["--degree",str(degree),"--domain",domain,"--tries","2","--timeout","25"]
                    if domain=="disk": argv += ["--starter","rings"]
                    if domain=="ball": argv += ["--starter","product"]
                    self.assertEqual(search.main(folder,argv),0)
                    row,=search.catalog(folder,domain)
                    self.assertLessEqual(row.count,remaining)
                    d=search.load_rule(row.path)
                    self.assertIn("--family",d["reproduce"]["command"])
                    self.assertTrue(d["reproduce"]["script"].startswith("code/"))

    def test_sphere_extends_a_lower_degree_in_the_same_family(self):
        folder = self.family("fully_symmetric")
        job = search.Search(folder, "sphere", 27, SimpleNamespace(seed=42, tries=1, timeout=30, solver="legacy"), self.root)
        path = folder/"sphere"/"lower.json"
        job.rows = [search.Entry(path, 25, 264, "PI")]
        with patch.object(job, "run") as run:
            job.symmetric()
        self.assertIn(path, run.call_args.args)

    def test_tetra_timeout_stops_adjacent_retries(self):
        folder = self.family("fully_symmetric")
        options = SimpleNamespace(seed=42, tries=4, timeout=1)
        job = search.Search(folder, "tetra", 43, options, self.root)
        expired = search.subprocess.TimeoutExpired("moment_ladder.py", 1)
        with patch.object(search.subprocess, "run", side_effect=expired) as run:
            job.symmetric()
        self.assertEqual(run.call_count, 1)
        self.assertIn("moment_ladder.py", run.call_args.args[0][1])

    def test_elimination_can_save_before_hard_timeout(self):
        folder = self.family("fully_symmetric")
        options = SimpleNamespace(tries=1, timeout=180)
        job = search.Search(folder, "tetra", 33, options, self.root)
        with patch.object(search.subprocess, "run") as run:
            run.return_value.returncode = 0
            job.run("minimal_sym_elim.py", "start.json")
        command = run.call_args.args[0]
        self.assertEqual(float(command[command.index("--time-limit")+1]), 144)
        self.assertEqual(run.call_args.kwargs["timeout"], 180)

    def test_mapped_ball_orbits_preserve_axis_symmetry(self):
        import ball_symmetric_search as ball
        start = [ball.Orbit("axis", [0.7], 1/6)]
        result = ball.mapped_orbits(ball.System(3), start)
        x, w = ball.expand(result)
        self.assertEqual(len(w), 6)
        self.assertTrue(ball.valid(result, x, w, 3))

    def test_exactly_nonliterature(self):
        for meta in search.RULES.glob("*/family.json"):
            expected = json.loads(meta.read_text())["role"] != "literature"
            self.assertEqual(meta.parent.name in search.DOMAINS, expected, meta)
            self.assertEqual(meta.with_name("search.py").exists(), expected, meta)

    def test_odd_sweep_and_explicit_even(self):
        rows = [search.Entry(Path("sample"), n, n, "PI") for n in (1, 5, 13)]
        self.assertEqual(search.gaps(rows), [3, 7, 9, 11, 15])
        self.assertEqual(search.gaps(rows, maximum=6), [3])
        self.assertEqual(search.gaps(rows, degree=4), [4])
        self.assertEqual(search.gaps(rows, degree=5), [])

    def test_estimation_scales_local_data(self):
        rows = [search.Entry(Path("sample"), 3, 12, "PI")]
        self.assertEqual(search.estimate("equal_weights", "sphere", 7, rows), 48)
        self.assertEqual(search.estimate("equal_weights", "cube", 7, rows), 72)
        self.assertEqual(search.estimate("gauss_legendre", "square", 7, rows), 16)

    def test_ball_repulsion_and_pair_fit(self):
        import ball_central_search as ball
        initial, _ = ball.s3_start(9, 1, steps=0)
        spread, weights = ball.s3_start(9, 1, steps=20)
        self.assertFalse(np.allclose(initial, spread))
        self.assertAlmostEqual(weights.sum(), 0.5)
        x, w = next(ball.adaptive_pairs(9, 60, 2, 42))
        np.testing.assert_array_equal(x[:len(x)//2], -x[len(x)//2:])
        self.assertGreater(w.min(), 0)
        self.assertLess(search.atlas.moment_residual("ball", 9, x, w), 1e-12)

    def test_equal_weight_growth_uses_recent_like_parity(self):
        rows = [search.Entry(Path("sample"), n, count, "PI")
                for n, count in [(9, 118), (10, 215), (11, 275)]]
        self.assertEqual(search.estimate("equal_weights", "prism", 13, rows), 556)

    def test_equal_weight_collision_is_refitted(self):
        # A repeated origin solves the linear moments but is not a valid rule.
        start = (np.zeros((2, 3)), np.ones(2))
        x, w = gap_search.search("ball", 1, "EQW", [2], 42, 1, None, starts=[start])
        self.assertGreater(np.linalg.norm(x[0]-x[1]), 1e-5)
        self.assertEqual(w[0], w[1])
        self.assertLess(search.atlas.moment_residual("ball", 1, x, w), 3e-14)

    def test_facet_expansion_and_final_single_deletion(self):
        folder = self.family("equal_weights")
        options = SimpleNamespace(tries=2, seed=42)
        job = search.Search(folder, "prism", 9, options, self.root)
        job.start = 120
        attempts = []

        def solver(script, domain, degree, tag, count, *args):
            attempts.append(count)
            if count >= 125:
                job.count = count
                job.best = self.root / str(count)

        with patch.object(job, "run", side_effect=solver):
            job.solve()
        self.assertEqual(attempts[:2], [120, 132])
        self.assertEqual(job.count, 125)
        self.assertEqual(attempts[-1], 124)

    def test_facet_merge_inverts_duffy_map(self):
        from facet_weight_search import reduced_angles, duffy
        nodes = np.array([[0.10, 0.2, 0.3], [0.12, 0.2, 0.3], [0.4, 0.3, 0.2]])
        for domain in ("prism", "pyramid"):
            angles = reduced_angles(domain, nodes, 2)
            points = duffy(domain, (1-np.cos(angles))/2)
            np.testing.assert_allclose(points, [nodes[:2].mean(axis=0), nodes[2]])

    def test_closest_merge_preserves_mass_and_first_moment(self):
        x = np.array([[0.], [0.01], [0.9]])
        w = np.array([0.3, 0.6, 0.1])
        y, v = next(search.deletion_starts(x, w))
        self.assertEqual(len(y), 2)
        self.assertAlmostEqual(v.sum(), w.sum())
        np.testing.assert_allclose(v@y, w@x)

    def test_write_once_and_skip(self):
        folder = self.family("equal_weights")
        args = ["--domain", "Triangle", "--degree", "1"]
        self.assertEqual(search.main(folder, args+["--dry-run"]), 0)
        self.assertFalse((folder/"triangle").exists())
        self.assertEqual(search.main(folder, args), 0)
        path, = (folder/"triangle").glob("*.json")
        self.assertEqual(path.name, "CA-T2-01-1-PI-EQW.json")
        data = json.loads(path.read_text())
        self.assertEqual(data["status"], "proposed")
        self.assertIn("--domain triangle", data["reproduce"]["command"])
        with patch.object(search.Search, "solve", side_effect=AssertionError):
            self.assertEqual(search.main(folder, args), 0)
        with self.assertRaises(FileExistsError):
            search.publish(folder, "triangle", 1, path)

    def test_rejection_does_not_publish(self):
        folder = self.family(search.PI)
        with patch.object(search.family_checks, "check_file", side_effect=ValueError("rejected")):
            self.assertEqual(search.main(folder, ["--domain", "triangle", "--degree", "1"]), 1)
        self.assertFalse((folder/"triangle").exists())

    def test_degree_only_visits_all_supported_domains(self):
        folder = self.family("equal_weights")
        visited = []
        def record(job):
            visited.append(job.dom)
        with patch.object(search.Search, "solve", record):
            search.main(folder, ["--grad", "3"])
        self.assertCountEqual(visited, search.ALL)

    def test_no_interval_jobs_or_explicit_interval_override(self):
        for domains in search.DOMAINS.values():
            self.assertNotIn("interval", domains)
        for folder in (None, self.family(search.PI)):
            with self.assertRaises(SystemExit) as error:
                search.main(folder, ["--gebiet", "interval"])
            self.assertEqual(error.exception.code, 2)
        with patch.object(search, "Search", side_effect=AssertionError):
            self.assertEqual(search.main(self.family("newton_cotes"), []), 0)

    def test_global_order_and_failure_isolation(self):
        self.family("equal_weights")
        self.family("fully_symmetric")
        self.family("gauss_legendre")
        (self.root/"literature").mkdir()
        (self.root/"literature/family.json").write_text('{"role":"literature"}')
        visited = []

        def record(job):
            visited.append((job.n, job.family))
            raise RuntimeError("solver failed")

        with patch.object(search, "RULES", self.root), patch.object(search.Search, "solve", record):
            self.assertEqual(search.main(None, ["--domain", "ball", "--max-degree", "3"]), 1)
        self.assertEqual(visited, [(n, f) for n in (1, 3) for f in ("equal_weights", "fully_symmetric")])

    def test_launch_from_every_search_folder(self):
        for script in search.RULES.rglob("search.py"):
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, "search.py", "--max-degree", "1", "--dry-run"],
                                        cwd=script.parent, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("/interval ", result.stdout)

    def test_high_tetra_uses_stored_faces_and_retries(self):
        opts = SimpleNamespace(tries=2, seed=42)
        job = search.Search(self.family("boundary_collocated"), "tetra", 19, opts, self.root)
        with patch.object(job, "run") as run:
            job.solve()
        self.assertEqual([c.args[c.args.index("--tetra-lattice")+1] for c in run.call_args_list],
                         [1.4, 1.6])
        self.assertIn("--eliminate", run.call_args.args)

    def test_actual_deletion_and_refit(self):
        folder = self.family(search.PI)
        args = ["--domain", "triangle", "--degree", "1", "--tries", "1"]
        with patch.object(search, "estimate", return_value=3):
            self.assertEqual(search.main(folder, args), 0)
        result, = search.catalog(folder, "triangle")
        self.assertEqual(result.count, 1)

    def test_signed_search_beats_positive_baseline(self):
        folder = self.family(search.PI[:-2]+"NI")
        options = ["--gebiet", "Tetrahedron", "--grad", "3", "--tries", "2"]
        self.assertEqual(search.main(folder, options), 0)
        record, = search.catalog(folder, "tetra")
        self.assertEqual((record.count, record.quality), (5, "NI"))
        self.assertLess(min(search.load_rule(record.path)["weights"]), 0)

    def test_recursive_boundary_search(self):
        folder = self.family("boundary_collocated_recursive")
        args = ["--domain", "triangle", "--degree", "3", "--tries", "2"]
        self.assertEqual(search.main(folder, args), 0)
        record, = search.catalog(folder, "triangle")
        rule = search.load_rule(record.path)
        self.assertEqual(rule["symmetry"], "full")
        self.assertEqual(rule["family"], folder.name)

    def test_formula_count_is_exact(self):
        for family, count in (("gauss_legendre", 3), ("gauss_lobatto", 4), ("clenshaw_curtis", 5)):
            self.assertEqual(search.estimate(family, "interval", 5, []), count)

    def test_moment_kernel_at_zero_coordinates(self):
        x = np.array([[0., 0.5], [0.7, 0.]])
        powers = np.stack([np.ones_like(x), x, x*x])
        e = np.array([[0, 0], [1, 1], [2, 0]])
        for kernel in (gap_search._fill_moments, gap_search.compiled_moments):
            if kernel is None:
                continue
            values = np.empty((3, 2))
            jac = np.empty((3, 2, 2))
            kernel(powers, e, np.ones(2), values, jac)
            np.testing.assert_allclose(values, [[1, 1], [0, 0], [0, 0.25]])
            np.testing.assert_allclose(jac[1], [[0.7, 0], [0, 0.5]])
            np.testing.assert_allclose(jac[2], [[0, 0], [1, 0]])
