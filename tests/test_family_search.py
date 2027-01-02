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
        if name == "polyquad_wv":
            # Historical name is reserved and never scheduled, but no live family remains.
            (folder/"family.json").write_text(json.dumps({"id":name,"role":"own","quality":"PI"}))
            (folder/"check.py").write_text("raise AssertionError('retired Polyquad checker must not run')\n")
        else:
            for filename in ("family.json", "check.py"):
                shutil.copyfile(search.family_directory(search.RULES,name)/filename, folder/filename)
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
                        shutil.copyfile(search.family_directory(search.RULES,family)/fn,folder/fn)
                    argv = ["--degree",str(degree),"--domain",domain,"--tries","2","--timeout","25"]
                    if domain=="disk": argv += ["--starter","rings"]
                    if domain=="ball": argv += ["--starter","product"]
                    # Exercise the actual numerical backend, not a compatible
                    # already-proven rule (tested separately).
                    with patch.object(search.Search, "compatible_symmetric_incumbent"):
                        self.assertEqual(search.main(folder,argv),0)
                    row,=search.catalog(folder,domain)
                    self.assertLessEqual(row.count,remaining)
                    d=search.load_rule(row.path)
                    self.assertIn("--family",d["reproduce"]["command"])
                    self.assertTrue(d["reproduce"]["script"].startswith("code/"))

    def test_ball_pi_large_degree_uses_proven_sibling_and_attempts_real_reduction(self):
        from prepare_pr_rules import exact_rule_core
        folder = self.family(search.PI)
        opts = SimpleNamespace(tries=1, seed=42, timeout=20, solver="auto")
        job = search.Search(folder, "ball", 23, opts, self.root)
        with patch.object(job, "run") as run:
            candidate = job.solve()
        self.assertIsNotNone(candidate)
        # New proved rules may improve the historical 623-node upper bound.
        self.assertLessEqual(job.count, 623)
        data = json.loads(candidate.read_text())
        self.assertEqual(job.count, data["points"])
        self.assertLess(job.start, job.count)
        source = search.ROOT/data["copied_from"]
        self.assertEqual(exact_rule_core(candidate.read_text()), exact_rule_core(source.read_text()))
        self.assertEqual(data["family"], search.PI)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], "ball_harmonic_search.py")
        self.assertEqual(run.call_args.args[run.call_args.args.index("--from-rule")+1], source)

    def test_prism_pi_uses_global_proven_incumbent_without_full_symmetry_requirement(self):
        from prepare_pr_rules import exact_rule_core
        folder=self.family(search.PI)
        opts=SimpleNamespace(tries=1,seed=42,timeout=20)
        for degree,count in ((17,299),(19,405)):
            with self.subTest(degree=degree):
                job=search.Search(folder,"prism",degree,opts,self.root)
                with patch.object(job,"run") as run:
                    candidate=job.solve()
                self.assertIsNotNone(candidate)
                self.assertLessEqual(job.count,count)
                data=json.loads(candidate.read_text())
                source=search.ROOT/data["copied_from"]
                self.assertEqual(exact_rule_core(candidate.read_text()),exact_rule_core(source.read_text()))
                self.assertEqual(data["family"],search.PI)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0],"prism_pi_warm.py")
                self.assertEqual(run.call_args.args[run.call_args.args.index("--from-rule")+1],source)

    def test_prism_pi_warm_accepts_nonfull_and_uses_neighbor_degrees_only_as_starts(self):
        folder=self.family(search.PI)
        opts=SimpleNamespace(tries=1,seed=42,timeout=20)
        job=search.Search(folder,"prism",2,opts,self.root)
        with patch.object(job,"run"):
            candidate=job.solve()
        self.assertEqual(job.count,4)
        self.assertNotEqual(json.loads(candidate.read_text())["symmetry"],"full")
        higher, = [r for r in search.catalog(search.RULES/"diallo_worku_2026","prism") if r.degree==17]
        job=search.Search(folder,"prism",16,opts,self.root)
        with patch.object(Path,"glob",return_value=[higher.path]),patch.object(job,"run") as run:
            self.assertIsNone(job.solve())
        self.assertEqual(job.symmetric_cap,higher.count-1)
        self.assertEqual(run.call_args.args[run.call_args.args.index("--from-rule")+1],higher.path)
        lower, = [r for r in search.catalog(search.RULES/"diallo_worku_2026","prism") if r.degree==15]
        job=search.Search(folder,"prism",17,opts,self.root)
        with patch.object(Path,"glob",return_value=[lower.path]),patch.object(job,"run") as run:
            self.assertFalse(job.prism_pi_warm())
        self.assertIsNone(job.best)
        self.assertEqual(run.call_args.args[run.call_args.args.index("--from-rule")+1],lower.path)

    def test_prism_proven_compatible_copy_and_warm_reduction(self):
        from prepare_pr_rules import exact_rule_core

        folder = self.family("minimal_fully_symmetric")
        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        for degree, count in ((13,146), (15,220), (17,299), (19,405)):
            with self.subTest(degree=degree):
                job = search.Search(folder, "prism", degree, opts, self.root)
                with patch.object(job, "run") as run:
                    candidate = job.solve()
                self.assertIsNotNone(candidate)
                self.assertLessEqual(job.count, count)
                raw = candidate.read_text(encoding="utf8")
                source = json.loads(raw)["copied_from"]
                original = (search.RULES.parent/source).read_text(encoding="utf8")
                self.assertEqual(exact_rule_core(raw), exact_rule_core(original))
                run.assert_called_once()
                args = run.call_args.args
                self.assertEqual(args[0], "prism_full_reduce.py")
                self.assertEqual(args[args.index("--from-rule")+1], candidate)
                self.assertLess(args[args.index("--time-limit")+1], opts.timeout)
                self.assertIn("--max-attempts", args)

    def test_best_symmetric_copies_full_sources_before_search(self):
        from prepare_pr_rules import exact_rule_core

        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        folder = self.family("minimal_fully_symmetric")
        for domain, degree, count, backend in (("sphere",9,38,"sphere_grid_search.py"),
                                                ("prism",11,97,"prism_full_reduce.py")):
            with self.subTest(domain=domain,degree=degree):
                job = search.Search(folder, domain, degree, opts, self.root)
                with patch.object(job, "run") as run:
                    candidate = job.solve()
                self.assertIsNotNone(candidate)
                self.assertLessEqual(job.count,count)
                raw = candidate.read_text(encoding="utf8")
                data = json.loads(raw)
                self.assertEqual(data["family"], "minimal_fully_symmetric")
                self.assertEqual(data["symmetry"], "full")
                self.assertEqual(exact_rule_core(raw), exact_rule_core((search.ROOT/data["copied_from"]).read_text(encoding="utf8")))
                self.assertEqual(run.call_args.args[0], backend)
                self.assertEqual(run.call_args.args[run.call_args.args.index("--from-rule")+1], candidate)

    def test_best_symmetric_entrypoint_retains_compatible_incumbent(self):
        folder = self.family("minimal_fully_symmetric")
        for domain,degree,count in (("sphere",9,38),("prism",11,97)):
            with self.subTest(domain=domain,degree=degree):
                rc = search.main(folder, ["--domain",domain,"--degree",str(degree),"--tries","1","--timeout","1"])
                self.assertEqual(rc,0)
                row, = search.catalog(folder,domain)
                self.assertLessEqual(row.count,count)
                check = search.runpy.run_path(str(folder/"check.py"))["check"]
                search.family_checks.check_file(folder,row.path,check)

    def test_compatible_higher_degree_caps_without_relabeling(self):
        folder = self.family("minimal_fully_symmetric")
        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        job = search.Search(folder, "prism", 12, opts, self.root)
        # Real proven q13/146 covers q12, whereas a hypothetical larger q12
        # candidate is redundant. Restrict the fixture's catalog deliberately.
        source, = [r for r in search.catalog(search.RULES/"diallo_worku_2026", "prism") if r.degree == 13]
        with patch.object(Path, "glob", return_value=[source.path]), patch.object(job, "run") as run:
            self.assertIsNone(job.solve())
        self.assertEqual(job.symmetric_cap, source.count-1)
        self.assertEqual(run.call_args.args[run.call_args.args.index("--from-rule")+1], source.path)
        self.assertFalse(list(self.root.glob("CA-*.json")))
        with patch.object(search.family_checks, "check_file") as check:
            job.consider(self.root/f"CA-W3-12-{source.count}-PI-MSYM.json")
        check.assert_not_called()

    def test_prism_timeout_publishes_exact_incumbent_in_isolated_entrypoint(self):
        # One-second solver budget, no production search or writes. The real
        # family entrypoint must keep the verified incumbent on timeout.
        folder = self.family("minimal_fully_symmetric")
        self.assertEqual(search.main(folder, ["--domain", "prism", "--degree", "13",
                                              "--tries", "1", "--timeout", "1"]), 0)
        row, = search.catalog(folder, "prism")
        self.assertLessEqual(row.count, 146)
        check = search.runpy.run_path(str(folder/"check.py"))["check"]
        search.family_checks.check_file(folder, row.path, check)

    def test_sphere_extends_a_lower_degree_in_the_same_family(self):
        folder = self.family("minimal_fully_symmetric")
        job = search.Search(folder, "sphere", 27, SimpleNamespace(seed=42, tries=1, timeout=30, solver="legacy"), self.root)
        path = folder/"sphere"/"lower.json"
        job.rows = [search.Entry(path, 25, 264, "PI")]
        with patch.object(job, "run") as run:
            job.symmetric()
        self.assertIn(path, run.call_args.args)

    def test_exact_full_symmetric_dimension(self):
        self.assertEqual(search.full_symmetric_equations("tetra", 4), 5)
        self.assertEqual(search.full_symmetric_equations("cube", 4), 4)
        self.assertEqual(search.full_symmetric_equations("tetra", 119), 13230)
        self.assertEqual(search.full_symmetric_equations("cube", 121), 7106)

    def test_high_symmetric_jobs_skip_dense_launches(self):
        folder = self.family("minimal_fully_symmetric")
        for domain, degree in (("tetra",119),("cube",121)):
            with self.subTest(domain=domain):
                opts = SimpleNamespace(seed=42, tries=4, timeout=180, solver="auto")
                job = search.Search(folder, domain, degree, opts, self.root)
                with patch("search_memory.available_ram_bytes", return_value=512*2**20), \
                        patch.object(job, "compatible_symmetric_incumbent") as incumbent, \
                        patch.object(job, "run") as run, patch("sys.stderr") as stderr:
                    self.assertIsNone(job.solve())
                incumbent.assert_called_once()
                run.assert_not_called()
                self.assertIn("exceeds budget", "".join(c.args[0] for c in stderr.write.call_args_list))

    def test_dense_guard_preserves_incumbent_and_explicit_budget(self):
        folder = self.family("minimal_fully_symmetric")
        opts = SimpleNamespace(seed=42, tries=1, timeout=180, solver="auto")
        job = search.Search(folder, "tetra", 119, opts, self.root)
        job.best = self.root/"incumbent.json"
        job.count = job.start
        with patch("search_memory.available_ram_bytes", return_value=512*2**20), \
                patch.object(job, "compatible_symmetric_incumbent"), patch.object(job, "run") as run:
            self.assertEqual(job.solve(), job.best)
        run.assert_not_called()
        opts.max_dense_elements = 200_000_000
        job = search.Search(folder, "tetra", 119, opts, self.root)
        job.timed_out = True
        with patch("search_memory.available_ram_bytes", return_value=16*2**30), \
                patch.object(job, "run") as run:
            job.symmetric()
        self.assertEqual(run.call_args.args[0], "moment_ladder.py")

    def test_default_dense_guard_uses_current_available_ram(self):
        folder = self.family("minimal_fully_symmetric")
        opts = SimpleNamespace(seed=42, tries=1, timeout=180, solver="auto")
        job = search.Search(folder, "tetra", 119, opts, self.root)
        job.timed_out = True
        with patch("search_memory.available_ram_bytes", return_value=16*2**30), \
                patch.object(job, "run") as run:
            job.symmetric()
        self.assertEqual(run.call_args.args[0], "moment_ladder.py")

    def test_tetra_timeout_stops_adjacent_retries(self):
        folder = self.family("minimal_fully_symmetric")
        options = SimpleNamespace(seed=42, tries=4, timeout=1)
        job = search.Search(folder, "tetra", 43, options, self.root)
        expired = search.subprocess.TimeoutExpired("moment_ladder.py", 1)
        with patch.object(search.subprocess, "run", side_effect=expired) as run:
            job.symmetric()
        self.assertEqual(run.call_count, 1)
        self.assertIn("moment_ladder.py", run.call_args.args[0][1])

    def test_solver_output_is_bounded_and_preserves_start_and_tail(self):
        message = "\n".join(f"fit {i} residual {1/(i+1):.3g}" for i in range(1000))
        result = search.solver_diagnostic(message.encode())
        self.assertIn("fit 0 residual", result)
        self.assertIn("fit 999 residual", result)
        self.assertIn("lines omitted", result)
        self.assertLessEqual(len(result), 8000)
        self.assertLessEqual(len(search.solver_diagnostic("x"*50000)), 8000)
        self.assertEqual(search.solver_diagnostic(None), "")

    def test_solver_timeout_reports_progress_for_unlisted_specialist(self):
        import io
        from contextlib import redirect_stdout, redirect_stderr
        folder = self.family("minimal_fully_symmetric")
        job = search.Search(folder, "disk", 15, SimpleNamespace(tries=1, timeout=1), self.root)
        expired = search.subprocess.TimeoutExpired("disk_theoretical_orbits.py", 1,
            output=b"N=80 best residual 2.8e-5\n", stderr=b"warning\n")
        out, err = io.StringIO(), io.StringIO()
        with patch.object(search.subprocess, "run", side_effect=expired) as run, redirect_stdout(out), redirect_stderr(err):
            job.run("disk_theoretical_orbits.py")
        self.assertTrue(job.timed_out)
        self.assertIn("N=80 best residual 2.8e-5", out.getvalue())
        self.assertIn("timed out", err.getvalue())
        self.assertIn("warning", err.getvalue())
        self.assertEqual(run.call_args.kwargs["env"]["PYTHONUNBUFFERED"], "1")

    def test_solver_nonfit_reports_progress_for_unlisted_specialist(self):
        import io
        from contextlib import redirect_stdout
        folder = self.family("minimal_fully_symmetric")
        job = search.Search(folder, "disk", 15, SimpleNamespace(tries=1, timeout=1), self.root)
        result = subprocess.CompletedProcess([], 0, stdout="N=80 best residual 2.8e-5", stderr="")
        out = io.StringIO()
        with patch.object(search.subprocess, "run", return_value=result), redirect_stdout(out):
            job.run("disk_theoretical_orbits.py")
        self.assertFalse(job.timed_out)
        self.assertIn("N=80 best residual 2.8e-5", out.getvalue())

    def test_elimination_can_save_before_hard_timeout(self):
        folder = self.family("minimal_fully_symmetric")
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

    def test_retired_symmetric_family_is_not_searched(self):
        self.assertNotIn("fully_symmetric", search.DOMAINS)
        self.assertFalse((search.RULES/"fully_symmetric").exists())
        self.assertIn("minimal_fully_symmetric", search.DOMAINS)

    def test_exactly_nonliterature(self):
        for fid, folder in search.family_directories(search.RULES):
            meta = folder / "family.json"
            expected = json.loads(meta.read_text())["role"] != "literature"
            self.assertEqual(fid in search.DOMAINS, expected, meta)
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

    def test_empirical_reference_guides_start_not_lower_bound(self):
        from efficiency_reference import reference
        from math import ceil
        for family, geometry, weights in [
            ("equal_weights",0,2), ("boundary_collocated",5,1),
            ("boundary_collocated_recursive",5,1),
        ]:
            with self.subTest(family=family):
                expected=ceil(reference("cube",21,geometry,weights)[0]-1e-10)
                start=search.estimate(family,"cube",21,[])
                self.assertEqual(start,expected)
                lower,_=search.admissible_lower_bound(family,"cube",21,"PI")
                self.assertLess(lower,start)
                self.assertIn(start-1,list(search.count_order(start,lower,start+2,2)))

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
        self.assertEqual(data["reproduce"]["script"], "rules/atlas/asym/equal_weights/search.py")
        self.assertTrue((ROOT/data["reproduce"]["script"]).is_file())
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
        self.assertCountEqual(visited, search.DOMAINS["equal_weights"])

    def test_interval_search_is_disabled_for_every_family(self):
        for family, domains in search.DOMAINS.items():
            self.assertNotIn("interval", domains)
            folder = self.family(family)
            with self.subTest(family=family), patch.object(search, "Search") as job:
                with self.assertRaises(SystemExit) as error:
                    search.main(folder, ["--gebiet", "interval", "--degree", "9"])
                self.assertEqual(error.exception.code, 2)
                with self.assertRaises(SystemExit):
                    search.main(None, ["--domain", "interval", "--degree", "9"])
                job.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Search is disabled"):
                search.Search(folder, "interval", 9, SimpleNamespace(), self.root)
            self.assertFalse((folder/"interval").exists())

    def test_disabled_families_do_not_schedule_or_publish(self):
        for family in search.DISABLED:
            folder = self.family(family)
            with self.subTest(family=family), patch.object(search, "Search") as job:
                self.assertEqual(search.main(folder, ["--degree", "9"]), 0)
                self.assertEqual(search.main(folder, ["--dry-run"]), 0)
                self.assertEqual(search.main(folder, []), 0)
                job.assert_not_called()
        with patch.object(search, "RULES", self.root), patch.object(search, "Search") as job:
            self.assertEqual(search.main(None, ["--max-degree", "11"]), 0)
            self.assertEqual(search.main(None, []), 0)
            job.assert_not_called()
        self.assertFalse(list(self.root.rglob("CA-*.json")))

    def test_gauss_search_does_not_store_product_rules(self):
        folder = self.family("gauss_legendre")
        with patch.object(search, "Search") as job:
            self.assertEqual(search.main(folder, []), 0)
            self.assertEqual(search.main(folder, ["--degree", "9"]), 0)
            job.assert_not_called()
        self.assertFalse(list(folder.rglob("CA-*.json")))

    def test_continuous_rounds_revisit_gaps_fairly_and_probe_higher(self):
        from itertools import islice
        a, b = self.family("equal_weights"), self.family(search.PI)
        series = [("triangle", b), ("square", b), ("triangle", a)]
        existing = {("square", b): {1, 3}, ("triangle", a): {1, 7},
                    ("triangle", b): {5}}
        def rows(folder, domain):
            return [search.Entry(Path("stored"), n, 1, "PI")
                    for n in existing[domain, folder]]
        with patch.object(search, "catalog", side_effect=rows):
            actual = list(islice(search.iter_jobs(series, continuous=True), 60))
        self.assertEqual([n for n, _, _ in actual[:3]], [1, 3, 3])
        self.assertEqual({(dom, folder) for _, dom, folder in actual}, set(series))
        self.assertGreater(max(n for n, _, _ in actual), 11)
        self.assertLessEqual(max(n for n, _, _ in actual), 15)
        self.assertLess(len(set(actual)), len(actual))
        self.assertTrue(all(n not in existing[dom, folder] for n, dom, folder in actual))

    def test_continuous_prefers_small_new_domain_gaps_to_ball_33(self):
        from itertools import islice
        a, b = self.family("equal_weights"), self.family(search.PI)
        series = [("ball", a), ("cone", b), ("shell", a), ("torus", a)]
        existing = {("ball", a): set(range(1, 33, 2)), ("cone", b): set(),
                    ("shell", a): {1, 3, 5, 7}, ("torus", a): {1, 3, 5, 7, 9, 11}}
        def rows(folder, domain):
            return [search.Entry(Path("stored"), n, 1, "PI")
                    for n in existing[domain, folder]]
        with patch.object(search, "catalog", side_effect=rows):
            actual = list(islice(search.iter_jobs(series, continuous=True), 120))
        self.assertEqual(actual[0], (1, "cone", b))
        first_ball = actual.index((33, "ball", a))
        for gap in ((3, "cone", b), (5, "cone", b), (9, "shell", a),
                    (11, "shell", a), (13, "torus", a)):
            self.assertLess(actual.index(gap), first_ball)
        # Repeatedly unsuccessful small gaps cannot prevent visiting ball 33.
        self.assertLess(first_ball, 100)
        self.assertGreater(actual.count((1, "cone", b)), 1)

    def test_continuous_replans_concurrent_frontier_and_blocks_impossible_jobs(self):
        folder = self.family(search.PI)
        have = {1, 3}
        blocked = set()
        def rows(*_):
            return [search.Entry(Path("stored"), n, 1, "PI") for n in have]
        with patch.object(search, "catalog", side_effect=rows):
            jobs = search.iter_jobs([("triangle", folder)], continuous=True, blocked=blocked)
            first = next(jobs)
            self.assertEqual(first[0], 5)
            blocked.add(first)
            self.assertEqual(next(jobs)[0], 7)
            have.update({7, 9, 11, 13, 15})
            remaining = [next(jobs) for _ in range(7)]
        self.assertEqual(remaining[0][0], 17)
        self.assertTrue(all(n not in have and (n, dom, f) not in blocked for n, dom, f in remaining))

    def test_continuous_respects_4d_collocated_backend_range(self):
        from itertools import islice
        folder = self.family("boundary_collocated")
        with patch.object(search, "catalog", return_value=[]):
            jobs = list(islice(search.iter_jobs([("pentatope", folder)], continuous=True), 30))
        self.assertEqual({n for n, _, _ in jobs}, set(range(1, 12, 2)))

    def test_continuous_interrupt_preserves_rules_and_skips_concurrent_grade(self):
        folder = self.family(search.PI)
        visited = []
        concurrent = next((search.family_directory(search.RULES,search.PI)/"triangle").glob("CA-T2-05-*.json"))
        def solve(job):
            visited.append(job.n)
            if job.n == 1:
                job.fitted(np.array([[1/3, 1/3]]), np.array([0.5]), "unit test")
                return job.best
            if job.n == 3:
                # The original snapshot did not include degree five.
                shutil.copyfile(concurrent, folder/"triangle"/concurrent.name)
            if len(visited) == 12:
                raise KeyboardInterrupt
            return None
        with patch.object(search.Search, "solve", solve):
            self.assertEqual(search.main(folder, ["--domain", "triangle", "--tries", "1"]), 130)
        self.assertEqual(visited[:2], [1, 3])
        self.assertNotIn(5, visited)
        self.assertLess(len(set(visited)), len(visited))
        self.assertGreater(max(visited), 11)
        saved, = (folder/"triangle").glob("CA-T2-01-*.json")
        self.assertEqual(search.load_rule(saved)["degree"], 1)
        self.assertEqual((folder/"triangle"/concurrent.name).read_bytes(), concurrent.read_bytes())

    def test_default_dry_run_is_finite_and_limits_remain_finite(self):
        folder = self.family("equal_weights")
        visited = []
        def job(_folder, _domain, degree, _options, _scratch):
            visited.append(degree)
            return SimpleNamespace(start=1, skip_reason=None)
        with patch.object(search, "Search", side_effect=job):
            self.assertEqual(search.main(folder, ["--domain", "triangle", "--dry-run"]), 0)
            self.assertEqual(visited, [1, 3, 5, 7, 9, 11])
            visited.clear()
            self.assertEqual(search.main(folder, ["--domain", "triangle", "--max-degree", "3", "--dry-run"]), 0)
            self.assertEqual(visited, [1, 3])
            visited.clear()
            self.assertEqual(search.main(folder, ["--domain", "triangle", "--degree", "4", "--dry-run"]), 0)
            self.assertEqual(visited, [4])

    def test_concurrent_publication_is_not_a_search_failure(self):
        folder = self.family(search.PI)
        def solve(job):
            job.fitted(np.array([[1/3, 1/3]]), np.array([0.5]), "unit test")
            return job.best
        def race(target, domain, degree, path):
            dest = target/domain
            dest.mkdir()
            shutil.copyfile(path, dest/path.name)
            raise FileExistsError("another worker published this degree")
        with patch.object(search.Search, "solve", solve), patch.object(search, "publish", side_effect=race):
            self.assertEqual(search.main(folder, ["--domain", "triangle", "--degree", "1"]), 0)
        self.assertEqual(len(list((folder/"triangle").glob("*.json"))), 1)

    def test_global_order_and_failure_isolation(self):
        for fid in ("equal_weights", "minimal_fully_symmetric"):
            folder = self.family(fid)
            target = self.root / search.ATLAS_FOLDERS[fid]
            target.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(target)
        # Even a supported, non-literature family outside Atlas is excluded.
        self.family(search.PI)
        self.family("gauss_legendre")
        (self.root/"literature").mkdir()
        (self.root/"literature/family.json").write_text('{"role":"literature"}')
        visited = []

        def record(job):
            visited.append((job.n, job.family))
            raise RuntimeError("solver failed")

        with patch.object(search, "RULES", self.root), patch.object(search.Search, "solve", record):
            self.assertEqual(search.main(None, ["--domain", "ball", "--max-degree", "3"]), 1)
        self.assertEqual(visited, [(n, f) for n in (1, 3) for f in ("equal_weights", "minimal_fully_symmetric")])

    def test_relocated_search_ignores_stale_flat_folders(self):
        from rule_paths import domain_rule_files, family_directories, domain_directory
        fixtures = []
        for fid in (search.PI, "theoretical_weights", "minimal_fully_symmetric"):
            folder = self.family(fid)
            target = self.root / search.ATLAS_FOLDERS[fid]
            target.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(target)
            stale = self.root / fid / "ball"
            stale.mkdir(parents=True)
            # Old local jobs can have left rule files without metadata.
            # Retain those exact bytes, without reading them as the new family.
            source, = search.family_directory(search.RULES, fid).glob("ball/CA-B3-01-*.json")
            old = stale / source.name
            old.write_bytes(source.read_bytes())
            fixtures.append((fid, target, old, old.read_bytes()))
        # Also cover a stale directory containing obsolete metadata.
        first, folder, _, _ = fixtures[0]
        shutil.copyfile(folder/"family.json", self.root/first/"family.json")
        with patch.object(search, "RULES", self.root), patch.object(search.family_checks, "RULES", self.root):
            self.assertEqual(dict(family_directories(self.root)), {fid:target for fid,target,_,_ in fixtures})
            self.assertEqual(domain_rule_files(self.root, "ball"), [])
            for fid, target, _, _ in fixtures:
                self.assertEqual(search.family_directory(self.root, fid), target)
                self.assertEqual(domain_directory(self.root, fid, "ball"), target/"ball")
            # Exercise the actual global degree-one search, including the
            # family checker and publication to the physical new paths.
            self.assertEqual(search.main(None, ["--domain", "ball", "--degree", "1",
                                               "--tries", "1", "--seed", "42"]), 0)
            for fid, target, old, data in fixtures:
                rows = search.catalog(target, "ball")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0].path.parent, target/"ball")
                self.assertEqual(search.load_rule(rows[0].path)["family"], fid)
                self.assertEqual(old.read_bytes(), data)
                self.assertNotIn(old, domain_rule_files(self.root, "ball"))
            # Existing canonical rules are now discovered; no duplicate search.
            with patch.object(search.Search, "solve", side_effect=AssertionError):
                self.assertEqual(search.main(None, ["--domain", "ball", "--degree", "1"]), 0)

    def test_atlas_search_entrypoint(self):
        script = search.RULES / "atlas" / "search.py"
        self.assertTrue(script.is_file())
        self.assertFalse((search.RULES / "search.py").exists())
        for cwd, invocation in ((ROOT, str(script.relative_to(ROOT))),
                                (script.parent, script.name)):
            result = subprocess.run([sys.executable, invocation, "--max-degree", "1", "--dry-run"],
                                    cwd=cwd, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("/interval ", result.stdout)
            self.assertNotIn("gauss_legendre/", result.stdout)

    def test_launch_from_every_search_folder(self):
        import contextlib
        import io
        import os
        import runpy

        scripts = sorted(search.RULES.rglob("search.py"))
        # Every wrapper is a small CLI adapter. Verify each from its own cwd
        # without paying to import the numerical stack repeatedly. A real
        # fresh-interpreter invocation is covered by test_atlas_search_entrypoint.
        for script in scripts:
            with self.subTest(script=script):
                previous = Path.cwd()
                try:
                    os.chdir(script.parent)
                    output = io.StringIO()
                    if (script.parent / "search.jsonl").is_file():
                        # Domain wrappers have an explicit bounded single-request interface,
                        # unlike the family/global scheduler. The real bounded search is
                        # exercised by test_domain_search and the search-request tests.
                        from rule_paths import path_identity, domain_directory
                        family, domain, name = path_identity(script.relative_to(search.ROOT).as_posix())
                        self.assertEqual(name, "search.py")
                        self.assertEqual(domain_directory(search.RULES, family, domain), script.parent)
                        argv = [str(script), "--help"]
                    else:
                        argv = [str(script), "--max-degree", "1", "--dry-run"]
                    with (patch.object(sys, "argv", argv),
                          patch.object(sys, "path", list(sys.path)),
                          contextlib.redirect_stdout(output),
                          self.assertRaises(SystemExit) as result):
                        runpy.run_path(str(script), run_name="__main__")
                    self.assertIn(result.exception.code, (None, 0))
                    self.assertNotIn("/interval ", output.getvalue())
                    self.assertNotIn("polyquad_wv/", output.getvalue())
                finally:
                    os.chdir(previous)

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

    def test_negative_reduction_dispatch_only_in_canonical_catalog(self):
        import quality_reduction_search as reduction
        family = search.PI[:-2]+"NI"
        official = search.family_directory(search.RULES, family)
        isolated = self.family(family)
        args = ["--domain", "tetra", "--degree", "3", "--dry-run"]
        with patch.object(reduction, "run_missing_family", return_value=0) as run:
            self.assertEqual(search.main(official, args), 0)
            domains, mode, quality, options = run.call_args.args
            self.assertEqual((domains, mode, quality), (["tetra"], "asym", "NI"))
            self.assertTrue(options.dry_run)
            run.reset_mock()
            self.assertEqual(search.main(isolated, args), 0)
            run.assert_not_called()

    def test_fresh_signed_default_seed_and_explicit_replay(self):
        folder = self.family(search.PI[:-2]+"NI")
        args = ["--domain", "tetra", "--degree", "3"]
        seen=[]
        def record(job):
            seen.append(job.args.seed)
        with patch.object(search.secrets,"randbits",side_effect=[1234,5678]) as fresh, patch.object(search.Search,"solve",record):
            search.main(folder,args)
            search.main(folder,args)
            search.main(folder,args+["--seed","1234"])
            search.main(folder,args+["--dry-run"])
        self.assertEqual(seen,[1234,5678,1234])
        self.assertEqual(fresh.call_count,2)
        ordinary=self.family("equal_weights")
        with patch.object(search.secrets,"randbits") as fresh, patch.object(search.Search,"solve",record):
            search.main(ordinary,["--domain","triangle","--degree","1"])
        fresh.assert_not_called()
        self.assertEqual(seen[-1],42)

    def test_continuous_seeds_are_fresh_and_explicit_replayable(self):
        folder = self.family("equal_weights")
        args = ["--domain", "triangle", "--tries", "1"]
        seen = []
        def record(job):
            seen.append((job.n, job.args.seed))
            if len(seen) == 12:
                raise KeyboardInterrupt
        with patch.object(search.secrets, "randbits", return_value=12345) as fresh, patch.object(search.Search, "solve", record):
            self.assertEqual(search.main(folder, args), 130)
            fresh.assert_called_once_with(31)
            original = list(seen)
            self.assertEqual([seed for _, seed in seen], list(range(12345, 12357)))
            self.assertLess(len({n for n, _ in seen}), len(seen))
            seen.clear()
            self.assertEqual(search.main(folder, args+["--seed", "12345"]), 130)
            self.assertEqual(seen, original)
            fresh.assert_called_once_with(31)
        self.assertFalse(list(folder.rglob("CA-*.json")))

    def test_signed_search_beats_positive_baseline(self):
        folder = self.family(search.PI[:-2]+"NI")
        options = ["--gebiet", "Tetrahedron", "--grad", "3", "--tries", "2", "--seed", "42"]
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

    def test_signed_ladder_continues_after_dense_rank_failure(self):
        folder = self.family(search.PI[:-2]+"NO")
        opts = SimpleNamespace(tries=2, seed=42, timeout=30, solver="legacy")
        job = search.Search(folder, "square", 3, opts, self.root)
        # Isolated count schedule: in production the undominated cap is
        # derived from actual PI/PO rules, not from this test.
        job.start, job.lower, job.upper = 4, 3, 5
        with patch.object(job, "run") as run, patch.object(
                job, "fit", side_effect=np.linalg.LinAlgError("rank")):
            job.free_search()
        counts = [c.args[c.args.index("--points")+1] for c in run.call_args_list]
        self.assertEqual(counts, [4, 3, 5])

    def test_signed_hard_timeout_does_not_repeat_adjacent_counts(self):
        folder = self.family(search.PI[:-2]+"NO")
        opts = SimpleNamespace(tries=4, seed=42, timeout=30, solver="legacy")
        job = search.Search(folder, "square", 9, opts, self.root)
        job.start, job.lower, job.upper = 20, 15, 24
        def expire(*args, **kwargs):
            job.timed_out = True
        with patch.object(job,"run",side_effect=expire) as run, \
                patch.object(job,"fit"), patch.object(job,"specialist") as specialist:
            job.free_search()
        run.assert_called_once()
        specialist.assert_not_called()
        self.assertIn("--time-limit",run.call_args.args)

    def test_signed_subprocess_uses_remaining_job_budget(self):
        folder = self.family(search.PI[:-2]+"NO")
        opts = SimpleNamespace(tries=1, seed=42, timeout=180, solver="legacy")
        job = search.Search(folder, "square", 9, opts, self.root)
        job.signed_deadline = search.time.monotonic() + 30
        with patch.object(search.subprocess,"run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = ""
            run.return_value.stderr = ""
            job.run("neg_weight_search.py","--domain","square","--degree",9,"--points",20)
        command = run.call_args.args[0]
        self.assertLess(float(command[command.index("--time-limit")+1]),30)
        self.assertLess(run.call_args.kwargs["timeout"],30)

    def test_boundary_search_does_not_fall_back_to_tensor(self):
        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        for family in search.BOUNDARY:
            folder = self.family(family)
            for domain in ("square", "cube"):
                with self.subTest(family=family, domain=domain):
                    job = search.Search(folder, domain, 5, opts, self.root)
                    with patch.object(job, "run") as run:
                        self.assertIsNone(job.solve())
                    run.assert_called_once()
                    args = run.call_args.args
                    self.assertEqual(args[0], "sbp_collocated.py")
                    self.assertIn("--eliminate", args)
                    self.assertNotIn("--tensor", args)

    def test_recursive_square_uses_exact_compact_sbp_incumbent(self):
        from prepare_pr_rules import exact_rule_core

        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        folder = self.family("boundary_collocated_recursive")
        for degree in (27, 29, 31):
            with self.subTest(degree=degree):
                source, = [
                    row for row in search.catalog(search.RULES/"atlas/sym/boundary_collocated", "square")
                    if row.degree == degree]
                raw = source.path.read_text(encoding="utf8")
                job = search.Search(folder, "square", degree, opts, self.root)
                with patch.object(job, "run") as run:
                    candidate = job.solve()
                self.assertIsNotNone(candidate)
                self.assertEqual(job.count, source.count)
                self.assertLess(job.count, ((degree+3)//2)**2)
                copied = candidate.read_text(encoding="utf8")
                self.assertEqual(exact_rule_core(copied), exact_rule_core(raw))
                self.assertEqual(source.path.read_text(encoding="utf8"), raw)
                data = json.loads(copied)
                self.assertEqual(data["copied_from"], "rules/" + source.path.relative_to(search.RULES).as_posix())
                self.assertEqual(data["status"], "proposed")
                original = json.loads(raw)
                for key in ("origin", "author", "reproduce"):
                    self.assertEqual(data[key], original[key])
                self.assertTrue(data["method"].endswith(original["method"]))
                run.assert_called_once()
                args = run.call_args.args
                self.assertIn("--compact-start", args)
                self.assertIn("--eliminate", args)
                self.assertNotIn("--tensor", args)
                self.assertLess(args[args.index("--start-points")+1], source.count)

    def test_recursive_cube_uses_compatible_exact_sbp_incumbent(self):
        from prepare_pr_rules import exact_rule_core

        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        folder = self.family("boundary_collocated_recursive")
        degree = 23
        source, = [row for row in search.catalog(search.RULES/"atlas/sym/boundary_collocated", "cube")
                   if row.degree == degree]
        job = search.Search(folder, "cube", degree, opts, self.root)
        with patch.object(job, "run") as run:
            candidate = job.solve()
        self.assertIsNotNone(candidate)
        self.assertEqual(job.count, source.count)
        self.assertLess(job.count, ((degree+3)//2)**3)
        copied = candidate.read_text(encoding="utf8")
        raw = source.path.read_text(encoding="utf8")
        self.assertEqual(exact_rule_core(copied), exact_rule_core(raw))
        self.assertEqual(json.loads(copied)["copied_from"], "rules/" + source.path.relative_to(search.RULES).as_posix())
        run.assert_called_once()
        self.assertIn("--compact-start", run.call_args.args)
        self.assertNotIn("--tensor", run.call_args.args)

    def test_higher_proven_sbr_rule_caps_redundant_candidates(self):
        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        folder = self.family("boundary_collocated_recursive")
        # A genuine independently proven higher-degree SBR rule in an
        # isolated destination family sets the point cap, not an unproven one.
        higher, = [row for row in search.catalog(search.RULES/"atlas/sym/recursive_collocated", "square")
                   if row.degree == 25]
        dest = folder/"square"
        dest.mkdir()
        for path in (higher.path, higher.path.with_suffix(".proof")):
            shutil.copyfile(path, dest/path.name)
        job = search.Search(folder, "square", 23, opts, self.root)
        self.assertEqual(job.recursive_boundary_cap(), higher.count-1)
        # A redundant hypothetical same-degree source at this count must be
        # skipped before reading/proving it; this does not claim existence.
        dominated = search.Entry(self.root/"unused.json", 23, higher.count, "PI")
        with patch.object(search, "catalog", return_value=[dominated]), patch.object(job, "run") as run:
            self.assertIsNone(job.solve())
        args = run.call_args_list[0].args
        self.assertLessEqual(args[args.index("--start-points")+1], higher.count-1)
        self.assertIn("--compact-start", args)
        with patch.object(search.family_checks, "check_file") as check:
            job.consider(self.root/f"CA-C2-23-{higher.count}-PI-SBR.json")
        check.assert_not_called()
        (dest/higher.path.with_suffix(".proof").name).unlink()
        self.assertIsNone(job.recursive_boundary_cap())

    def test_recursive_square_rejects_stale_sibling(self):
        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        job = search.Search(self.family("boundary_collocated_recursive"), "square", 27, opts, self.root)
        with patch("prepare_pr_rules.is_proven_and_ready", return_value=False), patch.object(job, "run") as run:
            self.assertIsNone(job.solve())
        self.assertEqual(run.call_count, 2)
        self.assertIn("--compact-start", run.call_args_list[0].args)
        for call in run.call_args_list:
            self.assertNotIn("--tensor", call.args)

    def test_recursive_cube_compact_route_without_tensor_fallback(self):
        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        job = search.Search(self.family("boundary_collocated_recursive"), "cube", 13, opts, self.root)
        with patch.object(job, "recursive_boundary_incumbent", return_value=None), patch.object(job, "run") as run:
            self.assertIsNone(job.solve())
        self.assertEqual(run.call_count, 2)
        first, second = [call.args for call in run.call_args_list]
        self.assertIn("--compact-start", first)
        self.assertEqual(first[first.index("--compact-seconds")+1], 15)
        self.assertNotIn("--compact-start", second)
        for args in (first, second):
            self.assertNotIn("--tensor", args)
            self.assertIn("--eliminate", args)
        # Do not immediately launch another long solve after timeout.
        def expire(*args):
            job.timed_out = True
        with patch.object(job, "recursive_boundary_incumbent", return_value=None), patch.object(job, "run", side_effect=expire) as run:
            self.assertIsNone(job.solve())
        run.assert_called_once()

    def test_signed_rank_lower_bound(self):
        opts = SimpleNamespace(tries=1, seed=42, timeout=20)
        for quality in ("NI", "NO", "PO"):
            folder = self.family(search.PI[:-2]+quality)
            for domain in ("square", "triangle"):
                for degree in (3, 5):
                    with self.subTest(quality=quality, domain=domain, degree=degree):
                        job = search.Search(folder, domain, degree, opts, self.root)
                        self.assertEqual(job.lower, {3: 4, 5: 7}[degree])
                        if quality == "NO":
                            self.assertLess(job.upper, job.lower)
                            with patch.object(job, "free_search") as free:
                                self.assertIsNone(job.solve())
                            free.assert_not_called()

    def test_low_degree_exact_rank_bounds(self):
        for quality in ("PI", "PO", "NI", "NO"):
            for domain, degree, minimum in (
                    ("square",3,4), ("square",5,7), ("cube",3,6),
                    ("cube",5,13), ("triangle",3,4), ("triangle",5,7),
                    ("triangle",7,12), ("square",7,12), ("cube",7,26),
                    ("tetra",3,5 if quality == "NI" else 6),
                    ("tetra",5,12), ("tetra",7,24)):
                with self.subTest(quality=quality, domain=domain, degree=degree):
                    self.assertEqual(search.admissible_lower_bound("foo",domain,degree,quality)[0], minimum)
        self.assertEqual(search.admissible_lower_bound("foo","pyramid",1,"PO")[0],2)
        self.assertEqual(search.admissible_lower_bound("minimal_fully_symmetric","sphere",1,"PI")[0],6)
        self.assertEqual(search.admissible_lower_bound("foo","square",4,"PO")[0],6)

    def test_triangle_moeller_all_degrees(self):
        from moeller_bound import structural_ranks
        for s in (1, 2, 3, 4, 5, 6, 9):
            ranks, _, size = structural_ranks("triangle", s)
            self.assertEqual(size, s+1)
            self.assertEqual(ranks[(0, 1)], 2*((s+1)//2))
        for quality in ("PI", "PO", "NI", "NO"):
            for family in (search.PI, "equal_weights", "minimal_fully_symmetric"):
                for degree, bound in ((5, 7), (7, 12), (9, 17), (11, 24),
                                      (13, 31), (19, 60), (51, 364), (101, 1351)):
                    with self.subTest(quality=quality, family=family, degree=degree):
                        low, reason = search.admissible_lower_bound(family, "triangle", degree, quality)
                        self.assertEqual(low, bound)
                        if degree >= 7 or quality in ("PI", "PO"):
                            self.assertIn("triangle Möller commutator rank", reason)
                        even, _ = search.admissible_lower_bound(family, "triangle", degree+1, quality)
                        self.assertGreaterEqual(even, search.size("triangle", (degree+1)//2))
        self.assertEqual(search.admissible_lower_bound("minimal_fully_symmetric", "triangle", 3, "PI")[0], 6)
        self.assertNotIn("triangle Möller", search.admissible_lower_bound(search.PI, "tetra", 9, "PI")[1])

    def test_circular_moeller_gap(self):
        for domain, kmax in (("disk", 20), ("plane_gauss", 25)):
            for quality in ("PI", "PO", "NI", "NO"):
                for family in (search.PI, "equal_weights", "minimal_fully_symmetric"):
                    for k in range(2, kmax+1):
                        degree = 4*k+1
                        low, reasons = search.admissible_lower_bound(family, domain, degree, quality)
                        self.assertEqual(low, k*(2*k+4)+2)
                        self.assertIn("Verlinden–Cools circular Möller gap", reasons)
                        self.assertGreaterEqual(search.admissible_lower_bound(family, domain, degree+1, quality)[0], low)
                    next_degree = 4*(kmax+1)+1
                    self.assertEqual(search.admissible_lower_bound(family, domain, next_degree, quality)[0], (kmax+1)*(2*(kmax+1)+4)+1)
                    self.assertEqual(search.admissible_lower_bound(family, domain, 5, quality)[0], 7)
        # Other radially symmetric dimensions and measures are not covered.
        for domain, degree in (("square", 9), ("ball", 9), ("space_gauss", 9), ("hyperball", 9), ("hyperspace_gauss", 9)):
            _, reasons = search.admissible_lower_bound(search.PI, domain, degree, "PI")
            self.assertNotIn("Verlinden–Cools circular Möller gap", reasons)

    def test_round_volume_parity_bounds(self):
        for quality in ("PI", "NI", "PO", "NO"):
            # Only interior shell rules exclude the origin.
            shell = 14 if quality in ("PI", "NI") else 13
            self.assertEqual(search.admissible_lower_bound(search.PI,"shell",5,quality)[0],shell)
            # The stronger Noskov–Schmid bound is only applied to PI.
            hyperball = 22 if quality == "PI" else 21
            self.assertEqual(search.admissible_lower_bound(search.PI,"hyperball",5,quality)[0],hyperball)
        self.assertEqual(search.admissible_lower_bound(search.PI,"shell",3,"PI")[0],6)
        self.assertEqual(search.admissible_lower_bound(search.PI,"hyperball",3,"PI")[0],8)

    def test_positive_sphere_global_bounds(self):
        for family in (search.PI, "equal_weights", "minimal_fully_symmetric"):
            for degree, minimum in ((2, 4), (3, 6), (4, 10), (5, 12),
                                    (6, 18), (7, 22), (8, 26), (9, 32),
                                    (11, 44), (51, 752)):
                with self.subTest(family=family, degree=degree):
                    expected = max(6, minimum) if family == "minimal_fully_symmetric" else minimum
                    self.assertEqual(search.admissible_lower_bound(family, "sphere", degree, "PI")[0], expected)
        for quality in ("NI", "NO", "PO"):
            # Signed/exterior rules have different hypotheses.
            self.assertEqual(search.admissible_lower_bound(search.PI, "sphere", 6, quality)[0],
                             16 + int(quality != "PO"))

    def test_no_tight_even_spherical_design_bound(self):
        for family in (search.PI, "equal_weights", "symmetric_equal_weights",
                       "theoretical_weights", "embedded", "minimal_fully_symmetric"):
            for domain, degree, minimum in (
                    ("sphere", 8, 26), ("sphere3", 6, 31), ("sphere3", 8, 56)):
                with self.subTest(family=family, domain=domain, degree=degree):
                    low, reason = search.admissible_lower_bound(family, domain, degree, "PI")
                    self.assertGreaterEqual(low, minimum)
                    self.assertIn("Bannai--Damerell", reason)
        # Tight 4-design exclusion is a separate theorem; this result
        # does not change hypotheses for low degrees or other domains.
        for domain in ("sphere", "sphere3"):
            _, reason = search.admissible_lower_bound(search.PI, domain, 4, "PI")
            self.assertNotIn("Bannai--Damerell", reason)
            for degree in (6, 8, 250):
                for quality in ("NI", "NO", "PO"):
                    low, reason = search.admissible_lower_bound(search.PI, domain, degree, quality)
                    self.assertEqual(low, search.size(domain, degree//2) + int(quality != "PO"))
                    self.assertNotIn("Bannai--Damerell", reason)
            # Even if the Yudin root computation fails (or its finite
            # certification budget is reached), the exact theorem remains.
            with patch("spherical_lower_bound.certified_bound",
                       side_effect=lambda n, d: search.size(domain, n//2)):
                low, _ = search.admissible_lower_bound(search.PI, domain, 1000, "PI")
                self.assertGreaterEqual(low, search.size(domain, 500)+1)
        for domain in ("disk", "ball", "hyperball", "torus"):
            _, reason = search.admissible_lower_bound(search.PI, domain, 8, "PI")
            self.assertNotIn("Bannai--Damerell", reason)

    def test_yudin_spherical_bound_scope(self):
        for family in (search.PI, "equal_weights", "symmetric_equal_weights",
                       "theoretical_weights", "embedded", "minimal_fully_symmetric"):
            for domain, degree, minimum in (
                    ("sphere", 19, 115), ("sphere", 101, 2863),
                    ("sphere3", 9, 71), ("sphere3", 11, 120),
                    ("sphere3", 13, 178), ("sphere3", 19, 485),
                    ("sphere3", 101, 56774)):
                with self.subTest(family=family, domain=domain, degree=degree):
                    low, reason = search.admissible_lower_bound(family, domain, degree, "PI")
                    self.assertGreaterEqual(low, minimum)
                    if domain == "sphere3" and degree == 11:
                        self.assertIn("Andreev", reason)
                    elif domain == "sphere3" or degree == 101:
                        self.assertIn("Yudin", reason)
        for domain in ("sphere", "sphere3"):
            for quality in ("NI", "NO", "PO"):
                for degree in (19, 101):
                    low, reason = search.admissible_lower_bound(search.PI, domain, degree, quality)
                    self.assertNotIn("Yudin", reason)
                    self.assertEqual(low, search.size(domain, degree//2) + int(quality != "PO"))
        for domain in ("disk", "ball", "hyperball", "torus"):
            _, reason = search.admissible_lower_bound(search.PI, domain, 19, "PI")
            self.assertNotIn("Yudin", reason)

    def test_s3_tight_odd_and_polynomial_bounds(self):
        from fractions import Fraction as Q
        from spherical_lower_bound import s3_polynomial_bound
        # Independent exact polynomial expansion, not a sampled positivity
        # test. Factors L have the displayed nonnegative linear factors;
        # the remaining factor is the square of a real polynomial.
        cases = (
            (4, (12,8,-1,-1), ((4,-3),), Q(72,5), 15),
            (6, (6,4,-2,-1,0), ((4,-3),), Q(784,25), 32),
            (8, (60,40,-35,-20,2,1), ((4,-3),), Q(36864,635), 59),
            (9, (120,20,-80,-12,8,1), ((1,1),(4,-3)), Q(69312,961), 73),
            (10, (300,200,-250,-149,38,18,0), ((4,-3),), Q(1577536,16419), 97),
            (12, (1176,812,-1217,-787,279,168,-5,-4), ((29,-21),),
             Q(729432064,4927075), 149),
        )
        def multiply(a,b):
            c = [0]*(len(a)+len(b)-1)
            for i,ai in enumerate(a):
                for j,bj in enumerate(b):
                    c[i+j] += ai*bj
            return c
        # Monomial-basis U recurrence, independent of the existing
        # Andreev certificate which uses multiplication in the U basis.
        U = [[1], [0,2]]
        for k in range(2,16):
            u = [0]+[2*c for c in U[-1]]
            for j,c in enumerate(U[-2]):
                u[j] -= c
            U.append(u)
        for degree,poly,factors,ratio,bound in cases:
            with self.subTest(degree=degree):
                f = multiply(poly[::-1],poly[::-1])
                for a,b in factors:
                    self.assertGreaterEqual(a,abs(b))
                    f = multiply(f,(a,b))
                f1 = sum(f)
                rem = list(map(Q,f)); coeff = [Q(0)]*len(f)
                for j in range(len(f)-1,-1,-1):
                    coeff[j] = rem[j]/U[j][-1]
                    for k,c in enumerate(U[j]):
                        rem[k] -= coeff[j]*c
                self.assertTrue(all(c==0 for c in rem))
                self.assertGreater(coeff[0],0)
                self.assertEqual(coeff[degree+1:-1], [0,0])
                self.assertLess(coeff[-1],0)
                self.assertEqual(f1/coeff[0],ratio)
                self.assertEqual(sum((j+1)*c for j,c in enumerate(coeff)),f1)
                self.assertEqual((ratio.numerator+ratio.denominator-1)//ratio.denominator,bound)
                self.assertEqual(s3_polynomial_bound(degree),bound)
        self.assertEqual(s3_polynomial_bound(3),0)
        self.assertEqual(s3_polynomial_bound(1000),149)
        # Tight p=5 has m=10 lines; a Seidel eigenvalue of multiplicity
        # >=m-4 forces its conjugate to have the same multiplicity.
        self.assertGreater(2*(10-4),10)
        # Tight p=7 has m=20 lines, t²=0 or3/8 for other lines.
        self.assertEqual((Q(20,4)-1)/Q(3,8),Q(32,3))
        self.assertNotEqual(((Q(20,4)-1)/Q(3,8)).denominator,1)
        # The parity kernels follow directly from the S³ harmonic kernels.
        self.assertEqual([1+3*U[2][0],3*U[2][1],3*U[2][2]],[-2,0,12])
        self.assertEqual([4*U[3][0],2*U[1][1]+4*U[3][1],
                          4*U[3][2],4*U[3][3]],[0,-12,0,32])
        expected = ((4,15),(5,21),(6,32),(7,41),(8,59),
                    (9,73),(10,97),(11,120),(12,149),(13,178),(19,485))
        for family in (search.PI,"equal_weights","symmetric_equal_weights",
                       "theoretical_weights","embedded","minimal_fully_symmetric"):
            for degree,count in expected:
                self.assertGreaterEqual(search.admissible_lower_bound(family,"sphere3",degree,"PI")[0],count)
        for degree,count in expected:
            self.assertEqual(search.admissible_lower_bound(search.PI,"sphere3",degree,"PI")[0],count)
            for quality in ("NI","NO","PO"):
                low,why=search.admissible_lower_bound(search.PI,"sphere3",degree,quality)
                self.assertEqual(low,search.size("sphere3",degree//2)+int(quality!="PO"))
                self.assertNotIn("Boyvalenkov",why)
                self.assertNotIn("no tight positive S3",why)
        for dom in ("sphere","ball","hyperball","disk","torus","hyperspace_gauss"):
            _,why=search.admissible_lower_bound(search.PI,dom,9,"PI")
            self.assertNotIn("Boyvalenkov",why)
            self.assertNotIn("no tight positive S3",why)

    def test_andreev_s3_exact_certificate_and_scope(self):
        from fractions import Fraction as Q
        # Multiply the explicitly nonnegative factors in the Chebyshev U
        # basis, using t U_j=(U_{j+1}+U_{j-1})/2 and U_{-1}=0.
        def times_t(c):
            out = [Q(0)]*(len(c)+1)
            for i, a in enumerate(c):
                out[i+1] += a/2
                if i:
                    out[i-1] += a/2
            return out

        def multiply(c, factor):
            out = [Q(0)]*(len(c)+len(factor)-1)
            for a in factor:
                for j, b in enumerate(c):
                    out[j] += a*b
                c = times_t(c)
            return out

        factors = ([1, 1], [0, 0, 1], [-Q(1,4), 0, 1],
                   [-Q(1,4), 0, 1], [1, 0, -12, 0, 16],
                   [1, 0, -12, 0, 16], [Q(6,5), 0, -1])
        c = [Q(1)]
        for factor in factors:
            c = multiply(c, factor)
        self.assertEqual(len(c), 18)
        self.assertEqual(c[12:], [Q(0), -Q(11,2560), -Q(11,1280),
                                  -Q(1,160), -Q(1,256), -Q(1,512)])
        self.assertEqual(c[0], Q(3,64))
        f1 = sum((j+1)*a for j, a in enumerate(c))
        self.assertEqual(f1, Q(45,8))
        self.assertEqual(f1/c[0], 120)
        low, reason = search.admissible_lower_bound(search.PI, "sphere3", 11, "PI")
        self.assertEqual(low, 120)
        self.assertIn("Andreev", reason)
        self.assertGreaterEqual(search.admissible_lower_bound(search.PI, "sphere3", 12, "PI")[0], 140)
        self.assertNotIn("Andreev", search.admissible_lower_bound(search.PI, "sphere3", 10, "PI")[1])
        for quality in ("NI", "NO", "PO"):
            self.assertNotIn("Andreev", search.admissible_lower_bound(search.PI, "sphere3", 11, quality)[1])
        for domain in ("sphere", "ball", "hyperball", "disk"):
            self.assertNotIn("Andreev", search.admissible_lower_bound(search.PI, domain, 11, "PI")[1])

    def test_yudin_certified_arithmetic_and_fallback(self):
        import spherical_lower_bound as bound
        from flint import fmpq
        # Exact root for degree 2 is 1/sqrt(ambient+2).
        for ambient in (3, 4):
            a = bound._root_lower(2, ambient, fmpq)
            self.assertIsNotNone(a)
            self.assertLessEqual(a*a*(ambient+2), 1)
        self.assertEqual(bound.certified_bound(0, 3), 1)
        self.assertEqual(bound.certified_bound(1, 4), 2)
        self.assertEqual(bound.certified_bound(51, 3), 752)
        self.assertEqual(bound.certified_bound(101, 4), 56774)
        self.assertGreaterEqual(bound.certified_bound(201, 4), bound.certified_bound(200, 4))
        # Rational cap values test exact integer transitions independently
        # of floating candidate roots. Synthetic brackets exercise rounding,
        # not claims about the true root for the degree below.
        for endpoint, expected in ((fmpq(3, 5), 5),
                                   (fmpq(3, 5)-fmpq(1, 10**12), 5),
                                   (fmpq(3, 5)+fmpq(1, 10**12), 6)):
            bound._yudin.cache_clear()
            with patch.object(bound, "_root_lower", return_value=endpoint):
                self.assertEqual(bound.certified_bound(2, 3), expected)
        bound._yudin.cache_clear()
        with patch.object(bound, "_root_lower", return_value=None):
            self.assertEqual(bound.certified_bound(51, 3), bound.dgs_bound(51, 3))
        bound._yudin.cache_clear()
        with patch.dict(sys.modules, {"flint": None}):
            self.assertEqual(bound.certified_bound(51, 3), bound.dgs_bound(51, 3))
        bound._yudin.cache_clear()

    def test_impossible_caps_skip_without_solver_failure(self):
        opts = SimpleNamespace(tries=4, seed=42, timeout=30)
        for q in ("NO","PO"):
            folder = self.family(search.PI[:-2]+q)
            for dom, degree, cap in (("cube",3,5),("square",3,3),("square",5,6),("triangle",3,3)):
                # Synthetic catalog cap deliberately independent of current main.
                baseline=self.root/"baseline"/dom
                baseline.mkdir(parents=True,exist_ok=True)
                name=f"CA-{search.atlas.SYM[dom]}-{degree:02}-{cap+1}-PI-TEST.json"
                (baseline/name).touch()
                with patch.object(search,"RULES",self.root):
                    job=search.Search(folder,dom,degree,opts,self.root)
                    self.assertEqual(job.upper,cap)
                    self.assertGreater(job.lower,cap)
                    with patch.object(job,"free_search") as fit:
                        self.assertIsNone(job.solve())
                    fit.assert_not_called()
                    with patch.object(search.Search,"free_search") as fit:
                        self.assertEqual(search.main(folder,["--domain",dom,"--degree",str(degree)]),0)
                    fit.assert_not_called()

    def test_point_count_cannot_match_requested_degree_in_cap(self):
        opts=SimpleNamespace(tries=4,seed=42,timeout=30)
        baseline=self.root/"baseline"/"triangle"
        baseline.mkdir(parents=True)
        for filename in ("CA-T2-09-19-PI-TEST.json", "CA-C2-19-20-PI-TEST.json",
                         "CA-T2-19-90-PI-TEST.json", "CA-T2-19-85-PO-TEST.json"):
            (baseline/filename).touch()
        folders={q:self.family(search.PI[:-2]+q) for q in ("PO","NI","NO")}
        with patch.object(search,"RULES",self.root), patch.object(search,"estimate",return_value=100):
            for quality, cap in (("PO",89),("NI",104),("NO",84)):
                job=search.Search(folders[quality],"triangle",19,opts,self.root)
                self.assertEqual(job.upper,cap)
                self.assertIsNone(job.skip_reason)
            # If no matching-degree baseline exists, only the search budget
            # limits the attempted counts, not a different degree's count.
            (baseline/"CA-T2-19-90-PI-TEST.json").unlink()
            (baseline/"CA-T2-19-85-PO-TEST.json").unlink()
            job=search.Search(self.root/(search.PI[:-2]+"NO"),"triangle",19,opts,self.root)
            self.assertEqual(job.upper,104)
            self.assertIsNone(job.skip_reason)

    def test_ni_pinned_negative_continuation(self):
        # Four interior tensor Gauss nodes integrate every cubic exactly.
        a = 1/np.sqrt(3.)
        x = np.array([[-a,-a],[-a,a],[a,-a],[a,a]])
        w = np.ones(4)
        starts = list(search.negative_addition_starts("square",x,w,5,np.random.default_rng(42),tries=1))
        self.assertEqual(len(starts),1)
        self.assertEqual(len(starts[0][1]),5)
        self.assertLess(starts[0][1].min(),-1e-4)
        result = gap_search.search("square",3,"MPC",[5],42,1,None,starts=starts,quality="NI",pin_negative=True)
        self.assertIsNotNone(result)
        xx,ww=result
        self.assertAlmostEqual(ww.min(),starts[0][1].min(),places=12)
        self.assertLess(search.atlas.moment_residual("square",3,xx,ww),3e-14)
        self.assertEqual(search.atlas.quality(ww.min(),search.atlas.margin("square",xx)),"NI")
        np.testing.assert_array_equal(w,np.ones(4))

    def test_sphere_higher_proven_rule_is_dominance_cap(self):
        folder=self.family("minimal_fully_symmetric")
        target=folder/"sphere"
        target.mkdir()
        source=search.RULES/"atlas/sym/PI"/"sphere"/"CA-S2-03-6-PI-MSYM.json"
        shutil.copyfile(source,target/source.name)
        shutil.copyfile(source.with_suffix(".proof"),(target/source.name).with_suffix(".proof"))
        opts=SimpleNamespace(tries=1,seed=42,timeout=30)
        job=search.Search(folder,"sphere",1,opts,self.root)
        self.assertEqual(job.lower,6)
        self.assertEqual(job.upper,5)
        self.assertIsNotNone(job.skip_reason)
        self.assertIn(source.name,job.skip_reason)
        with patch.object(search.Search,"symmetric") as fit:
            self.assertEqual(search.main(folder,["--domain","sphere","--degree","1"]),0)
        fit.assert_not_called()
        # A stale/missing proof cannot block search.
        (target/source.name).with_suffix(".proof").unlink()
        job=search.Search(folder,"sphere",1,opts,self.root)
        self.assertIsNone(job.dominance_cap)
        self.assertIsNone(job.skip_reason)
        self.assertGreaterEqual(job.start,6)

    def test_sphere_fixed_weight_uses_eligible_sibling(self):
        folder = self.family("theoretical_weights")
        opts = SimpleNamespace(tries=1, seed=42, timeout=30, solver="auto", starter="auto")
        job = search.Search(folder, "sphere", 12, opts, self.root)
        source = self.root/"equal_weights"/"sphere"/"source.json"
        sibling = [search.Entry(source, 12, 84, "PI")]
        with patch.object(search, "catalog", return_value=sibling), patch.object(job, "run") as run:
            self.assertTrue(job.improved())
        first = run.call_args_list[0].args
        self.assertEqual(first[first.index("--from-rule")+1], source)
        self.assertNotIn("--from-rule", run.call_args_list[1].args)

    def test_polyquad_search_disabled_even_with_binary(self):
        self.assertFalse((search.RULES/"polyquad_wv").exists())
        folder = self.family("polyquad_wv")
        # A supplied binary must not override the retired backend policy.
        with patch.dict("os.environ", {"POLYQUAD_WV_BINARY": "/does/not/run"}), \
             patch.object(search.subprocess, "run") as run:
            self.assertEqual(search.main(folder, ["--degree", "1"]), 0)
            with self.assertRaises(SystemExit):
                search.main(folder, ["--domain", "triangle", "--degree", "1"])
            with patch.object(search, "RULES", self.root):
                self.assertEqual(search.main(None, ["--domain", "triangle", "--degree", "1"]), 0)
            with self.assertRaisesRegex(ValueError, "Search is disabled"):
                search.Search(folder, "triangle", 1, SimpleNamespace(), self.root)
            run.assert_not_called()
        self.assertFalse(list(folder.rglob("CA-*.json")))

    def test_no_search_on_admissible_isolated_baseline(self):
        # The real atlas has a better PI4, so a square degree-3 NO5 must
        # NOT be published there. Test the actual signed solver in a catalog
        # containing only the existing, valid PI6 baseline instead.
        folder = self.family(search.PI[:-2]+"NO")
        baseline = self.family("theoretical_weights")
        target = baseline/"square"
        target.mkdir()
        shutil.copyfile(ROOT/"rules/atlas/asym/theoretical_weights/square/CA-C2-03-6-PI-TW.json",
                        target/"CA-C2-03-6-PI-TW.json")
        with patch.object(search, "RULES", self.root):
            self.assertEqual(search.main(folder, ["--domain", "square", "--degree", "3",
                                                  "--tries", "2", "--timeout", "20", "--seed", "42"]), 0)
        row, = search.catalog(folder, "square")
        self.assertEqual((row.count, row.quality), (5, "NO"))
        data = search.load_rule(row.path)
        self.assertLess(min(data["weights"]), 0)

    def test_fixed_equal_ball_dispatch(self):
        for family in ("equal_weights",):
            folder = self.family(family)
            job = search.Search(folder, "ball", 15, SimpleNamespace(tries=4,seed=42,timeout=140,solver="auto"), self.root)
            with patch.object(job,"run") as run:
                self.assertTrue(job.improved())
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], "ball_equal_free_search.py")

    def test_theoretical_weight_specialist_dispatch(self):
        folder = self.family("theoretical_weights")
        for domain, script in (("disk", "fixed_weight_design_search.py"),
                               ("prism", "facet_theoretical_search.py"),
                               ("pyramid", "facet_theoretical_search.py")):
            with self.subTest(domain=domain):
                opts = SimpleNamespace(tries=2, seed=42, timeout=60, solver="auto", starter="auto")
                job = search.Search(folder, domain, 13, opts, self.root)
                with patch.object(job,"run") as run:
                    self.assertTrue(job.improved())
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], script)

    def test_full_positive_triangle_cubic_bound(self):
        n, why = search.admissible_lower_bound("minimal_fully_symmetric", "triangle", 3, "PI")
        self.assertEqual(n, 6)
        self.assertIn("S3", why)
        folder = self.family("minimal_fully_symmetric")
        job = search.Search(folder, "triangle", 3, SimpleNamespace(tries=4,seed=42,timeout=20), self.root)
        with patch.object(job, "run") as run:
            self.assertIsNone(job.solve())
        self.assertIsNotNone(job.skip_reason)
        run.assert_not_called()

    def test_family_wrappers_write_real_rules(self):
        import os
        from contextlib import ExitStack
        from importlib.util import find_spec

        cases = [
            ("boundary_collocated", "triangle", 4),
            ("equal_weights", "disk", 5),
            ("theoretical_weights", "disk", 5),
            ("minimal_fully_symmetric", "triangle", 4),
            ("minimal_fully_symmetric", "square", 5),
            (search.PI, "tetra", 3),
            (search.PI[:-2]+"PO", "triangle", 6),
            (search.PI[:-2]+"NI", "tetra", 3),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT/"tools"), env.get("PYTHONPATH", "")])
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

        def launch(job):
            import contextlib
            import io
            import runpy

            family, domain, degree, folder = job
            script = folder / "search.py"
            previous = Path.cwd()
            try:
                os.chdir(folder)
                output = io.StringIO()
                with (patch.object(sys, "argv", [str(script), "--domain", domain, "--degree", str(degree),
                                                 "--tries", "4", "--timeout", "20", "--seed", "42"]),
                      patch.object(sys, "path", list(sys.path)),
                      patch.dict(os.environ, env),
                      contextlib.redirect_stdout(output),
                      self.assertRaises(SystemExit) as result):
                    runpy.run_path(str(script), run_name="__main__")
                self.assertIn(result.exception.code, (None, 0), output.getvalue())
            finally:
                os.chdir(previous)

        with ExitStack() as stack:
            jobs = []
            for family, domain, degree in cases:
                if family in search.FIXED and find_spec("flint") is None:
                    continue
                tmp = stack.enter_context(tempfile.TemporaryDirectory())
                folder = Path(tmp)/"rules"/family
                folder.mkdir(parents=True)
                for name in ("family.json", "check.py", "search.py"):
                    shutil.copyfile(search.family_directory(ROOT/"rules",family)/name, folder/name)
                jobs.append((family, domain, degree, folder))

            # Keep each wrapper and actual solver invocation isolated in its
            # own temporary catalogue, but execute sequentially and reuse
            # the loaded Python test process for the tiny wrapper itself.
            for job in jobs:
                family, domain, degree, folder = job
                with self.subTest(family=family, domain=domain, degree=degree):
                    launch(job)
                    rows = search.catalog(folder, domain)
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0].degree, degree)
                    data = search.load_rule(rows[0].path)
                    self.assertEqual(data["family"], family)
                    check = search.runpy.run_path(str(folder/"check.py"))["check"]
                    search.family_checks.check_file(folder, rows[0].path, check)

    def test_compact_recursive_square_wrapper(self):
        import os

        # This known compact start converges to 24 nodes, strictly fewer
        # than the 5x5 LGL tensor product. Do not rely on an automatic
        # tensor fallback to make the real wrapper smoke test pass.
        family = "boundary_collocated_recursive"
        folder = self.root/"rules"/family
        folder.mkdir(parents=True)
        for name in ("family.json", "check.py", "search.py"):
            shutil.copyfile(search.family_directory(ROOT/"rules",family)/name, folder/name)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT/"tools"), env.get("PYTHONPATH", "")])
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        result = subprocess.run(
            [sys.executable, "search.py", "--domain", "square", "--degree", "7",
             "--seed", "0", "--tries", "12", "--timeout", "20"], cwd=folder, env=env,
            capture_output=True, text=True, timeout=100)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        row, = search.catalog(folder, "square")
        self.assertEqual(row.degree, 7)
        self.assertLess(row.count, 25)
        data = search.load_rule(row.path)
        self.assertEqual(data["family"], family)
        self.assertIn("fixed LGL edge nodes", data["method"])
        self.assertNotIn("tensor-product", data["method"])
        check = search.runpy.run_path(str(folder/"check.py"))["check"]
        search.family_checks.check_file(folder, row.path, check)

    def test_explicit_tensor_reproduction_still_works(self):
        # The standalone historical reproduction command remains available;
        # only automatic family searches are prohibited from using it.
        for domain, family, degree, count in (("square", "base", 7, 25),
                                               ("cube", "recursive", 5, 64)):
            with self.subTest(domain=domain, family=family):
                out = self.root/(domain+"-tensor")
                result = subprocess.run(
                    [sys.executable, str(ROOT/"code/sbp_collocated.py"), domain,
                     "--degree", str(degree), "--family", family, "--tensor", "--out", str(out)],
                    capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                path, = out.glob("CA-*.json")
                data = search.load_rule(path)
                self.assertEqual(len(data["weights"]), count)
                self.assertIn("tensor-product Gauss-Lobatto", data["method"])
                self.assertIn("--tensor", data["reproduce"]["command"])
                self.assertLess(search.atlas.moment_residual(domain, degree,
                                                            np.asarray(data["nodes"]),
                                                            np.asarray(data["weights"])), 1e-12)

    def test_formula_count_is_exact(self):
        for domain in ("square", "triangle"):
            self.assertEqual(search.estimate("gauss_legendre", domain, 5, []), 9)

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

