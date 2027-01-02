"""Unit tests for dynamic degree handling in tools/build_atlas.py."""

import os
import sys
import unittest
import tempfile
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_atlas
import numpy as np


class BuildAtlasTests(unittest.TestCase):
    def test_round_moments_preserve_scalar_reference_and_order(self):
        import math
        for dom in ("disk", "sphere", "ball", "shell", "sphere3", "hyperball"):
            d = build_atlas.DIM[dom]
            for p in (0, 1, 8, 21):
                with self.subTest(domain=dom, degree=p):
                    exps = [()]
                    for _ in range(d):
                        exps = [t + (k,) for t in exps for k in range(p - sum(t) + 1)]
                    values = []
                    for t in exps:
                        if any(a % 2 for a in t):
                            v = 0.0
                        else:
                            k = sum(t)
                            num = sum(math.lgamma((a + 1) / 2) for a in t)
                            if dom == "disk":
                                v = math.exp(num - math.lgamma(k / 2 + 2))
                            else:
                                v = 2.0 * math.exp(num - math.lgamma((k + d) / 2))
                                if dom in ("ball", "hyperball"):
                                    v /= k + d
                                elif dom == "shell":
                                    v = v * (1 - build_atlas.SHELL_R**(k + 3)) / (k + 3)
                        values.append(v)
                    actual_exps, actual_values = build_atlas.monomials(dom, p)
                    np.testing.assert_array_equal(actual_exps, np.asarray(exps))
                    np.testing.assert_array_equal(actual_values.view("uint64"),
                                                  np.asarray(values).view("uint64"))

    def test_four_dimensional_densities(self):
        deviation = build_atlas.theoretical_weight_deviation
        box = np.array([[0., 0., 0., 0.], [0., 0., 0., .8]])
        self.assertLess(deviation("tesseract", box, np.array([5., 3.])), 1e-14)
        simplex = np.array([[.2, .2, .2, .2], [.2, .2, .2, .1]])
        self.assertLess(deviation("pentatope", simplex, np.sqrt([4., 3.])), 1e-14)
        points = np.eye(4)
        self.assertEqual(deviation("sphere3", points, np.ones(4)), 0)
        self.assertGreater(deviation("sphere3", points, np.arange(1., 5.)), 0)
        points = np.array([[0.6, 0., 0., 0.], [0., 0., 0., 0.8]])
        self.assertLess(deviation("hyperball", points, np.array([4., 3.])), 1e-14)

    def test_round_domain_densities_match_atlas_tooltips(self):
        deviation = build_atlas.theoretical_weight_deviation
        points = np.array([[1., 0., 0.], [0., -1., 0.]])
        self.assertEqual(deviation("sphere", points, np.ones(2)), 0)
        self.assertGreater(deviation("sphere", points, np.array([1., 2.])), 0)
        points = np.array([[0.6, 0., 0.], [0., 0., 0.8]])
        self.assertLess(deviation("ball", points, np.array([4., 3.])), 1e-14)
        self.assertGreater(deviation("ball", points, np.ones(2)), 1e-2)
        # disk: sqrt(1 - r^2); the former density r must be rejected
        points = np.array([[0.6, 0.], [0., 0.8]])
        self.assertLess(deviation("disk", points, np.array([4., 3.])), 1e-14)
        self.assertGreater(deviation("disk", points, np.array([3., 4.])), 1e-2)
        self.assertTrue(np.isinf(deviation("disk", np.array([[1., 0.]]), np.ones(1))))

    def test_max_degree_defaults_to_min_maxn(self):
        self.assertEqual(build_atlas.max_degree([]), build_atlas.MIN_MAXN)

    def test_max_degree_extends_for_rules_above_min_maxn(self):
        fams = [{"rules": [{"degree": 12}, {"degree": 51}]}]
        self.assertEqual(build_atlas.max_degree(fams), 51)

    def test_max_degree_extends_for_literature_counts(self):
        lc = {"cube": [{"k": "pk", "arr": [None] * 54 + [7000]}]}
        self.assertEqual(build_atlas.max_degree([], lc), 55)

    def test_stored_formula_degrees(self):
        fams = [{"id": "gauss_legendre", "rules": [{"domain": "square", "degree": 3}, {"domain": "square", "degree": 1}]},
                {"id": "newton_cotes", "rules": [{"domain": "interval", "degree": 5}]},
                {"id": "other", "rules": [{"domain": "cube", "degree": 7}]}]
        self.assertEqual(build_atlas.stored_formula_degrees(fams),
                         {"gauss": {"square": [1, 3]}, "lob": {}, "cc": {}, "nc": {"interval": [5]}})

    def test_id_regex_accepts_two_and_three_digit_degrees(self):
        self.assertIsNotNone(build_atlas.ID_RE.match("CA-C3-51-6303-PI-MPC"))
        self.assertIsNotNone(build_atlas.ID_RE.match("CA-C3-100-50000-PI-MPC"))
        self.assertIsNone(build_atlas.ID_RE.match("CA-C3-5-13-PI-MPC"))

    def test_site_reuses_english_payload_for_downloads(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "site_template").mkdir()
            (root / "site_template" / "index.html").write_text("<style>p{color:red}</style><script>var ATLAS=/*__ATLAS__*/null;</script>", encoding="utf8")
            texts = {lang: {} for lang in build_atlas.LANGS}
            calls = []
            def payload(*args, **kwargs):
                data = {"lang": args[4], "maxn": 123}
                calls.append(data)
                return data
            with patch.multiple(build_atlas, ROOT=str(root), SITE=str(root / "site")), \
                    patch.object(build_atlas, "load_newton_cotes", return_value="null"), \
                    patch.object(build_atlas, "precompute_derived"), \
                    patch.object(build_atlas, "pts_files", return_value={}), \
                    patch.object(build_atlas, "write_pts_files"), \
                    patch.object(build_atlas, "payload", side_effect=payload), \
                    patch.object(build_atlas, "page_html", return_value="page"), \
                    patch.object(build_atlas, "index_page", return_value="index"), \
                    patch.object(build_atlas, "write_data_downloads") as downloads, \
                    patch.object(build_atlas, "write_rule_zips"), \
                    patch.object(build_atlas, "write_404"), \
                    patch.object(build_atlas, "prune_blobs"):
                build_atlas.build_site([], texts, {}, {})
                self.assertEqual([data["lang"] for data in calls], list(build_atlas.LANGS))
                self.assertTrue((root / "site/assets/atlas.css").is_file())
                self.assertTrue((root / "site/assets/atlas.js").is_file())
                downloads.assert_called_once()
                self.assertIs(downloads.call_args.args[1], calls[0])
                calls.clear()
                downloads.reset_mock()
                build_atlas.build_site([], texts, {}, {}, preview=True)
                self.assertEqual([data["lang"] for data in calls], list(build_atlas.LANGS))
                self.assertFalse((root / "site/assets/atlas.css").exists())
                self.assertFalse((root / "site/assets/atlas.js").exists())
                downloads.assert_not_called()

    def test_domain_pts_and_lazy_payload(self):
        import json
        fams = [{
            "id": "test_pi", "tag": "T", "role": "pi", "tableOrder": 20,
            "name": {"en": "Test", "de": "Test"},
            "short": {"en": "T", "de": "T", "ru": "Т", "zh": "测试"},
            "rules": [{
                "id": "CA-C2-01-1-PI-MPC", "family": "test_pi", "domain": "square",
                "degree": 1, "points": 1, "_q": "PI",
                "nodes": [[0.0, 0.0]], "weights": [4.0],
            }],
        }]
        import gzip, tempfile, os
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["ATLAS_CACHE_DIR"] = tmp
            try:
                files = build_atlas.pts_files(fams)
                self.assertEqual(set(files), {"square~low"})
                digest, packed = files["square~low"]
                self.assertEqual(json.loads(gzip.decompress(packed)), {
                    "version": digest, "points": {"CA-C2-01-1-PI-MPC": [[0.0, 0.0, 4.0]]}})
                self.assertEqual(len(digest), 32)
                self.assertEqual(build_atlas.pts_files(fams), files)          # second run comes from the cache
                self.assertEqual(len(os.listdir(os.path.join(tmp, "blobs"))), 1)
                fams[0]["rules"].append(dict(fams[0]["rules"][0], id="CA-C2-31-300-PI-MPC", degree=31, points=300))
                high = build_atlas.pts_files(fams)
                self.assertEqual(set(high), {"square~low", "square~test_pi"})
                self.assertEqual(high["square~low"], files["square~low"])      # unchanged chunk keeps version and bytes
                # A second deployment changes only bytes and the query token, not the physical path.
                from urllib.parse import urlsplit
                from pathlib import Path
                site = Path(tmp) / "site"
                with patch.object(build_atlas, "SITE", site):
                    build_atlas.write_pts_files(high)
                    first_url = build_atlas.pts_file_url("square~low", digest)
                    fams[0]["rules"][0]["weights"] = [3.9]
                    changed = build_atlas.pts_files(fams)
                    second_digest, second_packed = changed["square~low"]
                    second_url = build_atlas.pts_file_url("square~low", second_digest)
                    self.assertNotEqual(second_digest, digest)
                    self.assertNotEqual(second_url, first_url)
                    self.assertEqual(urlsplit(first_url).path, urlsplit(second_url).path)
                    self.assertEqual(changed["square~test_pi"], high["square~test_pi"])
                    build_atlas.write_pts_files(changed)
                    self.assertEqual(set(p.name for p in (site / "data").iterdir()),
                                     {"pts-square-low.json.gz", "pts-square-test_pi.json.gz"})
                    written = (site / "data" / "pts-square-low.json.gz").read_bytes()
                    self.assertEqual(written, second_packed)
                    self.assertEqual(json.loads(gzip.decompress(written)), {
                        "version": second_digest, "points": {"CA-C2-01-1-PI-MPC": [[0.0, 0.0, 3.9]]}})
                    updated = build_atlas.payload(fams, {}, {}, {}, "de", include_pts=False,
                                                  pts_hashes={k: v[0] for k, v in changed.items()})
                    self.assertEqual(updated["ptsHash"]["square~low"], second_url)
                    fams[0]["rules"][0]["weights"] = [4.0]
            finally:
                del os.environ["ATLAS_CACHE_DIR"]
        hashes = {k: v[0] for k, v in high.items()}
        lazy = build_atlas.payload(fams, {}, {}, {}, "de", include_pts=False, pts_hashes=hashes)
        self.assertEqual(lazy["families"][0]["tableOrder"], 20)
        self.assertEqual(lazy["families"][0]["short"]["zh"], "测试")
        r_lazy = lazy["families"][0]["rules"]["square"][0]
        self.assertNotIn("pts", r_lazy)
        self.assertEqual(r_lazy["n"], 1)
        self.assertEqual(lazy["links"]["ptsBase"], "../data/")
        self.assertEqual(lazy["ptsHash"]["square~low"], "pts-square-low.json.gz?v=%s" % hashes["square~low"])
        full = build_atlas.payload(fams, {}, {}, {}, "en", include_pts=True)
        r_full = full["families"][0]["rules"]["square"][0]
        self.assertEqual(r_full["pts"], [[0.0, 0.0, 4.0]])
        self.assertNotIn("ptsBase", full["links"])
        self.assertNotIn("ptsHash", full)
        self.assertEqual(lazy["ptsHash"]["square~test_pi"], "pts-square-test_pi.json.gz?v=%s" % hashes["square~test_pi"])

    def test_point_pack_cache_survives_unrelated_build_edits(self):
        import gzip
        import json
        import tempfile
        from unittest.mock import patch

        rule = {"id": "CA-C2-01-1-PI-MPC", "domain": "square", "degree": 1,
                "nodes": [[0.0, 0.0]], "weights": [4.0], "_sha": "exact-input-hash"}
        families = [{"id": "test", "rules": [rule]}]

        class MetadataOnly(dict):
            def __missing__(self, key):
                raise AssertionError("Cache hit must not read node data: " + key)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ATLAS_CACHE_DIR": tmp}):
            with patch.object(build_atlas, "code_version", return_value="unrelated-v1"):
                before = build_atlas.pts_files(families)
            metadata = MetadataOnly({k: v for k, v in rule.items() if k not in ("nodes", "weights")})
            with patch.object(build_atlas, "code_version", return_value="unrelated-v2"):
                self.assertEqual(build_atlas.pts_files([{"id": "test", "rules": [metadata]}]), before)
            # Changing the actual serializer version must invalidate the URL
            # and bytes, even though the rule's exact hash is unaltered.
            with patch.object(build_atlas, "point_format_version", return_value="new-format"):
                changed = build_atlas.pts_files(families)["square~low"]
            self.assertNotEqual(changed[0], before["square~low"][0])
            self.assertEqual(json.loads(gzip.decompress(changed[1]))["points"],
                             json.loads(gzip.decompress(before["square~low"][1]))["points"])
            # New exact stored data gets a new version even across an
            # unchanged build version.
            rule["weights"] = [3.9]
            rule["_sha"] = "different-exact-input-hash"
            new = build_atlas.pts_files(families)["square~low"]
            self.assertNotEqual(new[0], before["square~low"][0])

    def test_rule_links_point_to_exact_github_revision(self):
        r = {"family": "test_pi", "domain": "square", "id": "CA-C2-01-1-PI-T"}
        with patch.dict(os.environ, {"GITHUB_SHA": "abc123"}):
            expected = build_atlas.REPO_URL + "/blob/abc123/rules/test_pi/square/CA-C2-01-1-PI-T.json"
            self.assertEqual(build_atlas.rule_url(r), expected)
            self.assertEqual(build_atlas.rule_url(r, "de"), expected)

    def test_blas_threads_forced_to_one(self):
        for var in build_atlas.BLAS_THREAD_VARS:
            self.assertEqual(os.environ.get(var), "1", f"{var} should be forced to 1")

    def test_site_metrics_come_from_matching_proof_without_recomputation(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rule.json")
            raw = json.dumps({"domain": "interval", "dimension": 1, "degree": 1, "quality": "PI",
                              "nodes": [[0, 2]]})
            with open(path, "w", encoding="utf8") as fh:
                fh.write(raw)
            proof = {"sha": build_atlas.content_sha(raw), "ok_stored": True, "ok_exist": True,
                     "stored": {"res_bound": 2e-15, "margin_exact": 1.0, "minw_exact": 2.0},
                     "exist": {"quality_proved": "PI", "dist": 0.0, "mode": "full"}}
            with open(os.path.splitext(path)[0] + ".proof", "w", encoding="utf8") as fh:
                json.dump(proof, fh)
            with patch.object(build_atlas, "moment_residual", side_effect=AssertionError("recomputed")), \
                 patch.object(build_atlas, "margin", side_effect=AssertionError("recomputed")):
                r, errs = build_atlas._load_and_check_rule(("f", "T", "PI", "interval", "rule.json", path, False))
                self.assertEqual(errs, [])
                build_atlas.attach_interval_proofs([{"rules": [r]}], for_site=True)
            self.assertEqual(r["_proof_res"], 2e-15)
            self.assertEqual(r["_margin"], 1.0)
            self.assertEqual(r["_minw"], 2.0)
            self.assertEqual(r["_q"], "PI")
            self.assertNotIn("_res", r)

    def test_symmetry_field_must_match_nodes(self):
        import json
        path = os.path.join(ROOT, "rules", "literature", "1d", "interval", "sym", "equal_weights_1874", "CA-C1-01-1-PI-EQW.json")
        with open(path, encoding="utf8") as fh:
            raw = fh.read()
        fam = build_atlas.load_json(os.path.join(ROOT, "rules", "atlas/asym/equal_weights", "family.json"))
        def errors(symmetry):
            r = build_atlas.unpack_rule(json.loads(raw))
            r["_path"] = path
            r["symmetry"] = symmetry
            return [e for e in build_atlas._check_rule_data(fam["id"], fam.get("tag"), fam.get("quality"), "interval", r,
                                                            os.path.basename(path)) if "symmetry" in e]
        self.assertEqual(errors("full"), [])
        self.assertEqual(len(errors("none")), 1)
        self.assertIn("set_symmetry.py", errors("none")[0])

    def test_fully_symmetric_requires_invariance_of_weighted_nodes(self):
        # This positive rule integrates linear functions but lacks full symmetry.
        for fam_id, tag in (("minimal_fully_symmetric", "MSYM"),):
            rid = f"CA-C2-01-2-PI-{tag}"
            rule = dict(id=rid, family=fam_id, domain="square", dimension=2,
                        degree=1, points=2, quality="PI", symmetry="mirror", status="proven",
                        nodes=[[-0.5, -0.5], [0.25, 0.25]], weights=[4/3, 8/3], _path=rid + ".json")
            errors = build_atlas._check_rule_data(fam_id, tag, "PI", "square",
                                                  rule, rid + ".json")
            self.assertEqual(len(errors), 1, errors)
            self.assertIn("requires full symmetry", errors[0])

    def test_boundary_collocated_requires_full_symmetry_and_boundary_node(self):
        # Strictly interior fully symmetric rule must be rejected by boundary_collocated.
        interior_rule = dict(
            id="CA-C2-01-1-PI-SBP", family="boundary_collocated", domain="square", dimension=2,
            degree=1, points=1, quality="PI", symmetry="full", status="proven",
            nodes=[[0.0, 0.0]], weights=[4.0], _path="CA-C2-01-1-PI-SBP.json",
        )
        errs_int = build_atlas._check_rule_data(
            "boundary_collocated", "SBP", "PI", "square", interior_rule, "CA-C2-01-1-PI-SBP.json"
        )
        self.assertEqual(len(errs_int), 1, errs_int)
        self.assertIn("domain boundary", errs_int[0])

        # Boundary rule lacking full symmetry must be rejected (in both full and numerical-only modes).
        asym_rule = dict(
            id="CA-C2-01-2-PI-SBP", family="boundary_collocated", domain="square", dimension=2,
            degree=1, points=2, quality="PI", symmetry="central", status="proven",
            nodes=[[-1.0, 0.0], [1.0, 0.0]], weights=[2.0, 2.0], _path="CA-C2-01-2-PI-SBP.json",
        )
        for req_proof in (True, False):
            errs_asym = build_atlas._check_rule_data(
                "boundary_collocated", "SBP", "PI", "square", asym_rule, "CA-C2-01-2-PI-SBP.json",
                require_proof=req_proof,
            )
            self.assertTrue(any("requires full symmetry" in e for e in errs_asym), errs_asym)

        # Fully symmetric rule with boundary nodes passes cleanly.
        valid_rule = dict(
            id="CA-C2-01-4-PI-SBP", family="boundary_collocated", domain="square", dimension=2,
            degree=1, points=4, quality="PI", symmetry="full", status="proven",
            nodes=[[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], weights=[1.0, 1.0, 1.0, 1.0],
            _path="CA-C2-01-4-PI-SBP.json",
        )
        self.assertEqual(
            build_atlas._check_rule_data(
                "boundary_collocated", "SBP", "PI", "square", valid_rule, "CA-C2-01-4-PI-SBP.json"
            ),
            [],
        )

    def test_symmetry_keys_of_the_domains(self):
        import atlas_symmetry
        rule = {"domain": "square", "nodes": [[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [0.2, 0.7], [-0.7, 0.2], [-0.2, -0.7], [0.7, -0.2]],
                "weights": [0.5] * 4 + [0.5] * 4}
        self.assertEqual(atlas_symmetry.rule_symmetry_key(dict(rule)), "chiral")
        self.assertEqual(atlas_symmetry.symmetry_display("square", "chiral"), ["chiral", 4, "C4"])
        self.assertEqual(atlas_symmetry.symmetry_display("cube", "full"), ["full", 48, "Oh"])
        tri = {"domain": "triangle", "nodes": [[1 / 3, 1 / 3]], "weights": [0.5]}
        self.assertEqual(atlas_symmetry.rule_symmetry_key(tri), "full")

    def test_proof_has_no_symmetry(self):
        import verify_rigorous
        path = os.path.join(ROOT, "rules", "literature", "1d", "interval", "sym", "equal_weights_1874", "CA-C1-01-1-PI-EQW.json")
        result = verify_rigorous.check_rule(path)
        self.assertNotIn("numerical_symmetry", result)

    def test_parallel_and_sequential_rule_checking_agree(self):
        from pathlib import Path
        import shutil

        # The parallel loader parses *all* files, even when only a few are
        # numerically checked. Keep a bounded, real on-disk fixture rather
        # than parsing the entire growing Atlas twice in a unit test.
        source = Path(build_atlas.RULES)
        cases = [
            ("gauss_legendre", "interval"),
            ("minimal_pointcount_for_degree_n_PI", "triangle"),
            ("minimal_pointcount_for_degree_n_PI", "tetra"),
            ("minimal_pointcount_for_degree_n_PI", "ball"),
            ("minimal_fully_symmetric", "disk"),
            ("minimal_fully_symmetric", "cube"),
        ]
        homes = dict(build_atlas.family_directories(source))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "rules"

            def copy(path):
                target = root / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                return target

            only, unchecked = set(), set()
            for family, domain in cases:
                copy(homes[family] / "family.json")
                candidates = sorted(
                    p for d, folder in build_atlas.domain_directories(source, family)
                    if d == domain for p in folder.glob("CA-*.json")
                    if p.with_suffix(".proof").is_file()
                )
                self.assertGreaterEqual(len(candidates), 2, (family, domain))
                # The first two proved rules have the lowest degrees.
                for i, p in enumerate(candidates[:2]):
                    target = copy(p)
                    copy(p.with_suffix(".proof"))
                    (only if i == 0 else unchecked).add(str(target.resolve()))

            def load(jobs):
                with patch.object(build_atlas, "RULES", str(root)):
                    build_atlas.errors.clear()
                    fams = build_atlas.load_families()
                    build_atlas.load_all_rules(fams, only=only, jobs=jobs)
                    self.assertEqual(build_atlas.errors, [])
                rules = [r for f in fams for r in f["rules"]]
                self.assertEqual(len(rules), len(only) + len(unchecked))
                self.assertEqual({r["_path"] for r in rules if "_res" in r}, only)
                self.assertEqual({r["_path"] for r in rules if "_res" not in r}, unchecked)
                return [(r["id"], r.get("_res"), r.get("_q")) for r in rules]

            # Six checked tasks deliberately exceed the spawn threshold (4);
            # both real sequential and ProcessPoolExecutor paths run.
            self.assertEqual(len(only), 6)
            with patch.object(build_atlas, "ProcessPoolExecutor", wraps=build_atlas.ProcessPoolExecutor) as pool:
                sequential = load(1)
                pool.assert_not_called()
                parallel = load(2)
                pool.assert_called_once()
                self.assertEqual(pool.call_args.kwargs["max_workers"], 2)
            self.assertEqual(sequential, parallel)

    def test_site_load_from_cache_gives_the_same_rules(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["ATLAS_CACHE_DIR"] = tmp
            try:
                runs = []
                for _ in range(2):
                    fams = [f for f in build_atlas.load_families() if f["id"] in ("taylor_2008", "wandzura_xiao_2003")]
                    build_atlas.errors.clear()
                    build_atlas.load_all_rules(fams, only=set(), jobs=1, changed_only=False)
                    runs.append(fams)
                self.assertEqual(build_atlas.errors, [])
                for a, b in zip(*runs):
                    self.assertEqual(len(a["rules"]), len(b["rules"]))
                    for ra, rb in zip(a["rules"], b["rules"]):
                        self.assertIsInstance(rb, build_atlas.LazyRule)
                        self.assertEqual(rb["nodes"], ra["nodes"])      # read from the file on demand
                        self.assertEqual(rb["weights"], ra["weights"])
                        self.assertEqual({k: v for k, v in ra.items() if k not in ("nodes", "weights")},
                                         {k: v for k, v in rb.items() if k not in ("nodes", "weights")})
            finally:
                del os.environ["ATLAS_CACHE_DIR"]

    def test_moment_residual_matches_direct_sums(self):
        import itertools
        import math
        import numpy as np
        rng = np.random.default_rng(1)
        for dom, d in build_atlas.DIM.items():
            for n in (1, 2, 7):
                exps, exact = build_atlas.monomials(dom, n)
                expected = [t for t in itertools.product(range(n + 1), repeat=d) if sum(t) <= n]
                self.assertEqual([tuple(t) for t in exps.tolist()], expected)
                X, W = rng.uniform(-1, 1, (9, d)), rng.uniform(-1, 1, 9)
                size = (lambda t: 3.0 ** (t[0] + t[1])) if dom == "torus" else (lambda t: 1.0)    # torus: relative
                if dom.endswith("_gauss"):    # unbounded domains: relative to the size of the monomial moment
                    size = lambda t: math.exp(sum(math.lgamma((a + 1) / 2) for a in t))
                direct = max(abs(float(np.sum(W * np.prod(X ** np.array(t), axis=1))) - v) / size(t)
                             for t, v in zip(expected, exact))
                self.assertAlmostEqual(build_atlas.moment_residual(dom, n, X, W),
                                       direct / build_atlas.VOL[dom], places=12)

    def test_high_degree_moment_products_preserve_numerical_check(self):
        # Include signed weights, exterior points and values outside the unit
        # interval for the scaled torus/Gaussian checks. The independent
        # reference uses direct exponentiation for every monomial.
        rng = np.random.default_rng(42)
        for dom, n, extent in (("square", 51, 1.02), ("torus", 29, 2.8),
                               ("plane_gauss", 25, 4.0), ("hyperball", 9, 1.02)):
            d = build_atlas.DIM[dom]
            X = rng.uniform(-extent, extent, (37, d))
            if dom == "torus":
                X[:, 2] /= extent
            W = rng.uniform(-0.02, 0.04, len(X))
            if dom.endswith("_gauss"):
                W *= np.exp(-np.sum(X * X, axis=1))
            exps, exact = build_atlas.monomials(dom, n)
            direct = np.array([np.sum(W * np.prod(X ** e, axis=1))
                               for e in exps])
            if dom == "torus":
                scale = 3.0 ** (exps[:, 0] + exps[:, 1])
            elif dom.endswith("_gauss"):
                import math
                scale = np.exp([sum(math.lgamma((v + 1) / 2) for v in e)
                                for e in exps])
            else:
                scale = np.ones(len(exps))
            expected = np.max(np.abs(direct - exact) / scale) / build_atlas.VOL[dom]
            got = build_atlas.moment_residual(dom, n, X, W)
            np.testing.assert_allclose(got, expected, rtol=2e-14, atol=2e-15)
            # Make the reference moments exactly match the direct evaluation,
            # then perturb one high-degree moment above the existing cutoff.
            # Both cases must still be correctly classified.
            for error in (0.0, 4 * build_atlas.RES_TOL):
                ref = direct.copy()
                ref[-1] += error * build_atlas.VOL[dom] * scale[-1]
                with patch.object(build_atlas, "monomials", return_value=(exps, ref)):
                    residual = build_atlas.moment_residual(dom, n, X, W)
                self.assertEqual(residual <= build_atlas.RES_TOL, error == 0.0, (dom, error, residual))

    def test_moment_residual_sees_an_error_in_every_monomial(self):
        import math
        import numpy as np
        for dom, d in build_atlas.DIM.items():
            exps, exact = build_atlas.monomials(dom, 4)
            X, W = np.full((1, d), 0.5), np.ones(1)
            matching = np.prod(X ** exps, axis=1)      # these "integrals" make the one-node rule exact
            for k in range(len(exps)):
                wrong = matching.copy()
                wrong[k] += 1e-6
                with patch.object(build_atlas, "monomials", return_value=(exps, wrong)):
                    size = 3.0 ** (exps[k][0] + exps[k][1]) if dom == "torus" else 1.0
                    if dom.endswith("_gauss"):
                        size = float(np.exp(sum(math.lgamma((a + 1) / 2) for a in exps[k])))
                    self.assertAlmostEqual(build_atlas.moment_residual(dom, 4, X, W) * build_atlas.VOL[dom], 1e-6 / size, places=14)

    def test_numerical_only_skips_status_and_symmetry_but_checks_residual(self):
        import json
        path = os.path.join(ROOT, "rules", "literature", "1d", "interval", "sym", "equal_weights_1874", "CA-C1-01-1-PI-EQW.json")
        with open(path, encoding="utf8") as fh:
            raw = fh.read()
        fam = build_atlas.load_json(os.path.join(ROOT, "rules", "atlas/asym/equal_weights", "family.json"))
        r = build_atlas.unpack_rule(json.loads(raw))
        r["_path"] = path
        r.pop("symmetry", None)
        r["status"] = "proposed"
        self.assertEqual(
            build_atlas._check_rule_data(fam["id"], fam.get("tag"), fam.get("quality"), "interval", r, os.path.basename(path), require_proof=False),
            [],
        )
        r_bad = dict(r, weights=[1.5])
        errs = build_atlas._check_rule_data(fam["id"], fam.get("tag"), fam.get("quality"), "interval", r_bad, os.path.basename(path), require_proof=False)
        self.assertTrue(any("moment residual" in e for e in errs))

    def test_ni_and_no_family_quality_and_proof_matching(self):
        import json
        ni_rule = {
            "id": "CA-T3-03-5-NI-MPCNI",
            "family": "minimal_pointcount_for_degree_n_NI",
            "domain": "tetra",
            "dimension": 3,
            "degree": 3,
            "points": 5,
            "quality": "NI",
            "symmetry": "full",
            "status": "proven",
            "nodes": [
                [0.25, 0.25, 0.25],
                [0.5, 1.0 / 6.0, 1.0 / 6.0],
                [1.0 / 6.0, 0.5, 1.0 / 6.0],
                [1.0 / 6.0, 1.0 / 6.0, 0.5],
                [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0],
            ],
            "weights": [-2.0 / 15.0, 3.0 / 40.0, 3.0 / 40.0, 3.0 / 40.0, 3.0 / 40.0],
            "_path": "CA-T3-03-5-NI-MPCNI.json",
        }
        errs = build_atlas._check_rule_data(
            "minimal_pointcount_for_degree_n_NI", "MPCNI", "NI", "tetra",
            dict(ni_rule), "CA-T3-03-5-NI-MPCNI.json",
        )
        self.assertEqual(errs, [])
        # Putting an NI rule into an NO family must be rejected.
        wrong_fam = dict(ni_rule, family="minimal_pointcount_for_degree_n_NO", id="CA-T3-03-5-NI-MPCNO")
        errs_wrong = build_atlas._check_rule_data(
            "minimal_pointcount_for_degree_n_NO", "MPCNO", "NO", "tetra",
            wrong_fam, "CA-T3-03-5-NI-MPCNO.json",
        )
        self.assertTrue(any("holds NO rules, this rule is NI" in e for e in errs_wrong))

        # attach_interval_proofs accepts matching NI proof and rejects unproved ?I quality.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "CA-T3-03-5-NI-MPCNI.json")
            raw = json.dumps({
                "id": "CA-T3-03-5-NI-MPCNI",
                "domain": "tetra",
                "dimension": 3,
                "degree": 3,
                "quality": "NI",
                "nodes": [list(p) + [w] for p, w in zip(ni_rule["nodes"], ni_rule["weights"])],
            })
            with open(path, "w", encoding="utf8") as fh:
                fh.write(raw)
            sha_val = build_atlas.content_sha(raw)
            for proved_q, expect_err in (("NI", False), ("?I", True)):
                proof = {
                    "sha": sha_val,
                    "ok_stored": True,
                    "ok_exist": True,
                    "stored": {"res_bound": 1e-14, "margin_exact": 1.0 / 6.0, "minw_exact": -2.0 / 15.0},
                    "exist": {"quality_proved": proved_q, "dist": 1e-15, "mode": "sym24"},
                }
                with open(os.path.splitext(path)[0] + ".proof", "w", encoding="utf8") as fh:
                    json.dump(proof, fh)
                r, _ = build_atlas._load_and_check_rule(
                    ("minimal_pointcount_for_degree_n_NI", "MPCNI", "NI", "tetra",
                     "CA-T3-03-5-NI-MPCNI.json", path, False)
                )
                build_atlas.errors.clear()
                build_atlas.attach_interval_proofs([{"rules": [r]}], for_site=True)
                if expect_err:
                    self.assertTrue(any("does not prove the stored quality NI" in e for e in build_atlas.errors))
                else:
                    self.assertEqual(build_atlas.errors, [])

    def test_single_language_and_external_meta_bundle(self):
        import gzip
        import json
        from pathlib import Path
        texts = {
            "en": {"pageTitle": "EN Title", "metaDesc": "EN Desc", "onlyEn": "fallback"},
            "de": {"pageTitle": "DE Titel", "metaDesc": "DE Desc"},
            "ru": {"pageTitle": "RU", "metaDesc": "RU Desc"},
            "zh": {"pageTitle": "ZH", "metaDesc": "ZH Desc"},
        }
        docs = {"en": "<p>EN doc</p>", "de": "<p>DE doc</p>", "ru": "<p>RU doc</p>", "zh": "<p>ZH doc</p>"}
        stale = {"en": False, "de": True, "ru": False, "zh": False}
        fams = [{
            "id": "test_pi", "tag": "T", "role": "pi",
            "name": {"en": "Test", "de": "Test"},
            "short": {"en": "T", "de": "T"},
            "rules": [{
                "id": "CA-C2-01-1-PI-MPC", "family": "test_pi", "domain": "square",
                "degree": 1, "points": 1, "_q": "PI",
                "numerical_check": {"p": 3, "M": 3, "sigma": 1.0, "h": float("inf"), "rad": float("nan")},
                "nodes": [[0.0, 0.0]], "weights": [4.0],
            }],
        }]
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["ATLAS_CACHE_DIR"] = tmp
            try:
                import efficiency_reference
                fake_refs = {"square": [{"count": 1.0, "value": 1.0, "source": "estimate"}]}
                with patch.object(efficiency_reference, "build_tables", return_value=fake_refs):
                    data = build_atlas.payload(fams, texts, docs, stale, "de", include_pts=False)
                self.assertEqual(set(data["i18n"]), {"de"})
                self.assertEqual(data["i18n"]["de"]["pageTitle"], "DE Titel")
                self.assertEqual(data["i18n"]["de"]["onlyEn"], "fallback")
                self.assertEqual(data["doc"], {"de": "<p>DE doc</p>"})
                self.assertEqual(data["docStale"], {"de": True})

                digest, packed = build_atlas.meta_file_payload(
                    data["families"],
                    data["efficiencyReferences"],
                    gl=data["gl"],
                    refs=data["refs"],
                    formula_interpolation=data["formulaInterpolation"],
                )
                self.assertEqual(len(digest), 32)
                nc_digest, nc_packed = build_atlas.newton_cotes_file_payload('{"2":{"w":["1.0"],"x":["-1"],"id":"CA-C1-01-2-PI-NC"}}')
                ideas_digest, ideas_packed = build_atlas.construction_examples_file_payload()
                site = Path(tmp) / "site"
                with patch.object(build_atlas, "SITE", site):
                    meta_url = build_atlas.write_meta_file(digest, packed)
                    nc_url = build_atlas.write_newton_cotes_file(nc_digest, nc_packed)
                    ideas_url = build_atlas.write_construction_examples_file(ideas_digest, ideas_packed)
                    self.assertEqual(meta_url, f"atlas-meta.json.gz?v={digest}")
                    self.assertEqual(nc_url, f"newton-cotes.json.gz?v={nc_digest}")
                    self.assertEqual(ideas_url, f"construction-examples.json.gz?v={ideas_digest}")
                    raw_meta = gzip.decompress((site / "data" / "atlas-meta.json.gz").read_bytes()).decode("utf8")
                    def reject_constant(token):
                        raise ValueError(f"Non-standard JSON token: {token}")
                    unpacked = json.loads(raw_meta, parse_constant=reject_constant)
                    self.assertEqual(unpacked["version"], digest)
                    self.assertIsNone(unpacked["families"][0]["rules"]["square"][0]["cert"]["h"])
                    self.assertIsNone(unpacked["families"][0]["rules"]["square"][0]["cert"]["rad"])
                    self.assertEqual(unpacked["efficiencyReferences"], data["efficiencyReferences"])
                    self.assertEqual(set(unpacked["gl"]), {str(k) for k in data["gl"]})
                    self.assertEqual(unpacked["gl"]["1"], data["gl"][1])
                    self.assertEqual(unpacked["refs"], data["refs"])
                    self.assertEqual(unpacked["formulaInterpolation"], data["formulaInterpolation"])

                    nc_unpacked = json.loads(gzip.decompress((site / "data" / "newton-cotes.json.gz").read_bytes()).decode("utf8"), parse_constant=reject_constant)
                    self.assertEqual(nc_unpacked["version"], nc_digest)
                    self.assertIn("2", nc_unpacked["table"])

                    ideas_unpacked = json.loads(gzip.decompress((site / "data" / "construction-examples.json.gz").read_bytes()).decode("utf8"), parse_constant=reject_constant)
                    self.assertEqual(ideas_unpacked["version"], ideas_digest)
                    self.assertEqual(set(ideas_unpacked["examples"]), {"ex", "fills", "round", "ball", "ballGrid"})

                stripped = build_atlas.strip_meta_for_page(data, "de", meta_url, nc_url=nc_url, ideas_url=ideas_url)
                self.assertEqual(stripped["families"], [])
                self.assertEqual(stripped["efficiencyReferences"], {})
                self.assertEqual(stripped["gl"], {})
                self.assertEqual(stripped["refs"], [])
                self.assertEqual(stripped["formulaInterpolation"], {})
                self.assertEqual(stripped["metaUrl"], meta_url)
                self.assertEqual(stripped["ncUrl"], nc_url)
                self.assertEqual(stripped["ideasUrl"], ideas_url)
                self.assertIn("homeRules", stripped)
                self.assertIn("homeMatrix", stripped)
                self.assertIn("0,0", stripped["homeMatrix"])
                page = build_atlas.page_html("<!--__HEAD__-->/*__ATLAS__*/null", stripped, "de", texts, home_source=data)
                self.assertIn(f'<link rel="preload" as="fetch" crossorigin href="../data/{meta_url}">', page)
            finally:
                del os.environ["ATLAS_CACHE_DIR"]


if __name__ == "__main__":
    unittest.main()
