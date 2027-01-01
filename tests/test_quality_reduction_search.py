"""The reduction scheduler chooses by node count, not the requested quality."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import quality_reduction_search as reduction
from submit_found_rules import ProvenCatalog


class QualityReductionTests(unittest.TestCase):
    def test_quality_routing(self):
        for quality, nodes, weights in (
                ("PI", [[0., 0.], [.2, .2]], [1., 1.]),
                ("PO", [[0., 0.], [1.2, .2]], [1., 1.]),
                ("NI", [[0., 0.], [.2, .2]], [1., -.1]),
                ("NO", [[0., 0.], [1.2, .2]], [1., -.1])):
            record = dict(domain="square", nodes=nodes, weights=weights)
            for mode in ("asym", "sym"):
                with self.subTest(quality=quality, mode=mode):
                    actual, family = reduction.classify_candidate(mode, record)
                    self.assertEqual(actual, quality)
                    self.assertEqual(family, reduction.family_for(mode, quality))
                    if mode == "sym":
                        self.assertTrue(family.startswith(("symmetric_", "minimal_fully_symmetric")))

    def test_smallest_any_class_and_higher_degree_warm_start(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data = [(7, 15, "PI"), (7, 14, "PO"), (8, 12, "NO"), (7, 13, "NI"), (6, 8, "PI")]
            sources = []
            for i, (degree, count, quality) in enumerate(data):
                path = folder / str(i)
                path.touch()
                sources.append(reduction.Source(path, degree, count, quality))
            with patch.object(reduction, "read_sources", return_value=sources), patch.object(reduction, "checked_source", return_value=True):
                self.assertEqual(reduction.best_source("square", 7, "asym", folder), sources[2])
            # The symmetric selector checks actual symmetry and may use a
            # larger rule only when the smaller starts lack full symmetry.
            with patch.object(reduction, "read_sources", return_value=sources), patch.object(reduction, "checked_source", side_effect=lambda path, *_: path != sources[2].path):
                self.assertEqual(reduction.best_source("square", 7, "sym", folder), sources[3])

    def test_dry_run_no_randomness_and_explicit_seed_replays(self):
        opts = SimpleNamespace(degree=3, max_degree=None, seed=None, dry_run=True)
        seed_values = []
        def record(job, options, seeds):
            seed_values.append(seeds.randrange(2**32))
        with patch.object(reduction, "missing_quality_jobs", return_value=["job"]), \
                patch.object(reduction, "run_missing_job", side_effect=record), \
                patch.object(reduction.secrets, "randbits", side_effect=[1234, 5678]) as fresh:
            self.assertEqual(reduction.run_missing_family(["tetra"], "asym", "NI", opts), 0)
            fresh.assert_not_called()
            opts.dry_run = False
            self.assertEqual(reduction.run_missing_family(["tetra"], "asym", "NI", opts), 0)
            self.assertEqual(reduction.run_missing_family(["tetra"], "asym", "NI", opts), 0)
            opts.seed = 1234
            self.assertEqual(reduction.run_missing_family(["tetra"], "asym", "NI", opts), 0)
            self.assertNotEqual(seed_values[1], seed_values[2])
            self.assertEqual(seed_values[1], seed_values[3])
            self.assertEqual(fresh.call_count, 2)

    def test_only_missing_negative_classes_are_scheduled(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"existing.json"
            path.touch()
            row = reduction.Source(path, 5, 12, "NI")
            with patch.object(reduction, "load_rule", return_value={"family": reduction.family_for("sym", "NI")}), patch.object(reduction, "checked_source", return_value=True):
                self.assertEqual(reduction.missing_classes([row], "cube", 5, "sym", ("NI", "NO")), ("NO",))
                self.assertEqual(reduction.missing_classes([row], "cube", 5, "asym", ("NI", "NO")), ("NI", "NO"))
                self.assertEqual(reduction.missing_classes([], "space_gauss", 5, "asym", ("NI", "NO")), ("NI",))

    def test_normal_scheduler_interleaves_ascending_reduction_jobs(self):
        regular = ["regular1", "regular2"]
        reductions = ["reduce1", "reduce2", "reduce3"]
        result = list(reduction.interleave_missing_quality_jobs(regular, lambda: iter(reductions), False))
        self.assertEqual(result, ["reduce1", "regular1", "reduce2", "regular2", "reduce3"])

    def test_symmetric_signed_survives_asymmetric_positive_dominator(self):
        catalog = ProvenCatalog.__new__(ProvenCatalog)
        positive = ("minimal_pointcount_for_degree_n_PI", "cube", 9, 48, "PI")
        catalog.rows = [(positive, "known")]
        target = "rules/atlas/sym/NO/cube/CA-C3-09-52-NO-SMPCNO.json"
        asym = "rules/atlas/asym/NO/cube/CA-C3-09-52-NO-MPCNO.json"
        with patch.object(catalog, "verified", return_value={"symmetry": "none"}):
            self.assertIsNone(catalog.dominates(target))
            self.assertEqual(catalog.dominates(asym), "known")
        with patch.object(catalog, "verified", return_value={"symmetry": "full"}):
            self.assertEqual(catalog.dominates(target), "known")

    def test_rejects_non_reduction_before_writing(self):
        source = reduction.Source(Path("source.json"), 4, 10, "PI")
        record = dict(domain="square", degree=4, points=10, quality="NI")
        with tempfile.TemporaryDirectory() as temp, patch.object(reduction, "load_rule", return_value=record):
            self.assertIsNone(reduction.accept_candidate(Path(temp)/"candidate.json", source, 4, "square", "asym", Path(temp)))
            self.assertEqual(list(Path(temp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
