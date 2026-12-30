"""The batch router lookup must retain single-path semantics without stale state."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rule_paths as paths


class LegacyRedirectSnapshotTests(unittest.TestCase):
    def test_batch_matches_single_lookup_and_refreshes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rules = Path(tmp) / "rules"
            (rules / "literature/1d/interval").mkdir(parents=True)
            selected = (
                ("gauss_legendre", "interval"),
                ("xiao_gimbutas_2010", "triangle"),
                ("xiao_gimbutas_2010", "tetra"),
                ("minimal_pointcount_for_degree_n_PI", "cube"),
                ("polyhedra_symmetric", "sphere"),
            )
            with patch.object(paths, "REPO_RULES", rules):
                for add_leaf in (False, True):
                    if add_leaf:
                        (rules / "literature/2d/triangle/asym/xiao_gimbutas_2010").mkdir(parents=True)
                    batch = {(f, d): p for f, d, p in paths.legacy_redirect_folders()}
                    for family, domain in selected:
                        with self.subTest(family=family, domain=domain, add_leaf=add_leaf):
                            old = f"rules/{family}/{domain}/CA-legacy.json"
                            moved = paths.relocated_rule_path(old)
                            expected = moved.removeprefix("rules/").rsplit("/", 1)[0] if moved != old else None
                            self.assertEqual(batch.get((family, domain)), expected)
                    if add_leaf:
                        self.assertEqual(batch["xiao_gimbutas_2010", "triangle"],
                                         "literature/2d/triangle/asym/xiao_gimbutas_2010")


if __name__ == "__main__":
    unittest.main()
