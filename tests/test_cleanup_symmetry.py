"""The daily cleanup must not lose a better symmetric rule in an asym family."""
from pathlib import Path
import json
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cleanup_rules as cleanup


def record(ident, group, family, degree, count, w2, quality="PI"):
    return dict(id=ident, path=f"rules/atlas/{group}/{family}/square/{ident}.json",
                family=f"{group}/{family}", domain="square", degree=degree, n=count,
                quality=quality, own=True, w2=w2, emb=False, interp=False)


class CleanupSymmetry(unittest.TestCase):
    def setUp(self):
        self.x = record("x", "asym", "PI", 5, 12, 1)
        self.better = record("asym-best", "asym", "PI", 5, 10, 1.2)

    def plan(self, rules, targets=("PI",)):
        with patch.object(cleanup, "symmetric_targets",
                          side_effect=lambda r: list(targets) if r["id"] == "x" else []):
            removed, skipped = cleanup.plan(rules, set())
        return [r[0]["id"] for r in removed], {r[0]["id"]: r[2] for r in skipped}

    def test_missing_counterpart_is_kept(self):
        removed, skipped = self.plan([self.x, self.better])
        self.assertNotIn("x", removed)
        self.assertIn("copy to sym/PI", skipped["x"])

    def test_identical_or_higher_degree_counterpart_allows_cleanup(self):
        for degree, count, w2 in [(5, 12, 1), (7, 12, 1.3), (5, 11, 1.2)]:
            with self.subTest(degree=degree, count=count, w2=w2):
                kept = record("sym-best", "sym", "PI", degree, count, w2)
                self.assertIn("x", self.plan([self.x, self.better, kept])[0])

    def test_same_count_worse_weights_not_enough(self):
        kept = record("sym-best", "sym", "PI", 5, 12, 1.1)
        self.assertNotIn("x", self.plan([self.x, self.better, kept])[0])

    def test_fixed_weight_requires_own_symmetric_counterpart(self):
        self.x = record("x", "asym", "equal_weights", 5, 12, 1)
        self.better = record("asym-best", "asym", "equal_weights", 5, 10, 1.2)
        pi = record("sym-pi", "sym", "PI", 5, 7, 1.4)
        eq = record("sym-eqw", "sym", "equal_weights", 5, 12, 1)
        self.assertNotIn("x", self.plan([self.x, self.better, pi], ("equal_weights", "PI"))[0])
        self.assertIn("x", self.plan([self.x, self.better, pi, eq], ("equal_weights", "PI"))[0])

    def test_actual_weighted_symmetry_not_claimed_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / self.x["path"]
            path.parent.mkdir(parents=True)
            data = dict(domain="square", points=4, dimension=2, symmetry="none",
                        nodes=[[-.5, -.5, 1], [.5, -.5, 1], [-.5, .5, 1], [.5, .5, 1]])
            with patch.object(cleanup, "ROOT", root):
                path.write_text(json.dumps(data))
                self.assertEqual(cleanup.symmetric_targets(self.x), ["PI"])
                data["nodes"][0][-1] = 2
                data["symmetry"] = "full"
                path.write_text(json.dumps(data))
                self.assertEqual(cleanup.symmetric_targets(self.x), [])

    def test_plan_moves_picks_best_pair_and_reserves_source(self):
        x = record("CA-C2-05-12-PI-EQW", "asym", "equal_weights", 5, 12, 1)
        y = record("CA-C2-05-13-PI-TW", "asym", "theoretical_weights", 5, 13, 1)
        z = record("CA-C2-05-14-PI-EMB", "asym", "embedded", 5, 14, 1)
        x["pair_cost"] = (12, 7)
        y["pair_cost"] = (13, 5)
        z["pair_cost"] = (14, 8)
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "rules/atlas/asym/embedded"
            folder.mkdir(parents=True)
            (folder / "family.json").write_text(json.dumps({"id": "embedded", "tag": "EMB"}))
            with patch.object(cleanup, "ROOT", root), patch.object(
                    cleanup, "promotion_targets", return_value=[("asym", "embedded")]):
                moves, reserved = cleanup.plan_moves([x, y, z], [(x, self.better, "test"),
                    (y, self.better, "test")], [], set())
                self.assertEqual(len(moves), 1)
                self.assertEqual(moves[0][0]["id"], x["id"])
                self.assertEqual(reserved, {x["path"]})
                dest = moves[0][2]
                moves, reserved = cleanup.plan_moves([x, y, z], [(x, self.better, "test")], [], {dest})
                self.assertEqual(moves, [])
                self.assertEqual(reserved, {x["path"]})
                z["pair_cost"] = (11, 6)
                moves, reserved = cleanup.plan_moves([x, y, z], [(x, self.better, "test")], [], set())
                self.assertEqual(moves, [])
                self.assertEqual(reserved, set())

    def test_renamed_rule_is_a_changed_rule_for_proof_pipeline(self):
        import prepare_pr_rules as prepare
        with tempfile.TemporaryDirectory() as root:
            def git(*args):
                return subprocess.check_output(["git", "-C", root, *args], stderr=subprocess.DEVNULL)
            git("init")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "Test")
            source = Path(root) / "rules/atlas/asym/PI/square/CA-C2-05-12-PI-MPC.json"
            dest = Path(root) / "rules/atlas/asym/embedded/square/CA-C2-05-12-PI-EMB.json"
            source.parent.mkdir(parents=True)
            dest.parent.mkdir(parents=True)
            source.write_text(json.dumps({"nodes": [[0, 0, 1]] * 100}))
            git("add", "rules")
            git("commit", "-m", "source")
            git("mv", str(source), str(dest))
            self.assertIn(b"R100", git("diff", "--cached", "--name-status", "-M", "HEAD"))
            with patch.object(prepare, "ROOT", root):
                self.assertEqual(prepare.changed_rule_files("HEAD"), [str(dest)])

    def test_embedded_comparison_uses_pair_cost(self):
        a = record("x", "asym", "embedded", 5, 12, 1)
        b = record("sym", "sym", "embedded", 5, 10, 1)
        a["pair_cost"] = (13, 6)
        b["pair_cost"] = (14, 5)
        self.assertFalse(cleanup.covers_symmetric(a, b, "embedded"))
        b["pair_cost"] = (13, 6)
        self.assertTrue(cleanup.covers_symmetric(a, b, "embedded"))
        b["degree"] = 7
        self.assertFalse(cleanup.covers_symmetric(a, b, "embedded"))


if __name__ == "__main__":
    unittest.main()
