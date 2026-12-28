"""Preserve degree/point-count coverage of the retired SYM catalogue."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_atlas import ID_RE
from prepare_pr_rules import has_matching_proof


class SymmetricConsolidation(unittest.TestCase):
    def test_retired_rules_remain_covered_by_proven_best_symmetric_rules(self):
        manifest = json.loads((ROOT / "tests/fixtures/retired_symmetric_coverage.json").read_text())
        folder = ROOT / "rules/minimal_fully_symmetric"
        candidates = defaultdict(list)
        for path in folder.glob("*/*.json"):
            m = ID_RE.fullmatch(path.stem)
            if m and m[4] == "PI":
                candidates[path.parent.name].append((int(m[2]), int(m[3]), path))

        @lru_cache(maxsize=None)
        def proved(path):
            return has_matching_proof(path)

        self.assertFalse((ROOT / "rules/fully_symmetric").exists())
        for domain, old_id, degree, count in manifest["rules"]:
            with self.subTest(rule=old_id):
                eligible = sorted((p for p in candidates[domain]
                                   if p[0] >= degree and p[1] <= count),
                                  key=lambda p: (p[1], p[0]))
                self.assertTrue(any(proved(p[2]) for p in eligible),
                                f"No proved Best symmetric rule covers {old_id}")
