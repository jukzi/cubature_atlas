"""Checks for the combined coordinate/weight rule-file format."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rule_io import _Number, content_sha, dumps_rule, unpack_rule


class RuleIOTests(unittest.TestCase):
    def test_solver_import_without_git_symlinks(self):
        # A regular Python file must work from a solver's temporary directory.
        code = Path(__file__).resolve().parents[1] / "code"
        self.assertFalse((code / "rule_io.py").is_symlink())
        script = """
import sys
sys.path.insert(0, sys.argv[1])
from rule_io import dumps_rule
print(dumps_rule(dict(domain="square", nodes=[[0, 0]], weights=[4])))
"""
        with tempfile.TemporaryDirectory() as work:
            output = subprocess.check_output(
                [sys.executable, "-I", "-c", script, str(code)], cwd=work, text=True
            )
        self.assertEqual(json.loads(output)["nodes"], [[0, 0, 4]])

    def test_roundtrip_keeps_rows_and_decimal_tokens(self):
        raw = '{"dimension":2,"degree":2,"domain":"triangle","quality":"PI","nodes":[[0.10000000000000001,-0.0,1.234567890123456789e-9]]}'
        original = json.loads(raw, parse_float=_Number, parse_int=_Number)
        internal = unpack_rule(original)
        text = dumps_rule(internal)
        self.assertIn('  [0.10000000000000001, -0.0, 1.234567890123456789e-9]', text)
        self.assertNotIn('"weights"', text)
        # the writer adds the key of the symmetry group computed from the nodes (one node off the centre: none)
        self.assertEqual(json.loads(text, parse_float=_Number, parse_int=_Number), dict(original, symmetry='none'))
        self.assertEqual(content_sha(raw), content_sha(text))

    def test_automatic_rule_writers_use_combined_rows(self):
        import auto_cannonball
        import auto_search
        import numpy as np
        points = np.array([[0.1, 0.2, 0.3], [0.2, 0.3, 0.1]])
        weights = np.array([0.125, 0.25])
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(auto_cannonball, 'PI_DIR', tmp):
                _, tetra = auto_cannonball.write_rule(2, points, weights, None, 'test')
            with patch.object(auto_search, 'PI_DIR', tmp):
                _, cube = auto_search.write_rule(2, points, weights, None, 'C1', 'test')
            for path in (tetra, cube):
                raw = Path(path).read_text(encoding='utf8')
                obj = json.loads(raw)
                self.assertNotIn('weights', obj)
                self.assertEqual(obj['nodes'], [[0.1, 0.2, 0.3, 0.125], [0.2, 0.3, 0.1, 0.25]])
                self.assertIn('  [0.1, 0.2, 0.3, 0.125],\n', raw)

    def test_legacy_and_invalid_rows_rejected(self):
        with self.assertRaises(ValueError):
            unpack_rule({'dimension': 2, 'nodes': [[0, 0]], 'weights': [1]})
        with self.assertRaises(ValueError):
            unpack_rule({'dimension': 2, 'nodes': [[0, 0]]})
        with self.assertRaises(ValueError):
            dumps_rule({'dimension': 2, 'nodes': [[0, 0]], 'weights': []})


if __name__ == '__main__':
    unittest.main()
