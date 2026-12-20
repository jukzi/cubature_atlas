import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import moment_ladder as ml


class MomentLadderTests(unittest.TestCase):
    def test_schedule(self):
        for target, expected in [(3, [3]), (9, [5, 9]), (34, [9, 17, 33, 34]),
                                 (125, [9, 17, 33, 65, 125])]:
            self.assertEqual(list(ml.levels(target)), expected)

    def test_four_domains(self):
        for domain in ml.DOMAINS:
            for m in (2, 3):
                for parity in (0, 1):
                    orbits, degree = ml.start(domain, 2, m, parity)
                    mass = sum(o.size * o.weight_sqrt**2 for o in orbits)
                    self.assertAlmostEqual(mass, 1.)
                    self.assertGreater(degree, 0)
                    self.assertTrue(all(o.weight_sqrt > 0 for o in orbits))

    def test_triangle_continuation(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            result = ml.solve('triangle', 11, 11, 0, out, 34)
            self.assertEqual([x[0] for x in result['levels']], [9, 17, 33, 34])
            self.assertEqual(result['degree'], 34)
            self.assertLess(result['error'], 1e-11)
            rule = json.loads(next(out.glob('*.json')).read_text())
            self.assertEqual(rule['status'], 'numerical')
            self.assertEqual(rule['symmetry'], 'full')
            data = np.array(rule['nodes'])
            self.assertEqual(data.shape, (708, 3))
            self.assertGreater(data.min(), 0.)
            self.assertLess(data[:, :2].sum(axis=1).max(), 1.)
            self.assertAlmostEqual(data[:, 2].sum(), 0.5)
            self.assertFalse(list(out.glob('*.proof')))
