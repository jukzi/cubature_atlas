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
    def test_spherical_packings(self):
        from itertools import permutations

        for domain, n, count, lower, upper in [
            ('triangle', 5, 141, 5.5, 6.6),
            ('tetra', 3, 96, 10., 15.),
        ]:
            orbits, _ = ml.start(domain, n, n, 0)
            points = np.array([o.representative_point() for o in orbits])
            bary = np.c_[points, 1 - points.sum(axis=1)]
            self.assertGreater(bary.min(), 0.)
            images = [p for row in np.sqrt(bary) for p in permutations(row)]
            roots = np.unique(np.round(images, 10), axis=0)
            self.assertEqual(len(roots), count)
            self.assertEqual(sum(o.size for o in orbits), count)
            distances = ml.cKDTree(roots).query(roots, 2)[0][:, 1]
            angles = np.degrees(2 * np.arcsin(distances / 2))
            self.assertGreater(angles.min(), lower)
            self.assertLess(angles.max(), upper)

    def test_schedule(self):
        for target in range(1, 151):
            expected = [k for k in range(1, target) if k % 2 == 0]
            self.assertEqual(list(ml.levels(target)), expected + [target])

    def test_triangle_141_nodes(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = ml.solve('triangle', 5, 5, 0, Path(tmp), 24)
            self.assertEqual(result['nodes'], 141)
            self.assertEqual([x[0] for x in result['levels']], list(range(2, 25, 2)))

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
            self.assertEqual([x[0] for x in result['levels']], list(range(2, 35, 2)))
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

    def test_atlas_targets(self):
        for domain in ml.DOMAINS:
            for n in (2, 11):
                orbits, degree = ml.start(domain, n, n, 0)
                count = sum(o.size for o in orbits)
                self.assertLessEqual(ml.z(domain, degree), count)
                self.assertGreater(ml.z(domain, degree + 1), count)
        self.assertEqual(ml.target_degree('triangle', 708), 63)
        self.assertEqual(ml.target_degree('square', 2665), 125)

    def test_all_cube_levels_without_rotation(self):
        n, m = 11, 12
        for phase in (0, 1):
            grid = ml.cube_grid(n, m, phase)
            indices = np.arcsin(grid) * (2*m + 1) / np.pi
            np.testing.assert_allclose(indices, np.rint(indices), atol=1e-12)
            actual = set(map(tuple, np.rint(indices).astype(int)))
            expected = {tuple(sorted((i, j, k)))
                        for i in range(1, n+1) for j in range(1, m+1)
                        for k in range(m+1) if (i+j+k) % 2 == phase}
            self.assertEqual(actual, expected)

    def test_tetra_grid_keeps_full_orbits(self):
        orbits, degree = ml.start('tetra', 11, 11, 0)
        self.assertEqual(sum(o.size for o in orbits), 4176)
        self.assertEqual(degree, 44)

    def test_ascending_targets_stop_at_first_miss(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            results = ml.solve('triangle', 2, 2, 0, out)
            self.assertEqual([r['target'] for r in results], [6, 7, 8, 9])
            self.assertEqual([r.get('degree') for r in results], [6, 7, 8, None])
            for r in results:
                self.assertEqual(r.get('degree', r['target']), r['target'])
                self.assertLessEqual(r['levels'][-1][1], 250)
                self.assertTrue(all(x[1] <= 60 for x in r['levels'][:-1]))
            self.assertEqual({json.loads(p.read_text())['degree'] for p in out.glob('*.json')},
                             {r['degree'] for r in results if 'degree' in r})
