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
    def test_simplex_layers(self):
        from itertools import permutations
        from math import comb

        for domain, dim in [('triangle', 2), ('tetra', 3)]:
            for n in (2, 5, 16):
                orbits, _ = ml.start(domain, n)
                self.assertEqual(sum(o.size for o in orbits), comb(n+dim-1, dim))
                actual = set()
                for orbit in orbits:
                    point = orbit.representative_point()
                    bary = np.append(point, 1 - point.sum())
                    self.assertGreater(min(bary), 0.)
                    actual.update(permutations(bary.round(10)))
                expected = set()
                for idx in np.ndindex(*([n]*dim)):
                    if sum(idx) >= n:
                        continue
                    indices = np.array((*idx, n-1-sum(idx)))
                    a = (indices + .5) * np.pi / (2*n + dim - 1)
                    b = np.sin(a)**2
                    expected.add(tuple((b / b.sum()).round(10)))
                self.assertEqual(actual, expected)

    def test_weighted_triangle(self):
        full = ml.basis('triangle', 24)
        scaled = ml.weighted_basis('triangle', 24, 2)
        degree = np.sum(full.base_basis.multi_indices, axis=1)
        proj = full._full_sparse_proj
        weights = np.exp2(np.minimum(0, 2 - degree[proj.indices[proj.indptr[:-1]]]))
        orbits, _ = ml.start('triangle', 16)
        q = ml.cg.pack_orbit_parameters(orbits)
        direction = np.linspace(-1, 1, len(q))
        r, j, _ = ml.cg.evaluate_residual_and_jacobian(full, orbits, q)
        rw, jw, _ = ml.cg.evaluate_residual_and_jacobian(scaled, orbits, q)
        np.testing.assert_allclose(rw, weights*r, atol=1e-14)
        np.testing.assert_allclose(jw, weights[:, None]*j, atol=1e-14)
        curvature = ml.cg.evaluate_directional_second_derivative
        np.testing.assert_allclose(curvature(scaled, orbits, q, direction),
                                   weights*curvature(full, orbits, q, direction), atol=1e-12)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = ml.solve('triangle', 16, None, None, Path(tmp), 24, weighted=True)
            self.assertEqual(result['degree'], 24)
            self.assertLess(result['error'], 1e-11)

    def test_reciprocal_ladder(self):
        full = ml.basis('triangle', 24)
        scaled = ml.weighted_basis('triangle', 24, 2, 'reciprocal')
        degree = np.sum(full.base_basis.multi_indices, axis=1)
        np.testing.assert_allclose(scaled.projection_matrix,
                                   full.projection_matrix / np.maximum(1, degree - 2))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = ml.solve('triangle', 16, None, None, Path(tmp), 24, weighted='reciprocal')
            self.assertEqual(result['degree'], 24)
            self.assertLess(result['error'], 1e-11)

    def test_default_and_direct(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = ('triangle', 4, None, None, Path(tmp), 5)
            self.assertEqual(ml.solve(*args), ml.solve(*args, weighted='reciprocal'))
            self.assertEqual([row[0] for row in ml.solve(*args, direct=True)['levels']], [5])
            with self.assertRaises(ValueError):
                ml.solve(*args, frequency=True, direct=True)

    def test_frequency_full_rank(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for domain in ml.DOMAINS:
                grid = (3, 0) if domain in ('square', 'cube') else (None, None)
                orbits, _ = ml.start(domain, 3, *grid)
                dof = sum(o.spatial_dof for o in orbits)
                result = ml.solve(domain, 3, *grid, Path(tmp), 4, frequency=True)
                stages = result['frequency']
                self.assertEqual(stages[-1]['rank'], dof)
                self.assertGreater(stages[-1]['iterations'], 0)
                self.assertTrue(all(h['rank'] < dof for h in stages[:-1]))
                if stages[-1]['nonpositive_nodes']:
                    self.assertNotIn('degree', result)

    def test_frequency_does_not_stop_at_warm_stage_threshold(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = ml.solve('triangle', 16, None, None, Path(tmp), 26, frequency=True)
            stages = result['frequency']
            self.assertEqual([h['rank'] for h in stages], [16, 31, 43, 45])
            self.assertEqual([h['lower'] for h in stages], [16, 15, 14, 13])
            self.assertTrue(all(h['nonpositive_nodes'] == 0 for h in stages))
            result = ml.solve('cube', 7, None, 1, Path(tmp), 13, frequency=True)
            stages = result['frequency']
            self.assertEqual(stages[-1]['rank'], 21)
            self.assertEqual(result['degree'], 13)
            self.assertLess(stages[-1]['residual'], 1e-12)
            # The weight barrier now solves the cube before 30 steps.
            # Exercise the longer full-rank budget on a square instead.
            result = ml.solve('square', 18, 18, 0, Path(tmp), 41, frequency=True)
            self.assertNotIn('teleports', result)
            self.assertEqual(result['degree'], 41)
            self.assertGreater(result['frequency'][-1]['iterations'], 30)
            self.assertLess(result['frequency'][-1]['residual'], 1e-12)

    def test_paired_angular_selection(self):
        from ladder_selection import min_angle
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = ml.solve('square', 6, 6, 0, Path(tmp), 11, both=True)
            self.assertEqual(result['solver'], 'frequency')
            self.assertGreater(result['angle'], result['angles']['moment'])
            files = list(Path(tmp).glob('*.json'))
            self.assertEqual(len(files), 1)
            rule = json.loads(files[0].read_text())
            self.assertTrue(rule['method'].startswith('Absteigende Frequenzsuche. '))
            self.assertIn('descending frequency', rule['method'])
            self.assertAlmostEqual(min_angle(rule), 20.85708, places=4)

    def test_full_rank_recovery(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = ml.solve('triangle', 16, None, None, Path(tmp), 25, frequency=True)
            self.assertEqual(result['frequency'][-1]['rank'], 45)
            self.assertEqual(result['degree'], 25)

    def test_face_angles(self):
        from ladder_selection import min_angle
        for domain, dim in [('square', 2), ('cube', 3), ('triangle', 2), ('tetra', 3)]:
            simplex = domain in ('triangle', 'tetra')
            x = 1/(dim+1) if simplex else 0.5
            rule = dict(domain=domain, nodes=[[x]*dim+[1.]])
            self.assertAlmostEqual(min_angle(rule), 90/(dim+1) if simplex else 60)

    def test_rule_solver_descriptions(self):
        for opts, expected in [
            ({}, 'reciprocal scaling 1/max(1,p-k)'),
            (dict(weighted=True), 'exponential scaling'),
            (dict(weighted=False), 'truncation'),
            (dict(direct=True), 'direct Levenberg-Marquardt'),
            (dict(frequency=True), 'descending frequency ladder'),
            (dict(frequency='ascending'), 'ascending frequency ladder'),
        ]:
            with self.subTest(opts=opts), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                ml.solve('triangle', 3, None, None, Path(tmp), 4, **opts)
                rule = json.loads(next(Path(tmp).glob('*.json')).read_text())
                self.assertIn('Levenberg-Marquardt', rule['method'])
                self.assertIn(expected, rule['method'])
                self.assertEqual(rule['method'].startswith('Reziproke Momentenleiter. '), not opts)
                self.assertEqual(rule['method'].startswith('Absteigende Frequenzsuche. '),
                                 opts.get('frequency') is True)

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
            result = ml.solve('triangle', 16, None, None, out, 26)
            self.assertEqual([x[0] for x in result['levels']], list(range(2, 27, 2)))
            self.assertEqual(result['degree'], 26)
            self.assertLess(result['error'], 1e-11)
            rule = json.loads(next(out.glob('*.json')).read_text())
            self.assertEqual(rule['status'], 'numerical')
            self.assertEqual(rule['symmetry'], 'full')
            data = np.array(rule['nodes'])
            self.assertEqual(data.shape, (136, 3))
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

    def test_cube_phase_closure(self):
        from itertools import product
        for n in range(1, 11, 2):
            for phase in range(min(n, 2)):
                orbits, _ = ml.start('cube', n, None, phase)
                x, *_ = ml.cg.decode_orbit_representatives(orbits, ml.cg.pack_orbit_parameters(orbits))
                group = ml.cg.build_symmetry_group('cube', 3, 'full')
                angles = np.arcsin(np.vstack([x @ g.linear.T for g in group]))
                indices = np.rint(angles*n/np.pi).astype(int)
                expected = {t for t in product(range(-(n//2), n//2+1), repeat=3)
                            if len({v % 2 for v in t}) == phase+1}
                self.assertEqual(set(map(tuple, indices)), expected)
                self.assertEqual(sum(o.size for o in orbits), len(expected))
        for args in [(1, 1), (4, 0)]:
            with self.assertRaises(ValueError):
                ml.odd_cube_grid(*args)

    def test_signed_root_frequency(self):
        from frequency_search import solve_frequency
        orbits, _ = ml.start('cube', 1, None, 0)
        for descending in (False, True):
            q, _, history = solve_frequency(ml.basis('cube', 1), orbits, np.array([-0.5]), descending)
            self.assertAlmostEqual(q[0], -1.)
            self.assertEqual(history[-1]['nonpositive_nodes'], 0)
            self.assertLess(history[-1]['residual'], 1e-12)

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

    def test_angular_projection_and_gradient(self):
        from angular_barrier import AngularBarrier, simplex_angles
        for domain, dim in ml.DOMAINS.items():
            wall = AngularBarrier(domain, 9)
            x = np.full((1, int(dim[1])), .2)
            x[0, 0] = -1.2
            y = wall.clip(x)
            if wall.simplex:
                theta, _ = simplex_angles(wall.bary(y))
                self.assertAlmostEqual(theta.min(), wall.b/2)
                theta[0, -1] -= wall.b/4
                theta[0, 0] += wall.b/4
                z = np.sin(theta)**2
                y = z[:, :-1]/z.sum()
            else:
                self.assertAlmostEqual(np.arccos(abs(y).max()), wall.b/2)
                y[0, 0] = -np.cos(.75*wall.b)
            sizes = np.ones(1)
            _, grad, _ = wall.evaluate(y, sizes)
            for i in range(y.shape[1]):
                delta = np.zeros_like(y)
                delta[0, i] = 1e-9
                diff = wall.evaluate(y+delta, sizes)[0]-wall.evaluate(y-delta, sizes)[0]
                np.testing.assert_allclose(diff/2e-9, grad[0, i], rtol=1e-5, atol=1e-6)

    def test_trio_wall_cube(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = ml.solve('cube', 9, None, 1, Path(tmp), 19, both='trio')
            self.assertEqual(result['solver'], 'direct')
            self.assertAlmostEqual(result['angle'], 4.878868, places=4)
            self.assertGreaterEqual(result['angles']['moment'], 1.25)

    def test_all_targets_after_first_miss(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            results = ml.solve('triangle', 2, 2, 0, out)
            self.assertEqual([r['target'] for r in results], [7, 8, 9, 10])
            self.assertEqual([r.get('degree') for r in results], [7, 8, None, None])
            for r in results:
                self.assertEqual(r.get('degree', r['target']), r['target'])
                self.assertLessEqual(r['levels'][-1][1], 250)
                self.assertTrue(all(x[1] <= 60 for x in r['levels'][:-1]))
            self.assertEqual({json.loads(p.read_text())['degree'] for p in out.glob('*.json')},
                             {r['degree'] for r in results if 'degree' in r})
