import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import moment_ladder as ml
from angular_barrier import AngularBarrier
from weight_teleport import WeightTeleport, simplex_jacobian


class TeleportTests(unittest.TestCase):
    def grids(self):
        for domain, n, m, parity in [('square', 7, 7, 0), ('cube', 5, None, 0),
                                     ('triangle', 7, None, None), ('tetra', 9, None, None)]:
            orbits, _ = ml.start(domain, n, m, parity)
            policy = WeightTeleport(AngularBarrier(domain, n), orbits, 3)
            yield domain, orbits, policy

    def test_jacobian(self):
        for dim in (2, 3):
            angles = np.arange(1., dim+2)
            angles *= np.pi/2 / angles.sum()

            def coords(theta):
                z = np.sin(theta)**2
                return z[:-1]/z.sum()

            step = 1e-6 * np.c_[np.eye(dim), -np.ones(dim)]
            jac = np.array([(coords(angles+h)-coords(angles-h))/2e-6 for h in step])
            self.assertAlmostEqual(simplex_jacobian(angles[None])[0], np.linalg.det(jac))

    def test_orbits_mass_center_and_seed(self):
        for domain, orbits, policy in self.grids():
            q = ml.cg.pack_orbit_parameters(orbits)
            x, _, _, sizes = ml.cg.decode_orbit_representatives(orbits, q)
            center, = np.flatnonzero(sizes == 1)
            moving = np.argmax(sizes)
            q[policy.columns[[center, moving]]] = 0
            q[policy.columns] *= -1
            old = sizes @ q[policy.columns]**2
            updated = policy.packed(q)
            y, w, roots, _ = ml.cg.decode_orbit_representatives(orbits, updated)
            self.assertEqual(policy.count, 2)
            self.assertAlmostEqual(sizes @ w, old)
            self.assertAlmostEqual(w[moving], old/sizes.sum())
            self.assertGreaterEqual(w[center], policy.threshold(x))
            self.assertNotEqual(w[center], w[moving])
            np.testing.assert_array_equal(x[center], y[center])
            self.assertFalse(np.allclose(x[moving], y[moving]))
            self.assertTrue(np.all(roots <= 0))
            np.testing.assert_allclose(policy.wall.clip(y), y)
            group = ml.basis(domain, 3).group_transforms
            self.assertEqual(ml.cg.compute_orbit_subspace(y[moving], group)[0], sizes[moving])
            np.testing.assert_array_equal(updated, WeightTeleport(policy.wall, orbits, 3).packed(q))
            self.assertNotEqual(policy.packed(q)[policy.columns[center]], roots[center])

    def test_fallback_is_shared_across_methods(self):
        for setting, first_hit, expected in [('fallback', True, [None]*3),
                                             ('off', False, [None]*3),
                                             ('always', False, [7]*3),
                                             ('fallback', False, [None]*3+[7]*3)]:
            calls = []

            def fake(domain, n, m, parity, folder, orbits, degree, **opts):
                seed = opts['teleport_seed']
                calls.append(seed)
                if first_hit and opts['direct']:
                    (folder/'rule.json').write_text('{"domain":"square","nodes":[[0,0,1]]}')
                    return dict(degree=degree)
                return dict(teleports=0)

            with tempfile.TemporaryDirectory() as tmp, patch.object(ml, '_attempt', fake):
                ml.solve('square', 6, 6, 0, Path(tmp), 11, both='trio',
                         weight_teleport=setting, seed=7)
            self.assertEqual(calls, expected)

    def test_floor_soft_penalty_and_derivatives(self):
        for domain, orbits, policy in self.grids():
            barrier = ml.WeightBarrier(policy.wall, orbits)
            q = ml.cg.pack_orbit_parameters(orbits)
            x, _, roots, _ = ml.cg.decode_orbit_representatives(orbits, q)
            low = barrier.threshold(x)
            self.assertGreater(low, 0)
            self.assertEqual(barrier.cost(q), 0)
            q[barrier.columns[0]] = -np.sqrt(low/2)
            projected = barrier.project(q)
            self.assertAlmostEqual(projected[barrier.columns[0]], -np.sqrt(low))
            self.assertGreater(barrier.cost(projected), 0)
            q[barrier.columns[0]] = -np.sqrt(1.5*low)
            r, j = barrier.terms(x, q[barrier.columns], jac=True)
            self.assertEqual(len(r), 1)
            for k in range(len(q)):
                h = 1e-6 * (np.sqrt(low) if k in barrier.columns else 1)
                plus = q.copy()
                minus = q.copy()
                plus[k] += h
                minus[k] -= h
                diff = (barrier.cost(plus)-barrier.cost(minus))/(2*h)
                np.testing.assert_allclose(diff, (r @ j)[k], atol=low**2*1e-6, rtol=2e-5)
            D = np.eye(x.size)
            _, modes = barrier.terms(x, q[barrier.columns], True, D)
            np.testing.assert_allclose(modes[:, x.size:], j[:, barrier.columns])
            q[barrier.columns[0]] = np.sqrt(2.1*low)
            self.assertEqual(barrier.cost(q), 0)

    def test_real_seeded_frequency_replay(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            # BLAS rounding can change which basin this high-degree run enters.
            # Compare two replays on the same platform, including all stage results.
            def replay():
                return ml.solve('square', 18, 18, 0, out, 41, frequency=True,
                                weight_teleport='always', seed=3)

            result = replay()
            self.assertGreater(result['teleports'], 0)
            self.assertEqual(result, replay())

    def test_frequency_recovers_zero_orbit(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            orbits, _ = ml.start('square', 6, 6, 0)
            orbits[-1].weight_sqrt = 0.
            result = ml.solve_target('square', 6, 6, 0, out, orbits, 5, frequency=True,
                                     weight_teleport='always', seed=3)
            self.assertEqual(result['degree'], 5)
            self.assertGreater(result['teleports'], 0)
            self.assertLess(result['error'], 1e-11)
            rule = json.loads(next(out.glob('*.json')).read_text())
            self.assertEqual(rule['reproduce']['seed'], 3)
            self.assertIn('--weight-teleport always --seed 3', rule['reproduce']['command'])
            self.assertIn('Angular barrier', rule['method'])
            self.assertIn('Weight teleportation', rule['method'])


class BudgetTests(unittest.TestCase):
    def test_progress_at_limit_and_repeated_extension(self):
        for factor, expected in [(0.91, 250), (0.90, 300), (0.80, 350)]:
            budget = ml.StageBudget(250, True, None)
            for i in budget:
                r = 1. if i < 250 else factor
                if i >= 300 and factor == 0.80:
                    r = 0.6
                budget.accepted([r], False)
            self.assertEqual(budget.steps, expected)

    def test_warm_stages_and_converged_runs(self):
        for final, scale in [(False, 1.), (True, 1e-14)]:
            budget = ml.StageBudget(60, final, None)
            for i in budget:
                budget.accepted([scale/i], False)
            self.assertEqual(budget.steps, 60)

    def test_jump_resets_window_and_counts_once(self):
        orbits, _ = ml.start('square', 6, 6, 0)
        policy = WeightTeleport(AngularBarrier('square', 6), orbits, 3)
        x, _, roots, _ = ml.cg.decode_orbit_representatives(orbits, ml.cg.pack_orbit_parameters(orbits))
        roots = roots.copy()
        roots[:2] = 0.
        budget = ml.StageBudget(250, True, policy)
        for i in budget:
            jumped = i == 250
            if jumped:
                policy.apply(x, roots)
            budget.accepted([1. if i < 250 else 0.1], jumped)
        self.assertEqual(policy.count, 2)
        self.assertEqual(policy.jump_steps, 1)
        self.assertEqual(budget.steps, 300)

        warm = ml.StageBudget(30, False, policy)
        for i in warm:
            warm.accepted([1.], i == 1)
        self.assertEqual(warm.steps, 49)
        last = ml.StageBudget(250, True, policy)
        for i in last:
            last.accepted([1.], True)
        self.assertTrue(last.stopped)
        self.assertEqual(last.steps, 18)
        self.assertEqual(policy.jump_steps, 20)
