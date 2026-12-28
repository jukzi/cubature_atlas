"""An actual low-degree A4 orbit deletion using the continuation entry point."""
import json
from pathlib import Path
import sys
import os
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.special import roots_jacobi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'tools')]
import sym_elim as se
import tetra_weight_homotopy as solver
import build_atlas as atlas
from rule_io import unpack_rule


def check_removal(tmp_path):
    # Interior Duffy-product rule of degree 5, averaged over A4.
    gl = [(lambda zw, a: ((zw[0] + 1) / 2, zw[1] / 2 ** (a + 1)))(
        roots_jacobi(3, a, 0), a) for a in range(3)]
    group = se.make_group(se.GENS['a4'])
    points = {}
    for i, u in enumerate(gl[0][0]):
        for j, v in enumerate(gl[1][0]):
            for k, w in enumerate(gl[2][0]):
                point = np.array([u * (1-v) * (1-w), v * (1-w), w])
                weight = gl[0][1][i]*gl[1][1][j]*gl[2][1][k] / len(group)
                for perm in group:
                    p = se.apply(perm, point[None])[0]
                    key = tuple(np.round(p, 14))
                    if key in points:
                        points[key][3] += weight
                    else:
                        points[key] = [*p, weight]
    rows = list(points.values())
    start = tmp_path / 'start.json'
    start.write_text(json.dumps(dict(id='start', domain='tetra', dimension=3,
                                    degree=5, points=len(rows), nodes=rows)))
    env = dict(os.environ, PYTHONPATH=str(ROOT/'tools'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    subprocess.run([sys.executable, str(ROOT/'code'/'tetra_weight_homotopy.py'), '5', str(start)],
                   cwd=tmp_path, env=env, check=True, timeout=30)
    results = list(tmp_path.glob('CA-T3-05-*-PI-MPC.json')) or list(tmp_path.glob('CA-T3-5-*-PI-MPC.json'))
    assert len(results) == 1
    rule = unpack_rule(json.loads(results[0].read_text()))
    x, w = np.asarray(rule['nodes']), np.asarray(rule['weights'])
    assert len(w) < len(rows)
    assert w.min() > 0 and se.bary(x).min() > 0
    assert cKDTree(x).query(x, k=2)[0][:, 1].min() > 1e-7
    assert atlas.moment_residual('tetra', 5, x, w) < 1e-12


class WeightHomotopyTests(unittest.TestCase):
    def test_positive_a4_orbit_removal(self):
        with tempfile.TemporaryDirectory() as tmp:
            check_removal(Path(tmp))


if __name__ == '__main__':
    unittest.main()
