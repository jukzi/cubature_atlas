"""The signed-permutation prefilter must preserve the complete map list."""
import pathlib
import sys
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
import atlas_symmetry as sym


def reference_maps(rule):
    x = np.asarray(rule['nodes'], dtype=float)
    w = np.asarray(rule['weights'], dtype=float)
    sc = 1e3 / max(float(np.abs(w).max()), 1e-300)
    z0 = sym.sorted_rows(np.c_[x, w * sc])
    return [g for g in sym.domain_maps(rule['domain'])
            if np.abs(sym.sorted_rows(np.c_[sym.map_nodes(rule['domain'], g, x), w * sc]) - z0).max() < 1e-5]


class SymmetryAnchorTest(unittest.TestCase):
    def test_signed_maps_match_reference(self):
        rng = np.random.default_rng(16)
        orbit = np.array([g @ [.1, .2, .3, .4] for g in sym.domain_maps('tesseract')])
        random_nodes = rng.normal(size=(100, 4))
        ties = rng.choice([-.10000049, -.1000005, -.10000051, 0., .10000049, .1000005, .10000051], size=(100, 4))
        for domain in ('tesseract', 'hyperball', 'sphere3', 'hyperspace_gauss'):
            for x, w in [(orbit, np.ones(len(orbit))), (random_nodes, rng.uniform(-1, 1, len(random_nodes))),
                         (np.vstack([random_nodes, -random_nodes]), np.ones(2 * len(random_nodes))),
                         (ties, rng.choice([.1, .1000000001, .2], len(ties))),
                         (orbit + rng.normal(0, 1e-7, orbit.shape), np.ones(len(orbit)))]:
                order = rng.permutation(len(x))
                rule = {'domain': domain, 'nodes': x[order].tolist(), 'weights': w[order].tolist()}
                with self.subTest(domain=domain, nodes=len(x)):
                    np.testing.assert_array_equal(sym.symmetry_maps(rule), reference_maps(rule))

    def test_nonfinite_inputs_keep_original_comparison(self):
        x = np.arange(256, dtype=float).reshape(64, 4) / 256
        w = np.ones(64)
        for arr, index in ((x, (0, 0)), (w, 0)):
            old = arr[index]
            arr[index] = float('nan')
            rule = {'domain': 'tesseract', 'nodes': x.tolist(), 'weights': w.tolist()}
            np.testing.assert_array_equal(sym.symmetry_maps(rule), reference_maps(rule))
            arr[index] = old
