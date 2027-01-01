import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from symmetric_embedding import is_symmetric_embedded, symmetric_embedding_errors
from rule_io import pack_rule


def square_pair():
    nodes = [[0., 0.], [.5, 0.], [-.5, 0.], [0., .5], [0., -.5],
             [.5, .5], [-.5, .5], [.5, -.5], [-.5, -.5]]
    return dict(domain="square", degree=5, points=len(nodes), dimension=2,
                nodes=nodes, weights=[1.] * len(nodes), embedding=dict(
                    degree=3, points=5, status="found", quality="PI",
                    weights=[[i, 1.] for i in range(5)]))


class SymmetricEmbedding(unittest.TestCase):
    def test_full_and_packed(self):
        rule = square_pair()
        self.assertTrue(is_symmetric_embedded(rule))
        self.assertTrue(is_symmetric_embedded(pack_rule(rule)))

    def test_lower_independent_weights(self):
        rule = square_pair()
        rule["embedding"]["weights"][1][1] = 2.
        self.assertEqual(symmetric_embedding_errors(rule),
                         ["symmetric embedded lower rule requires full Atlas symmetry"])

    def test_upper_forged_cache(self):
        rule = square_pair()
        rule["_symkey"] = "full"
        rule["symmetry"] = "full"
        rule["weights"][-1] = 2.
        self.assertEqual(symmetric_embedding_errors(rule),
                         ["symmetric embedded upper rule requires full Atlas symmetry"])

    def test_partial_valid_with_own_weights_and_extra_nodes(self):
        rule = square_pair()
        rule["embedding"]["weights"] = [[0, 2.]]
        rule["embedding"]["extra_nodes"] = [[.7, 0., 1.], [-.7, 0., 1.],
                                             [0., .7, 1.], [0., -.7, 1.]]
        self.assertTrue(is_symmetric_embedded(rule))
        rule["embedding"]["extra_nodes"][0][-1] = 2.
        self.assertFalse(is_symmetric_embedded(rule))

    def test_partial_asymmetric_extra_coordinate(self):
        rule = square_pair()
        rule["embedding"]["weights"] = [[0, 2.]]
        rule["embedding"]["extra_nodes"] = [[.7, 0., 1.], [-.7, 0., 1.],
                                             [0., .7, 1.], [0., -.8, 1.]]
        self.assertFalse(is_symmetric_embedded(rule))

    def test_invalid_claims(self):
        rule = square_pair()
        rule["embedding"]["status"] = "unavailable"
        self.assertFalse(is_symmetric_embedded(rule))
        rule = square_pair()
        rule["embedding"]["weights"][1][0] = 0
        self.assertFalse(is_symmetric_embedded(rule))
        rule = square_pair()
        rule["embedding"]["weights"][0][1] = 0.
        self.assertFalse(is_symmetric_embedded(rule))

    def test_disk_independent_even_dihedral_axes(self):
        # The lower D2 axes need not coincide with the upper D4 axes.
        rule = square_pair()
        rule["domain"] = "disk"
        rule["embedding"]["weights"] = [[0, 2.]]
        rule["embedding"]["extra_nodes"] = [[.6,.2,1.],[-.6,-.2,1.],
                                             [-.2,.6,1.],[.2,-.6,1.]]
        self.assertTrue(is_symmetric_embedded(rule))
