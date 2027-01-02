"""Generic projective certificates: exact identity, matching and fail-closed dispatch."""
from copy import deepcopy
from fractions import Fraction as F
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from projective_sphere_proof import MODE, TYPE, prove
from rule_io import content_sha
from verify_rigorous import check_rule, verdict


def q(value):
    return "q:" + str(value)


def fixture():
    # 12 projective representatives of the 24-cell. Scaled by sqrt(2),
    # their quartic identity has coefficient 1/24 per form:
    # sum_{i<j} ((x_i+x_j)^4 + (x_i-x_j)^4) = 6 ||x||^4.
    forms, rows = [], []
    for i, j in itertools.combinations(range(4), 2):
        for sign in (-1, 1):
            v = [0]*4
            v[i] = 1
            v[j] = sign
            forms.append({"coordinates": [[q(0), q(x)] for x in v],
                          "coefficient": [q(F(1,24)), q(0)]})
            node = [x/math.sqrt(2) for x in v]
            for s in (-1, 1):
                rows.append([s*x for x in node] + [math.pi**2/12])
    return {"id": "test", "domain": "sphere3", "dimension": 4,
            "degree": 5, "points": len(rows), "quality": "PI", "nodes": rows,
            "projective_sphere_witness": {"type": TYPE, "radicands": [[q(2)]], "forms": forms}}


def check(rule):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"test.json"
        path.write_text(json.dumps(rule))
        return check_rule(path)


class ProjectiveCertificateTests(unittest.TestCase):
    def test_exact_design_and_reordered_rows(self):
        r = fixture()
        r["nodes"].reverse()
        result = check(r)
        self.assertEqual(verdict(result), (True, True))
        self.assertEqual(result["exist"]["mode"], MODE)
        self.assertTrue(result["exist"]["dist"] < 1e-12)

    def test_wrong_form_coefficients_and_coordinates(self):
        for target in ("coefficient", "coordinates"):
            r = fixture()
            form = r["projective_sphere_witness"]["forms"][0]
            if target == "coefficient":
                form["coefficient"][0] = q(F(1,25))
            else:
                form["coordinates"][0][1] = q(2)
            result = check(r)
            self.assertFalse(verdict(result)[1])
            self.assertEqual(result["exist"]["mode"], MODE)

    def test_degree_and_radicand(self):
        r = fixture()
        r["degree"] = 7
        self.assertFalse(verdict(check(r))[1])
        r = fixture()
        r["projective_sphere_witness"]["radicands"][0][0] = q(-2)
        self.assertFalse(verdict(check(r))[1])

    def test_malformed_fails_closed_even_when_stock_template_is_valid(self):
        for witness in (None, {}, {"type": TYPE, "radicands": [], "forms": []}):
            r = fixture()
            r["projective_sphere_witness"] = witness
            result = check(r)
            self.assertFalse(verdict(result)[1])
            self.assertEqual(result["exist"]["mode"], MODE)
        r = fixture()
        r["projective_sphere_witness"]["forms"][0]["coefficient"][1] = 0
        self.assertFalse(verdict(check(r))[1])

    def test_stored_data_distance_and_duplicates(self):
        r = fixture()
        Xq = [tuple(F(x) for x in row[:-1]) for row in r["nodes"]]
        Wq = [F(1,24)]*len(Xq)
        witness = r["projective_sphere_witness"]
        w = Wq.copy()
        w[0] += F(1,10**10)
        self.assertFalse(prove(5, Xq, w, witness)["proved"])
        x = Xq.copy()
        x[0] = (x[0][0]+F(1,10**10),)+x[0][1:]
        self.assertFalse(prove(5, x, Wq, witness)["proved"])
        x = Xq.copy()
        x[0] = x[1]
        self.assertFalse(prove(5, x, Wq, witness)["proved"])
        self.assertFalse(prove(5, Xq[:-2], Wq[:-2], witness)["proved"])
        duplicate = deepcopy(witness)
        duplicate["forms"][1] = deepcopy(duplicate["forms"][0])
        self.assertFalse(prove(5, Xq, Wq, duplicate)["proved"])

    def test_hash_binds_exact_witness_and_rejects_numeric_substitute(self):
        r = fixture()
        original = content_sha(json.dumps(r))
        wr = r["projective_sphere_witness"]["forms"][0]["coefficient"]
        wr[1] = 0
        self.assertNotEqual(original, content_sha(json.dumps(r)))
        self.assertFalse(verdict(check(r))[1])
        wr[1] = q(0)
        self.assertEqual(original, content_sha(json.dumps(r)))
        del r["projective_sphere_witness"]
        self.assertNotEqual(original, content_sha(json.dumps(r)))
        self.assertEqual(verdict(check(r)), (True, True))

    def test_wrong_domain_fails(self):
        r = fixture()
        r["domain"] = "hyperball"
        with self.assertRaisesRegex(ValueError, "only valid on sphere3"):
            check(r)


if __name__ == "__main__":
    unittest.main()
