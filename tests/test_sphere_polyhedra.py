"""Numerical family classification independent of coordinate-axis orientation."""

import itertools
import json
import shutil
import subprocess
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from atlas_symmetry import domain_maps, symmetry_key, symmetry_maps
from rule_paths import family_directory, family_rule_files
import family_checks
from rule_io import write_rule
from sphere_polyhedra import has_improper_symmetry


def normalized(x):
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=1)[:, None]


def rotation():
    q, _ = np.linalg.qr(np.array([[0.3, 0.6, 0.1], [0.2, -0.5, 0.9], [0.8, 0.1, 0.2]]))
    q[:, 0] *= np.linalg.det(q)
    return q


def tetrahedron():
    return normalized([[1, 1, 1], [-1, -1, 1], [1, -1, -1], [-1, 1, -1]])


def icosahedron():
    phi = (1 + np.sqrt(5)) / 2
    return normalized([np.roll([0, a, b * phi], i)
                       for a, b in itertools.product((-1, 1), repeat=2)
                       for i in range(3)])


def proper_octahedral_orbit():
    p = normalized([[1, 2, 4]])[0]
    return np.array([g @ p for g in domain_maps("sphere") if np.linalg.det(g) > 0])


def rule_for(x, family, degree, quality="PI", origin="literature"):
    tag = "PHS" if family == "polyhedra_symmetric" else "PHN"
    return dict(id=f"CA-S2-{degree:02}-{len(x)}-{quality}-{tag}", family=family,
                domain="sphere", dimension=3, degree=degree, points=len(x), quality=quality,
                origin=origin, source="Synthetic test geometry (not a literature submission)", reference=63,
                status="proposed", nodes=x.tolist(), weights=[4 * np.pi / len(x)] * len(x))


class SpherePolyhedraTests(unittest.TestCase):
    def test_platonic_symmetry_independent_of_orientation(self):
        for x in (tetrahedron(), np.vstack((np.eye(3), -np.eye(3))), icosahedron()):
            self.assertTrue(has_improper_symmetry(x, np.ones(len(x))))
            y = x @ rotation()
            self.assertTrue(has_improper_symmetry(y, np.ones(len(y))))
        # Ih is not the Atlas's coordinate-axis Oh "full" key, yet qualifies.
        ic = rule_for(icosahedron(), "polyhedra_symmetric", 5)
        self.assertNotEqual(symmetry_key("sphere", symmetry_maps(ic)), "full")
        self.assertTrue(has_improper_symmetry(ic["nodes"], ic["weights"]))

    def test_chiral_proper_rotations_not_improper(self):
        x = proper_octahedral_orbit()
        self.assertEqual(len(x), 24)
        self.assertFalse(has_improper_symmetry(x, np.ones(len(x))))
        self.assertFalse(has_improper_symmetry(x @ rotation(), np.ones(len(x))))
        y = np.vstack((x, -x))
        self.assertTrue(has_improper_symmetry(y @ rotation(), np.ones(len(y))))

    def test_weights_and_degenerate_sets(self):
        x = tetrahedron()
        self.assertFalse(has_improper_symmetry(x, [1, 2, 3, 4]))
        self.assertTrue(has_improper_symmetry(x, [1, 1, 3, 4]))
        self.assertTrue(has_improper_symmetry([[0, 0, 1], [0, 0, -1]], [1, 3]))
        self.assertTrue(has_improper_symmetry([[1, 0, 0], [0, 1, 0], [-1, 0, 0]], [1, 2, 3]))

    def test_actual_family_checks(self):
        # Exercise the unchanged Atlas numerical loader and actual family
        # checker with temporary synthetic rules. No permanent rule data.
        with tempfile.TemporaryDirectory() as tmp:
            cases = [("polyhedra_symmetric", tetrahedron() @ rotation(), 2),
                     ("polyhedra_symmetric", icosahedron(), 5),
                     ("polyhedra_nonsymmetric", proper_octahedral_orbit() @ rotation(), 3)]
            for family, x, degree in cases:
                folder = family_directory(ROOT / "rules", family)
                check = runpy.run_path(str(folder / "check.py"))["check"]
                data = rule_for(x, family, degree)
                path = Path(tmp) / (data["id"] + ".json")
                write_rule(path, data)
                family_checks.check_file(folder, path, check)
                data["origin"] = "found"
                with self.assertRaisesRegex(ValueError, "literature"):
                    check(data)
                data["origin"] = "literature"
                data["reference"] = 99999
                with self.assertRaisesRegex(ValueError, "individual published reference"):
                    check(data)
                data["reference"] = 63
                opposite = "polyhedra_nonsymmetric" if family == "polyhedra_symmetric" else "polyhedra_symmetric"
                other = runpy.run_path(str(family_directory(ROOT / "rules", opposite) / "check.py"))["check"]
                with self.assertRaisesRegex(ValueError, "orientation-reversing"):
                    other(data)


    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_individual_literature_citation(self):
        html = (ROOT / "site_template" / "index.html").read_text(encoding="utf8")
        fn = html[html.index("function selectLiterature("):
                  html.index("\nfunction rebuildColumns(", html.index("function selectLiterature("))]
        script = fn + r"""
const assert=require('assert');
const refs=[{n:63,y:'1963'},{n:66,y:'2024'},{n:70,y:'2000'}];
const familyRefs={PHS:[63,66],OLD:[70]};
const later={id:'cube-grid',deg:15,n:98,src:'PHS',reference:66,sym:['full',48,'Oh']};
const earlier={id:'earlier',deg:15,n:98,src:'OLD',sym:['full',48,'Oh']};
let selected=selectLiterature(15,[],[later],familyRefs,refs);
assert.deepStrictEqual(selected.refs,[66]);
assert.deepStrictEqual(selected.symRefs,[66]);
assert.strictEqual(selected.rule.id,'cube-grid');
selected=selectLiterature(15,[],[later,earlier],familyRefs,refs);
assert.deepStrictEqual(selected.refs,[70]);
assert.strictEqual(selected.rule.id,'earlier');
"""
        subprocess.run(["node", "-e", script], check=True)

    def test_individual_reference_in_payload(self):
        from unittest.mock import patch
        import build_atlas as atlas

        f = json.loads((ROOT / "rules/literature/2d/sphere/sym/bellet_brachet_croisille_2022/family.json").read_text())
        r = rule_for(tetrahedron(), f["id"], 2)
        r.update(reference=66, _q="PI", _bc=None, _rec=None, symmetry="demi")
        f["rules"] = [r]
        with patch.object(atlas, "load_json", side_effect=[[], {"domains": {}}]), \
                patch.object(atlas, "max_degree", return_value=2), \
                patch.object(atlas, "stored_legendre", return_value={}):
            payload = atlas.payload([f], {}, {}, {}, "en")
        self.assertEqual(payload["families"][0]["rules"]["sphere"][0]["reference"], 66)


if __name__ == "__main__":
    unittest.main()
