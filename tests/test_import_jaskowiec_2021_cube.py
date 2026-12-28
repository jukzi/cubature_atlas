"""Unit tests for code/import_jaskowiec_2021_cube.py and the JS21/JN21 cube families."""

import io
import json
import os
import sys
import tarfile
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(ROOT, "code")
TOOLS_DIR = os.path.join(ROOT, "tools")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import build_atlas
import import_jaskowiec_2021_cube as imp
from rule_io import unpack_rule


def _make_degree3_boundary_text():
    """Return the 6-node degree-3 octahedral cube rule (unit-sum weights)."""
    w = "0.16666666666666666666666666666666666666666666666666666666666666667"
    lines = [
        "1.0 0 0 " + w,
        "-1.0 0 0 " + w,
        "0 1.0 0 " + w,
        "0 -1.0 0 " + w,
        "0 0 1.0 " + w,
        "0 0 -1.0 " + w,
    ]
    return "\n".join(lines) + "\n"


def _make_degree1_centroid_text(use_commas=False):
    """Return the 1-node degree-1 centroid rule on [-1, 1]^3 with unit weight."""
    sep = ", " if use_commas else " "
    return sep.join(["0.0", "0.0", "0.0", "1.0"]) + "\n"


def _make_degree3_interior_text():
    """Return the 8-node tensor Gauss-Legendre degree-3 rule (unit-sum weights)."""
    c = "0.57735026918962576450914878050195745564760175127012687601860232648"
    w = "0.125"
    lines = []
    for sx in ("-", ""):
        for sy in ("-", ""):
            for sz in ("-", ""):
                lines.append("%s%s, %s%s, %s%s, %s" % (sx, c, sy, c, sz, c, w))
    return "\n".join(lines) + "\n"


def _add_bytes_to_tar(tar_obj, name, payload):
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tar_obj.addfile(info, io.BytesIO(payload))


class ImportJaskowiec2021CubeTests(unittest.TestCase):
    def test_parse_rule_text_whitespace_and_commas(self):
        X1, W1 = imp.parse_rule_text(_make_degree1_centroid_text(use_commas=False))
        X2, W2 = imp.parse_rule_text(_make_degree1_centroid_text(use_commas=True))
        np.testing.assert_allclose(X1, [[0.0, 0.0, 0.0]], atol=0.0)
        np.testing.assert_allclose(W1, [8.0], atol=0.0)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(W1, W2)

    def test_parse_rule_text_rejects_empty_and_bad_columns(self):
        with self.assertRaises(ValueError):
            imp.parse_rule_text("   \n\n")
        with self.assertRaises(ValueError):
            imp.parse_rule_text("0.0 0.0 1.0\n")

    def test_build_rule_validation_errors(self):
        # Node count mismatch
        with self.assertRaises(ValueError):
            imp.build_rule("nonsym", 1, 2, "cubature_hex_nsym_p1_n2.txt", _make_degree1_centroid_text())
        # Non-positive weight
        with self.assertRaises(ValueError):
            imp.build_rule("nonsym", 1, 1, "cubature_hex_nsym_p1_n1.txt", "0 0 0 -1.0\n")
        # Node outside cube
        with self.assertRaises(ValueError):
            imp.build_rule("nonsym", 1, 1, "cubature_hex_nsym_p1_n1.txt", "1.1 0 0 1.0\n")
        # Moment residual too large for degree 2 with centroid alone
        with self.assertRaises(ValueError):
            imp.build_rule("nonsym", 2, 1, "cubature_hex_nsym_p2_n1.txt", _make_degree1_centroid_text())

    def test_import_from_nested_tar_archive_skips_excluded_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            inner_sym = io.BytesIO()
            with tarfile.open(fileobj=inner_sym, mode="w:gz") as tar_in:
                _add_bytes_to_tar(
                    tar_in,
                    "cubatures_hex_sym_repository/cubature_hex_sym_p3_n6_expand.txt",
                    _make_degree3_boundary_text().encode("utf-8"),
                )
                _add_bytes_to_tar(
                    tar_in,
                    "cubatures_hex_sym_repository/._cubature_hex_sym_p3_n6_expand.txt",
                    b"appledouble",
                )
            inner_nsym = io.BytesIO()
            with tarfile.open(fileobj=inner_nsym, mode="w:gz") as tar_in:
                _add_bytes_to_tar(
                    tar_in,
                    "cubatures_hex_nsym_repository/cubature_hex_nsym_p1_n1.txt",
                    _make_degree1_centroid_text(use_commas=True).encode("utf-8"),
                )
                _add_bytes_to_tar(
                    tar_in,
                    "cubatures_hex_nsym_repository/cubature_hex_nsym_p3_n8.txt",
                    _make_degree3_interior_text().encode("utf-8"),
                )
            outer_path = os.path.join(tmp, "supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz")
            with tarfile.open(outer_path, mode="w:gz") as tar_out:
                _add_bytes_to_tar(
                    tar_out,
                    "cubatures_symm_repository_addendum.tar.gz",
                    inner_sym.getvalue(),
                )
                _add_bytes_to_tar(
                    tar_out,
                    "._cubatures_symm_repository_addendum.tar.gz",
                    b"appledouble",
                )
                _add_bytes_to_tar(
                    tar_out,
                    "cubatures_nsymm_repository_addendum.tar.gz",
                    inner_nsym.getvalue(),
                )
            out_root = os.path.join(tmp, "repo")
            sym_written = imp.import_variant(outer_path, "sym", out_root, write_families=True)
            self.assertEqual(sym_written, [])
            sym_all = imp.import_variant(outer_path, "sym", out_root, include_excluded=True)
            self.assertEqual(len(sym_all), 1)
            self.assertTrue(sym_all[0].endswith("CA-C3-03-6-PI-JS21.json"))

            nsym_written = imp.import_variant(outer_path, "nonsym", out_root, write_families=True)
            self.assertEqual(len(nsym_written), 2)
            with open(nsym_written[0], encoding="utf-8") as fh:
                rule = unpack_rule(json.load(fh))
            self.assertEqual(rule["id"], "CA-C3-01-1-PI-JN21")
            self.assertEqual(rule["family"], "jaskowiec_sukumar_2021_nonsym")
            self.assertEqual(rule["symmetry"], "full")
            self.assertEqual(rule["status"], "proposed")
            self.assertEqual(rule["weights"], [8.0])

    def test_import_from_extracted_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "extracted", "cubatures_hex_nsym_repository")
            os.makedirs(src_dir, exist_ok=True)
            with open(os.path.join(src_dir, "cubature_hex_nsym_p1_n1.txt"), "w", encoding="utf-8") as fh:
                fh.write(_make_degree1_centroid_text())
            out_root = os.path.join(tmp, "repo")
            written = imp.import_variant(os.path.join(tmp, "extracted"), "nonsym", out_root)
            self.assertEqual(len(written), 1)
            self.assertTrue(os.path.exists(written[0]))

    def test_repository_js21_and_jn21_families_present_and_accurate(self):
        expected_counts = {
            "jaskowiec_sukumar_2021": ("JS21", 9),
            "jaskowiec_sukumar_2021_nonsym": ("JN21", 17),
        }
        for fam_id, (tag, count) in expected_counts.items():
            fam_dir = os.path.join(ROOT, "rules", "literature", "3d", fam_id)
            with open(os.path.join(fam_dir, "family.json"), encoding="utf-8") as fh:
                meta = json.load(fh)
            self.assertEqual(meta["id"], fam_id)
            self.assertEqual(meta["tag"], tag)
            self.assertEqual(meta["role"], "literature")
            self.assertEqual(meta["quality"], "PI")
            self.assertEqual(meta["references"], [24])
            cube_dir = os.path.join(fam_dir, "cube")
            json_files = sorted(fn for fn in os.listdir(cube_dir) if fn.endswith(".json"))
            self.assertEqual(len(json_files), count)
            for fn in json_files:
                with open(os.path.join(cube_dir, fn), encoding="utf-8") as fh:
                    rule = unpack_rule(json.load(fh))
                X = np.array(rule["nodes"], dtype=float)
                W = np.array(rule["weights"], dtype=float)
                self.assertEqual(rule["family"], fam_id)
                self.assertEqual(rule["domain"], "cube")
                self.assertGreater(float(W.min()), 0.0)
                self.assertGreaterEqual(build_atlas.margin("cube", X), -build_atlas.INSIDE_TOL)
                self.assertLessEqual(build_atlas.moment_residual("cube", rule["degree"], X, W), 1e-12)


if __name__ == "__main__":
    unittest.main()
