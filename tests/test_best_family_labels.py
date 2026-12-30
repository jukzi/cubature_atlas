"""Best-rule family names, provenance text and translation integrity."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas


from rule_paths import family_directory

class BestFamilyLabelsTests(unittest.TestCase):
    def test_best_family_names_preserve_roles_and_constraints(self):
        families = [
            ("minimal_pointcount_for_degree_n_PI", "MPC", "pi", "PI", "Best PI", "Beste PI", "Лучшая PI", "最佳 PI"),
            ("minimal_pointcount_for_degree_n_PO", "MPC", "po", "PO", "Best PO", "Beste PO", "Лучшая PO", "最佳 PO"),
            ("minimal_fully_symmetric", "MSYM", "own", "PI", "Symmetric", "Symmetrisch", "Симметричные", "对称"),
        ]
        for family, tag, role, quality, en, de, ru, zh in families:
            with self.subTest(family=family):
                f = json.loads((family_directory(ROOT / "rules",family) / "family.json").read_text(encoding="utf8"))
                self.assertEqual((f["id"], f["tag"], f["role"], f["quality"]),
                                 (family, tag, role, quality))
                self.assertEqual(f["short"], {"en": en, "de": de, "ru": ru, "zh": zh})
                self.assertIn("literature", f["description"]["en"])
                self.assertIn("original source", f["description"]["en"])
                self.assertIn("Literatur", f["description"]["de"])
                self.assertIn("positive", f["description"]["en"].lower())
                if quality == "PO":
                    self.assertIn("outside the closed domain", f["description"]["en"])
                    self.assertIn("fewer nodes than the best PI rule", f["description"]["en"])
                elif family == "minimal_fully_symmetric":
                    self.assertIn("full domain symmetry", f["description"]["en"])
                    self.assertIn("closed domain", f["description"]["en"])
                else:
                    self.assertIn("closed domain", f["description"]["en"])

    def test_table_plot_and_rule_source_labels_and_translations(self):
        expected = {
            "en": ("Best PI", "Best PO"),
            "de": ("Beste PI", "Beste PO"),
            "ru": ("Лучшая PI", "Лучшая PO"),
            "zh": ("最佳 PI", "最佳 PO"),
        }
        texts = {lang: json.loads((ROOT / "i18n" / (lang + ".json")).read_text(encoding="utf8"))
                 for lang in expected}
        en = texts["en"]
        keys = ("colFound", "colOut", "legFound", "legOut", "srcFound", "srcOutB",
                "srcInfoOut", "srcInfoOutNone", "srcInfoFound", "srcNote")
        for lang, (pi, po) in expected.items():
            t = texts[lang]
            with self.subTest(lang=lang):
                self.assertEqual(t["colFound"], pi)
                self.assertEqual(t["srcFound"], pi)
                self.assertEqual(t["colOut"], po)
                self.assertEqual(t["srcOutB"], po)
                self.assertTrue(t["legFound"].startswith(pi))
                self.assertTrue(t["legOut"].startswith(po))
                self.assertIn("{n}", t["srcInfoOutNone"])
                if lang != "en":
                    for key in keys:
                        self.assertEqual(t["_source"][key], build_atlas.sha(json.dumps(
                            en[key], ensure_ascii=False, sort_keys=True)))
                    doc = (ROOT / "content" / lang / "documentation.html").read_text(encoding="utf8")
                    doc_en = (ROOT / "content" / "en" / "documentation.html").read_text(encoding="utf8")
                    self.assertTrue(doc.startswith("<!-- source: en/documentation.html source_hash: %s -->\n"
                                                   % build_atlas.sha(doc_en)))
        self.assertIn("literature", en["srcInfoFound"])
        self.assertIn("published", en["srcInfoOut"])
        self.assertIn("fewer nodes", en["srcInfoOut"])
        self.assertIn("literature", en["srcNote"])


if __name__ == "__main__":
    unittest.main()
