"""Contracts for the narrowly scoped NI/NO ID migration."""
import json
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas as atlas
import prepare_pr_rules as prep
from rule_io import content_sha
from rule_paths import negative_name_variants, compatible_family_tag, share_family_tag, equivalent_rule_paths


class NegativeTagsTest(unittest.TestCase):
    family = "minimal_pointcount_for_degree_n_NO"
    old = "rules/atlas/asym/NO/square/CA-C2-01-3-NO-MPCNO.json"
    new = "rules/atlas/asym/NO/square/CA-C2-01-3-NO-MPC.json"

    def test_scoped_spellings(self):
        for prefix, tag in (("minimal", "MPC"), ("symmetric", "SMPC")):
            for quality in ("NI", "NO"):
                family = f"{prefix}_pointcount_for_degree_n_{quality}"
                short = f"CA-C2-03-5-{quality}-{tag}-a.json"
                long = short.replace(f"-{tag}-a", f"-{tag}{quality}-a")
                self.assertEqual(negative_name_variants(long, family), (short, long))
                self.assertEqual(negative_name_variants(short, family), (short, long))
                self.assertTrue(compatible_family_tag(family, quality, tag+quality, tag))
                self.assertFalse(compatible_family_tag(family, quality, tag+"PI", tag))
                self.assertEqual(negative_name_variants(long, "equal_weights"), (long,))
        for name in ("CA-C2-03-5-PO-SMPCPO.json", "CA-C2-03-5-PI-MPC.json",
                     "CA-C2-03-5-NI-MPCNO.json", "CA-C2-03-5-NI-DU.json"):
            self.assertEqual(negative_name_variants(name), (name,))
        self.assertTrue(share_family_tag("MPC", self.family, "minimal_pointcount_for_degree_n_PI"))
        self.assertFalse(share_family_tag("MPC", self.family, "other"))
        self.assertIn(self.new, equivalent_rule_paths(self.old))

    def test_duplicate_aliases_are_rejected(self):
        atlas.errors.clear()
        rules = [{"id": Path(name).stem, "_path": name} for name in (self.old, self.new)]
        atlas.check_unique([{"id": self.family, "rules": rules}])
        self.assertEqual(len(atlas.errors), 1)
        atlas.errors.clear()

    def fixture(self):
        raw = ('{\n "id": "'+Path(self.old).stem+'",\n "family": "'+self.family+'",\n'
               ' "domain": "square",\n "degree": 1,\n "quality": "NO",\n "status": "proven",\n'
               ' "nodes": [[0.0000,0.0,4e0],[2.0,0.000,1],[-2.0,0.0,-1]],\n'
               ' "reproduce": {"command": "old historical filename '+Path(self.old).stem+'"}\n}\n')
        proof = json.dumps(dict(id=Path(self.old).stem, file=self.old, quality="NO",
                                sha=content_sha(raw), ok_stored=True, ok_exist=True,
                                exist={"quality_proved": "NO"}), indent=1)+"\n"
        return raw, proof

    def test_rename_checks_exact_trusted_bytes(self):
        raw, proof = self.fixture()
        new_raw, new_proof = prep.negative_tag_rename_texts(raw, proof, self.old, self.new)
        self.assertEqual(content_sha(raw), content_sha(new_raw))
        self.assertEqual(json.loads(raw)["reproduce"], json.loads(new_raw)["reproduce"])
        self.assertEqual(json.loads(new_proof)["file"], self.new)
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp, self.new)
            dst.parent.mkdir(parents=True)
            dst.write_text(new_raw)
            dst.with_suffix(".proof").write_text(new_proof)

            def base(_base, path, *, aliases=True):
                self.assertFalse(aliases)
                if path == self.old:
                    return raw
                if path == self.old[:-5]+".proof":
                    return proof
                raise subprocess.CalledProcessError(1, ["git", "show"])
            with patch.object(prep, "ROOT", tmp), patch.object(prep, "base_file", side_effect=base):
                self.assertTrue(prep.trusted_negative_tag_rename(dst, "main"))
                dst.write_text(new_raw.replace("0.0000", "0.000"))
                self.assertFalse(prep.trusted_negative_tag_rename(dst, "main"))
                dst.write_text(new_raw)
                dst.with_suffix(".proof").write_text(new_proof.replace('"ok_exist": true', '"ok_exist": false'))
                self.assertFalse(prep.trusted_negative_tag_rename(dst, "main"))
                dst.with_suffix(".proof").write_text(new_proof)
                Path(tmp, self.old).write_text(raw)
                self.assertFalse(prep.trusted_negative_tag_rename(dst, "main"))

    def test_mismatch_and_unproven_rejected(self):
        raw, proof = self.fixture()
        with self.assertRaises(ValueError):
            prep.negative_tag_rename_texts(raw, proof.replace('"ok_exist": true', '"ok_exist": false'), self.old, self.new)
        with self.assertRaises(ValueError):
            prep.negative_tag_rename_texts(raw, proof, self.old, self.new.replace("/NO/", "/NI/"))

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_browser_id_alias_uses_existing_rule(self):
        html = (ROOT / "site_template/index.html").read_text(encoding="utf8")
        helper = html[html.index("function compatibleRuleId"):html.index("function readQuality")]
        js = r"""
const assert=require('assert');
const f={id:'minimal_pointcount_for_degree_n_NO',rules:{square:[{id:'CA-C2-01-3-NO-MPC'}]}};
const ATLAS={families:[f]},ALL_FAMILY_RULES=new Map([[f,f.rules]]);
eval(process.argv[1]);
assert.strictEqual(compatibleRuleId('CA-C2-01-3-NO-MPCNO','square'),'CA-C2-01-3-NO-MPC');
assert.strictEqual(compatibleRuleId('CA-C2-01-3-NO-MPCNI','square'),'CA-C2-01-3-NO-MPCNI');
assert.strictEqual(compatibleRuleId('CA-C2-01-3-PO-MPC','square'),'CA-C2-01-3-PO-MPC');
f.rules.square[0].id='CA-C2-01-3-NO-MPCNO';
assert.strictEqual(compatibleRuleId('CA-C2-01-3-NO-MPC','square'),'CA-C2-01-3-NO-MPCNO');
"""
        subprocess.run(["node", "-e", js, helper], check=True)

    def test_404_router_alias_points_to_actual_file(self):
        families = [{"id": self.family, "role": "own", "rules": [
            {"id": Path(self.new).stem, "domain": "square", "_path": str(ROOT / self.new)}
        ]}]
        page = atlas.render_404(families)
        import re
        paths = json.loads(re.search(r"var RULE_PATHS=(.*);", page).group(1))
        self.assertEqual(paths[Path(self.old).stem], self.new.removeprefix("rules/"))
        self.assertEqual(paths[Path(self.new).stem], self.new.removeprefix("rules/"))
