"""The uniform-density round domains use the same family and frontend checks."""
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

DOMAINS = {
    "shell": [[0.6, 0, 0], [0.8, 0, 0]],
    "torus": [[3, 0, 0], [1, 0, 0]],
    "cylinder": [[0, 0, 0], [0.5, 0, 0.9]],
    "cone": [[0, 0, 0.25], [0.2, 0, 0.8]],
}


class UniformRoundDensityTests(unittest.TestCase):
    def test_family_checks_preserve_equal_weight_requirement(self):
        check = runpy.run_path(str(ROOT / "rules/atlas/asym/theoretical_weights/check.py"))["check"]
        for domain, nodes in DOMAINS.items():
            with self.subTest(domain=domain):
                check(dict(domain=domain, nodes=nodes, weights=[1.0, 1.0]))
                with self.assertRaisesRegex(ValueError, "incorrect theoretical weights"):
                    check(dict(domain=domain, nodes=nodes, weights=[1.1, 0.9]))

    def test_family_filter_metadata(self):
        for family in ("equal_weights", "theoretical_weights"):
            metadata = json.loads((ROOT / "rules/atlas/asym" / family / "family.json").read_text())
            for domain in DOMAINS:
                with self.subTest(family=family, domain=domain):
                    self.assertEqual(metadata["filter"]["weightsByDomain"][domain],
                                     ["positive", "equal", "theoretical"])

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_frontend_density_and_formula(self):
        script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const DOM={shell:{},torus:{},cylinder:{},cone:{}};
const lastCol=p=>p.at(-1);
eval(read('function inDomain(dm,p)', 'var last=0'));
eval(read('function theoDensity(', 'function renderTip('));
for (const [dom,point,outside] of [
  ['shell',[.6,0,0],[.1,0,0]],
  ['torus',[3,0,0],[2,0,0]],
  ['cylinder',[.5,0,.9],[0,0,1.1]],
  ['cone',[.2,0,.8],[.8,0,.2]],
]) {
  assert.strictEqual(theoDensity(dom,point),1);
  assert.strictEqual(theoDensity(dom,outside),null);
  assert.strictEqual(theoFormula(dom),'W/N');
  const rule={pts:[point.concat(2),point.concat(4)]};
  assert.strictEqual(theoWeight(rule,dom,point),3);
}
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
