"""Theoretical densities of the round domains: constant on the torus surface, sqrt-like where there is a boundary."""
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# two nodes per domain and their densities up to a common factor
DOMAINS = {
    "ball": ([[0.6, 0, 0], [0, 0, 0.8]], [4, 3]),
    "shell": ([[0.6, 0, 0], [0, 0.9, 0]], [0.2, 0.2]),
    "torus": ([[3, 0, 0], [1, 0, 0]], [1, 1]),
    "cylinder": ([[0, 0, 0], [0.6, 0, 0.6]], [1, 0.64]),
    "cone": ([[0, 0, 0.5], [0.3, 0, 0.5]], [5, 4]),
}


class RoundDensityTests(unittest.TestCase):
    def test_family_checks_require_the_density(self):
        check = runpy.run_path(str(ROOT / "rules/atlas/asym/theoretical_weights/check.py"))["check"]
        for domain, (nodes, density) in DOMAINS.items():
            with self.subTest(domain=domain):
                check(dict(domain=domain, nodes=nodes, weights=[float(d) for d in density]))
                with self.assertRaisesRegex(ValueError, "incorrect theoretical weights"):
                    check(dict(domain=domain, nodes=nodes, weights=[density[0] * 1.1, density[1] * 0.9]))

    def test_family_filter_metadata(self):
        read = lambda family: json.loads(
            (ROOT / "rules/atlas/asym" / family / "family.json").read_text())["filter"]["weightsByDomain"]
        equal, theory = read("equal_weights"), read("theoretical_weights")
        self.assertEqual(theory["torus"], ["positive", "equal", "theoretical"])
        for domain in ("ball", "shell", "cylinder", "cone"):
            self.assertEqual(equal[domain], ["positive", "equal"])
            self.assertNotIn(domain, theory)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_frontend_density_and_formula(self):
        script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const DOM={ball:{},shell:{},torus:{},cylinder:{},cone:{}};
const lastCol=p=>p.at(-1);
eval(read('function inDomain(dm,p)', 'var last=0'));
eval(read('function theoDensity(', 'function renderTip('));
for (const [dom,nodes,density] of JSON.parse(process.argv[1])) {
  const ratio=theoDensity(dom,nodes[0])/theoDensity(dom,nodes[1]);
  assert.ok(Math.abs(ratio-density[0]/density[1])<1e-12,dom);
  const rule={pts:[nodes[0].concat(density[0]),nodes[1].concat(density[1])]};
  assert.ok(Math.abs(theoWeight(rule,dom,nodes[0])-density[0])<1e-12,dom);
  assert.strictEqual(theoFormula(dom)==='W/N',dom==='torus');
}
assert.strictEqual(theoDensity('cone',[.8,0,.2]),null);
"""
        cases = [[d, n, w] for d, (n, w) in DOMAINS.items()]
        subprocess.run(["node", "-e", script, json.dumps(cases)], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
