"""Regression: dynamic disk symmetry keys in the rule comparison."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DiskComparisonTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_degree_15_rabinowitz_richter_comparison(self):
        script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
eval(html.split('\n').find(line=>line.startsWith('function syDiskSpec(')));
eval(read('function comparisonSymmetry(', 'function renderComparison('));
// Unlike polytope symmetry maps, disk keys are supplied by the catalog.
const SY_GEN={disk:{}};
const SY_KEYS={disk:['none','d1','c2','d2','c3','d3','c4','d4','d8']};
const pair=[
  'rules/atlas/sym/PI/disk/CA-B2-15-44-PI-MSYM.json',
  'rules/literature/2d/disk/sym/rabinowitz_richter_1969/CA-B2-15-44-PI-RR.json'
].map(path=>JSON.parse(fs.readFileSync(path,'utf8')));
assert.deepStrictEqual(pair.map(r=>r.symmetry),['d4','d4']);
const rows=comparisonSymmetryRows('disk');
assert.deepStrictEqual(rows.map(x=>x.label),['D1','C2','D2','C3','D3','C4','D4','D8']);
assert.deepStrictEqual(rows.map(({key})=>pair.map(r=>comparisonSymmetry('disk',r.symmetry,key))),
  [[true,true],[true,true],[true,true],[false,false],[false,false],[true,true],[true,true],[false,false]]);
assert.strictEqual(comparisonSymmetryWinner('disk','d4','d4'),null);
assert.strictEqual(comparisonSymmetryWinner('disk','d4','d2'),0);
assert.strictEqual(comparisonSymmetry('disk','c4','d2'),false);
assert.strictEqual(comparisonSymmetry('disk','c4','c2'),true);
assert.strictEqual(comparisonSymmetry('disk','none','d2'),false);
assert.strictEqual(comparisonSymmetry('disk','d3','d2'),false);
assert.strictEqual(comparisonSymmetry('disk','d6','d3'),true);
assert.strictEqual(comparisonSymmetry('disk','d6','c3'),true);
assert.strictEqual(comparisonSymmetry('disk','d6','unknown'),false);
assert.strictEqual(comparisonSymmetry('sphere3','none','full'),false);
assert.strictEqual(comparisonSymmetry('sphere3','full','full'),true);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
