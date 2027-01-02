"""Numerical targets and the shared browser reference contract."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import efficiency_reference as e


class EfficiencyReferences(unittest.TestCase):
    def test_domain_dimensions_and_original_definition(self):
        self.assertEqual(e.dimension("sphere",21),484)
        self.assertEqual(e.dimension("sphere3",9),385)
        for dom,d in e.DIM.items():
            if dom not in e.SPHERE:
                self.assertEqual(e.dimension(dom,21),math.comb(21+d,d))
        value,kind=e.reference("sphere",21,0,1)
        self.assertAlmostEqual(value,484/3,places=8)
        self.assertEqual(kind,"mclaren")
        self.assertGreater(100*value/156,100)
        self.assertEqual(e.reference("sphere",21,1,0),e.reference("sphere",21,0,1))
        self.assertEqual(e.mathematical_reference("triangle",21,4,1),e.reference("triangle",21,0,1))
        self.assertAlmostEqual(e.reference("triangle",21,4,1)[0],86.02)

    def test_published_symmetric_and_equal_weight_estimates(self):
        self.assertEqual(e.reference("triangle",21,2,1),(85,"worku"))
        self.assertEqual(e.reference("square",21,2,1),(84,"zaidi"))
        self.assertEqual(e.reference("tetra",21,2,1),(472,"worku"))
        self.assertEqual(e.mathematical_reference("triangle",21,0,2),(471,"bernstein"))
        self.assertEqual(e.mathematical_reference("square",21,0,2),(261,"bernstein"))
        self.assertEqual(e.mathematical_reference("tetra",21,0,2),(3554,"bernstein"))
        self.assertEqual(e.mathematical_reference("cube",21,0,2),(1057,"bernstein"))
        self.assertEqual(e.reference("triangle",21,0,3),(126,"fixed"))
        self.assertEqual(e.reference("sphere",21,0,3),e.reference("sphere",21,0,2))
        self.assertEqual(e.reference("ball",21,2,3),e.reference("ball",21,2,2))
        self.assertEqual(e.reference("interval",21,5,1),(12,"boundary"))
        self.assertEqual(e.reference("triangle",21,5,3),(None,"incompatible"))
        self.assertGreater(e.reference("triangle",21,5,1)[0],85)

    def test_fixed_lower_envelope_factor_and_floor(self):
        for dom,q,g,w,expected in [
            ("sphere",21,4,1,484), ("disk",11,4,1,78),
            ("triangle",21,5,1,107), ("cube",21,5,1,1061),
            ("tetra",21,5,1,965), ("cube",21,0,2,2284),
            ("tetra",21,0,2,5545), ("sphere",21,0,2,232),
        ]:
            with self.subTest(dom=dom,g=g,w=w):
                value,kind,base,base_kind,factor=e.reference_details(dom,q,g,w)
                self.assertEqual(kind,"empirical")
                self.assertEqual((base,base_kind),e.mathematical_reference(dom,q,g,w))
                self.assertEqual(math.ceil(value-1e-10),expected)
                self.assertGreaterEqual(value,e.dimension(dom,q//2))
        self.assertEqual(e.reference("cube",3,0,2),e.mathematical_reference("cube",3,0,2))
        self.assertEqual(e.applicable_factor("cube",21,5,2),2.16)
        self.assertEqual(e.reference("triangle",21,5,3),(None,"incompatible"))

    def test_every_domain_and_filter_has_a_finite_or_explicitly_incompatible_target(self):
        data=e.build_tables({d:23 for d in e.DIM})
        for d,rows in data.items():
            self.assertEqual(len(rows),23)
            for row in rows:
                self.assertEqual(len(row),15)
                for entry in row:
                    val,kind=entry[:2]
                    if kind=="incompatible" or (kind=="embedded" and val is None):
                        self.assertIsNone(val)
                    else:
                        self.assertTrue(math.isfinite(val) and val>=1)

    @unittest.skipUnless(shutil.which("node"),"node not installed")
    def test_one_browser_reference_for_selected_filter(self):
        s=(ROOT/"site_template/index.html").read_text()
        helpers=s[s.index("function efficiencyReference("):s.index("function seriesOf(")]
        tables=e.build_tables({"sphere":21,"triangle":21,"square":21})
        script="""
const assert=require('assert');
const DOM={sphere:{dim:3},triangle:{dim:2},square:{dim:2}};
const ATLAS={efficiencyReferences:"""+json.dumps(tables)+"""};
const qualityForDomain=(x,d)=>({geometry:Math.min(x.geometry,d==='sphere'?4:5),weights:x.weights});
let quality={geometry:0,weights:1};
const t=String,fmt=String,dec=(n,d)=>n.toFixed(d),escA=String;
"""+helpers+"""
assert.equal(efficiencyReference('sphere',21).count,162);
assert.ok(Math.abs(efficiencyReference('sphere',21).value/156*100-103.4188)<.001);
quality={geometry:2,weights:1};
assert.equal(efficiencyReference('triangle',21).count,85);
assert.equal(efficiencyReference('square',21).count,84);
quality={geometry:0,weights:2};
assert.equal(efficiencyReference('triangle',21).count,575);
assert.equal(efficiencyReference('triangle',21).factor,1.22);
assert.ok(efficiencyRefCell('triangle',21).includes('575'));
quality={geometry:4,weights:1};
assert.equal(efficiencyReference('sphere',21).count,484);
assert.equal(efficiencyReference('triangle',21).count,87);
assert.ok(efficiencyRefText(efficiencyReference('sphere',21)).includes('effEmpiricalFactor'));
quality={geometry:0,weights:3};
assert.equal(efficiencyReference('triangle',21).count,126);
quality.geometry=5;
assert.equal(efficiencyReference('triangle',21).count,null);
assert.ok(efficiencyRefCell('triangle',21).includes('–'));
"""
        subprocess.run(["node","-e",script],check=True,cwd=ROOT)
if __name__=="__main__":
    unittest.main()
