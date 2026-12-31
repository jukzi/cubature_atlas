"""Objective, per-metric comparison winners with no arbitrary total ordering."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]

@unittest.skipUnless(shutil.which("node"), "node not installed")
class ComparisonWinners(unittest.TestCase):
    def test_gold_trophies_reserve_shared_trailing_space(self):
        page=(ROOT / "site_template/index.html").read_text(encoding="utf8")
        self.assertIn("--cmp-trophy-gold:#b8860b", page)
        self.assertIn("--cmp-trophy-gold:#ffd166", page)
        # Both data and header cells get the same gutter, even for ties.
        self.assertIn(".cmp-results :is(td,thead th):is(:nth-child(2),:nth-child(3)){position:relative;padding-inline-end:calc(var(--cmp-cell-inline) + var(--cmp-trophy-width))}", page)
        style=page.split("#comparison .cmp-winner{",1)[1].split("}",1)[0]
        self.assertIn("position:absolute",style)
        self.assertIn("inset-inline-end:var(--cmp-cell-inline)",style)
        self.assertIn("color:var(--cmp-trophy-gold)",style)
        self.assertNotIn("margin-inline-start",style)
        self.assertIn(".cmp-winner svg{display:block;inline-size:1em;block-size:1em;margin-inline:auto}",page)
        en=json.loads((ROOT / "i18n/en.json").read_text(encoding="utf8"))
        digest=hashlib.sha256(json.dumps(en["cmpWinnerLegend"], ensure_ascii=False,
                                        sort_keys=True).encode("utf8")).hexdigest()[:16]
        for lang in ("en", "de", "ru", "zh"):
            texts=json.loads((ROOT / ("i18n/"+lang+".json")).read_text(encoding="utf8"))
            self.assertTrue(texts["cmpWinnerLegend"].startswith("🏆"))
            self.assertNotIn("★", texts["cmpWinnerLegend"])
            if lang!="en":
                self.assertEqual(texts["_source"]["cmpWinnerLegend"],digest)

    def test_numeric_quality_symmetry_and_trophy(self):
        script=r"""
const fs=require('fs'), assert=require('assert'),html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
eval(html.split('\n').find(line=>line.startsWith('function dot3(')));
eval(read('var SY_SQ3=','var SY_FIG='));
eval(read('function comparisonSymmetry(','function comparisonHint('));
assert.strictEqual(comparisonNumericWinner(8,10,-1),0);
assert.strictEqual(comparisonNumericWinner(10,8,-1),1);
assert.strictEqual(comparisonNumericWinner(8,10,1),1);
assert.strictEqual(comparisonNumericWinner(10,8,1),0);
for(const [a,b,d] of [[1,1,1],[1,1+Number.EPSILON,-1],[undefined,1,1],[1,Infinity,-1],[3,4,0]])assert.strictEqual(comparisonNumericWinner(a,b,d),null);
assert.strictEqual(comparisonBooleanWinner(true,false),0);
assert.strictEqual(comparisonBooleanWinner(false,true),1);
assert.strictEqual(comparisonBooleanWinner(false,false),null);
assert.strictEqual(comparisonBooleanWinner(true,'—'),null);
assert.strictEqual(comparisonQualityWinner('PI','PO'),0);
assert.strictEqual(comparisonQualityWinner('NI','PI'),1);
assert.strictEqual(comparisonQualityWinner('NO','PI'),1);
assert.strictEqual(comparisonQualityWinner('NI','PO'),null);
assert.strictEqual(comparisonQualityWinner('PO','NI'),null);
assert.strictEqual(comparisonQualityWinner(null,'PI'),null);
assert.strictEqual(comparisonQualityWinner('PI','PI'),null);
assert.strictEqual(comparisonQuality('square',{q:'PI'}),'PI');
assert.strictEqual(comparisonQuality('square',{missing:true,q:'PI'}),null);
assert.strictEqual(comparisonQuality('square',{}),null);
assert.strictEqual(comparisonSymmetryWinner('square','full','chiral'),0);
assert.strictEqual(comparisonSymmetryWinner('square','central','chiral'),1);
assert.strictEqual(comparisonSymmetryWinner('square','mirror','chiral'),null);
assert.strictEqual(comparisonSymmetryWinner('triangle','chiral','mirror'),null);
assert.strictEqual(comparisonSymmetryWinner('disk','d6','c3'),0);
assert.strictEqual(comparisonSymmetryWinner('disk','c6','d3'),null);
assert.strictEqual(comparisonSymmetryWinner('disk','d4','d6'),null);
assert.strictEqual(comparisonSymmetryWinner('disk','c3','d6'),1);
assert.strictEqual(comparisonSymmetryWinner('tesseract','none','full'),1);
assert.strictEqual(comparisonSymmetryWinner('tesseract',null,'full'),null);
const t=k=>k, document={createElement(){return {attrs:{},setAttribute(k,v){this.attrs[k]=v;}}}};
const cell=()=>({children:[],append(x){this.children.push(x)}});
const row={cells:[cell(),cell(),cell(),cell()]};
comparisonMarkWinner(row,null);
assert(row.cells.every(c=>c.children.length===0));
comparisonMarkWinner(row,1);
assert.equal(row.cells[2].children.length,1);
const trophy=row.cells[2].children[0];
assert.equal(trophy.className,'cmp-winner');
assert.ok(trophy.innerHTML.includes('<svg viewBox="0 0 16 16" aria-hidden="true"'));
assert.ok(trophy.innerHTML.includes('fill="currentColor"'));
assert.ok(trophy.innerHTML.includes('stroke="currentColor"'));
assert.ok(trophy.innerHTML.includes('M4 2h8v4'));
assert.ok(!trophy.innerHTML.includes('★'));
assert.equal(trophy.attrs['aria-label'],'cmpWinner');
assert.equal(trophy.title,'cmpWinner');
assert.equal(trophy.attrs.role,'img');
assert.equal(row.cells[1].children.length,0);
assert.equal(row.cells[3].children.length,0);
assert(html.includes("numeric('rpPoints','count','',false,-1)"));
assert(html.includes("numeric('embeddedEvaluations','embeddedEval','',false,provedPair?-1:0)"));
assert(html.includes("numeric('embeddedLowNodes','embeddedPoints','',false,provedPair?-1:0)"));
assert(html.includes("numeric('embeddedExtra','embeddedExtra','',false,provedPair?-1:0)"));
assert(html.includes("numeric('cmpInterpolationDegree','interpolationDegree','',false,1)"));
assert(html.includes("numeric('cmpInterpolationCondition','interpolationCondition','',false,-1)"));
assert(html.includes("numeric('cmpMin','min','',true,1)"));
assert(html.includes("numeric('cmpDist','distance','°')"));
assert(html.includes("comparisonSymmetryWinner(st.dom,...comparisonRules.map"));
assert(html.includes("symHref(st.dom,[key]),comparisonBooleanWinner"));
"""
        subprocess.run(["node","-e",script],cwd=ROOT,check=True)
