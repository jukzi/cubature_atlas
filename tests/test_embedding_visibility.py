"""Do not display failed embedding searches as rule properties."""
import os
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@unittest.skipUnless(shutil.which('node'), 'node not installed')
class EmbeddingVisibilityTests(unittest.TestCase):
    def test_only_found_embeddings_are_rendered(self):
        script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const st={dom:'triangle',n:7,src:'found'},quality={geometry:2};
const DOM={triangle:{low:[0,0,0,0,0,0,12]}};
const fmt=v=>String(v),t=k=>k,escA=String,exactView=()=>null,efficiencyReference=()=>({count:13});
const ruleCost=r=>quality.geometry===3?r.embedding?.evaluations??r.n:r.n;
eval(read('function embeddingStatusLabel(', 'function comparisonDelta('));
eval(read('function hasEmbeddedView(', 'function embeddedViewRule('));
eval(read('function embeddedViewLabel(', 'function upperViewRule('));
eval(read('function rowFacts(', '/* weight histogram'));
const upper={n:13,deg:7};
const missing=[undefined,{status:'not_applicable'}, {status:'unavailable',degree:5},
  {status:'no_reduction',degree:5,points:13}].map(embedding=>({...upper,embedding}));
const found={...upper,embedding:{status:'found',certified:true,degree:5,points:7,shared:6,extra:1,evaluations:14}};
const base=rowFacts(upper);
assert(base.includes('>0</b><span>Δ')); // selected rule is available even when Best PI is filtered out
assert(rowFacts({...upper,n:11}).includes('>−2</b><span>Δ'));
assert(rowFacts({...upper,n:15}).includes('>+2</b><span>Δ'));
for(const r of missing){
  assert.strictEqual(rowFacts(r),base);
  for(const key of ['embeddedDegree','embeddedPoints','embeddedShared','embeddedExtra','embeddedEval'])
    assert.strictEqual(comparisonNumbers(st.dom,r)[key],undefined);
}
assert.strictEqual(rowFacts(found),base);
quality.geometry=3;
assert(rowFacts(found).includes('>+1</b><span>Δ')); // union evaluation count, including lower-only points
assert.ok(rowFacts(found).includes('class=\"embedded-toggle\"'));
assert.ok(rowFacts(found).includes('inactive\" data-number=\"7\"'));
st.embeddedLow=true;assert.ok(rowFacts(found).includes('inactive\" data-number=\"13\"'));
assert.ok(!rowFacts(found).includes('embeddedLowNodes'));
assert.strictEqual((rowFacts(found).match(/class="fact"/g)||[]).length,4);
assert.strictEqual(rowFacts(missing[3]),base);
quality.geometry=2;
assert.strictEqual(comparisonNumbers(st.dom,found).embeddedEval,14);
assert.strictEqual(comparisonNumbers(st.dom,found).embeddedPoints,7);
// Exercise the actual comparison's conditional row-rendering block.
const body=read('  if(quality.geometry===3&&pair.some(item=>item.rule.embedding', "  numeric('cmpInterpolationDegree'");
const compare=new Function('pair','numeric','metric','quality','values','embeddingStatusLabel',body);
function rows(a,b){
  let out={};
  compare([a,b].map(rule=>({rule})),label=>out[label]=true,
    (label,fn)=>out[label]=[fn(a),fn(b)],quality,[a,b].map(r=>comparisonNumbers(st.dom,r)),embeddingStatusLabel);
  return out;
}
assert.deepStrictEqual(rows(found,found),{});
quality.geometry=3;
assert.deepStrictEqual(rows(missing[2],missing[3]),{});
assert.deepStrictEqual(rows(found,missing[3]).embeddedValidation,['embeddedCertified','—']);
assert.ok(rows(found,missing[3]).embeddedLowNodes);
"""
        subprocess.run(['node', '-e', script], cwd=ROOT, check=True)
