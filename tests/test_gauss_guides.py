"""Gauss-guide preference survives round-domain switches without drawing there."""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("node"), "node not installed")
class GaussGuideTests(unittest.TestCase):
    def test_domain_switch_and_url_preference(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');
const read=(a,b)=>{let i=html.indexOf(a),j=html.indexOf(b,i);assert.ok(i>=0&&j>i,a);return html.slice(i,j);};
const extract=read('var URLTOG=', ',URLDEF=')+';'+read('function gaussGuidesAvailable(', 'function shellGuideLevels(')+read('function refresh(', "window.addEventListener('resize'")+
 read('function compatibleRuleId(', 'function readQuality(')+read('function urlRead(', '// Use real anchors and native browser navigation');
assert.ok(read('function drawRuleCanvas(', 'function inDomain(').includes('drawRuleGaussGuides(ctx,proj,r,O);'));
new Function('assert',extract+`
var DOM={interval:{dim:1},triangle:{dim:2},square:{dim:2},disk:{dim:2},sphere:{dim:3},ball:{dim:3},cube:{dim:3},tetra:{dim:3},prism:{dim:3},pyramid:{dim:3},hyperball:{dim:4},sphere3:{dim:4},tesseract:{dim:4}};
var st={dom:'triangle',n:5,guides:false,sym:false,mode:'abs',fn:'test',hide:{},src:'found'},workspace='views';
var ATLAS={families:[]},ALL_FAMILY_RULES=new Map();
var location={search:''},document={querySelectorAll:()=>[]},comparisonPhase4=0,dataDomain=null;
var URLDEF={dom:'triangle',n:5,mode:'abs',fn:'test',tog:Object.fromEntries(URLTOG.map(k=>[k,st[k]])),exauto:false,drill:false},LANG='en',URLL={en:'https://example.test/'},quality={geometry:2,weights:1};
var urlDefSrc=()=> 'found',srcCode=()=> 'npi',isF=()=>false,storedSelection=()=>null,FNL=()=>['test'],ruleAt=()=>true,exV={auto:false},DRILL={on:false};
function restoreGuideURL(q){location.search='?'+q.toString();urlRead();}
var elements={},$=id=>elements[id]||(elements[id]={style:{},setAttribute(k,v){this[k]=String(v);}});
var noop=()=>{},renderQualityControls=noop,syncRotation4=noop,MX=()=>10,EXMX=()=>10,ensurePts=noop,buildTabs=noop,legend=noop,table=noop,chart=noop,fnButtons=noop,viewer=noop,exChart=noop,renderSym=noop,renderIdeas=noop,renderComparison=noop;
var calls=[],drawTriangleGuides=()=>calls.push('triangle'),drawSquareCornerGuides=()=>calls.push('square'),drawShellGuides=(a,b,c,dom)=>calls.push(dom);
const excluded=['sphere','disk','ball','hyperball'];
restoreGuideURL(new URLSearchParams('guides=1'));
assert.strictEqual(new URL(urlState()).searchParams.get('guides'),'1');
assert.strictEqual(st.guides,true);
for(const dom of excluded){
 st.dom=dom;refresh();assert.strictEqual($('#b-guides').hidden,true);
 drawRuleGaussGuides(null,null,{deg:5},false);
 assert.strictEqual(calls.length,0);assert.strictEqual(st.guides,true);
}
for(const dom of ['triangle','square','cube','tetra','prism','pyramid']){
 st.dom=dom;refresh();assert.strictEqual($('#b-guides').hidden,false);
 drawRuleGaussGuides(null,null,{deg:5},false);
 assert.strictEqual(calls.at(-1),dom);assert.strictEqual(st.guides,true);
}
for(const dom of ['interval','sphere3','tesseract']){
 st.dom=dom;refresh();assert.strictEqual($('#b-guides').hidden,true);
 const n=calls.length;drawRuleGaussGuides(null,null,{deg:5},false);assert.strictEqual(calls.length,n);
}
st.dom='sphere';restoreGuideURL(new URLSearchParams('guides=0'));refresh();
st.dom='square';refresh();const n=calls.length;drawRuleGaussGuides(null,null,{deg:5},false);
assert.strictEqual(calls.length,n);assert.strictEqual(st.guides,false);
assert.strictEqual(new URL(urlState()).searchParams.get('guides'),null);
// Actual URL reader/writer preserves manual 4D angles and legacy guides flag.
st.dom='tesseract';workspace='comparison';restoreGuideURL(new URLSearchParams('guides=1&n=5&angle4=90&cmpAngle4=-45&auto4=1'));
assert.strictEqual(st.guides,true);assert.strictEqual(st.phase4,Math.PI/2);assert.strictEqual(comparisonPhase4,-Math.PI/4);
const q=new URL(urlState()).searchParams;
assert.strictEqual(q.get('guides'),'1');assert.strictEqual(q.get('angle4'),'90');assert.strictEqual(q.get('cmpAngle4'),'-45');assert.strictEqual(q.get('auto4'),null);
st.dom='square';refresh();drawRuleGaussGuides(null,null,{deg:5},false);assert.strictEqual(calls.at(-1),'square');
`)(assert);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
