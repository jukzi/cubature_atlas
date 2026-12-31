"""Comparison controls are adjacent to the overlay and rotate x-w independently."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ComparisonRotation4Tests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_comparison_rotation_changes_fourth_coordinate_on_all_canvases(self):
        script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const markup=read('<figure class="cmp-overlay">','<div class="cmp-results">');
assert(markup.indexOf('id="cmp-angle4"')>markup.indexOf('id="cmp-overlay-canvas"'));
assert(!markup.includes('id="cmp-angle"'));assert(!markup.includes('id="cmp-rotate4"'));
assert(markup.includes('data-i="rotate4"'));
const DOM={hyperball:{dim:4,vol:Math.PI**2/2},sphere3:{dim:4,vol:2*Math.PI**2}};
const ctx=new Proxy({}, {get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
const canvas=()=>({clientWidth:320,clientHeight:320,getContext:()=>ctx});
const a=canvas(),b=canvas(),middle=canvas();
const controls={},$=id=>id==='#cmp-overlay-canvas'?middle:controls[id]||(controls[id]={setAttribute(k,v){this[k]=v;}});
const sides=[a,b].map(cv=>({querySelector:q=>q==='canvas'?cv:{}}));
const comparisonSides=sides,markHist=()=>{},activeBins=()=>null,exteriorNodes=()=>[],getComputedStyle=()=>({getPropertyValue:()=> '#333'});
const I=[[1,0,0],[0,1,0],[0,0,1]],rotYP=()=>I;
const comparisonRules=[{pts:[[0,0,0,.8,1]]},{pts:[[0,0,0,-.8,1]]}];
const comparisonDisplayRules=comparisonRules;
let st={dom:'hyperball',size:true,pair:['left','right'],phase4:.123};
const saved=st,hov={i:-1,pin:true},window={devicePixelRatio:1},cssv=()=> '#333';
const zoomCtx=()=>1,lastCol=p=>p.at(-1),OVERLAY_COLORS=['blue','red'],OV_SECOND=100000;
let workspace='comparison',last=0,drag={},exDrag={},visA=false,visC=false;
const document={hidden:false},requestAnimationFrame=()=>{},draw=()=>{},drawEx=()=>{},exV={auto:false};
eval(read('function inDomain(dm,p)','var last=0'));
eval(read('function rotate4(','function inDomain(dm,p)'));
eval(read('var comparisonLink=null','/* Symbol of rule i in the overlay'));
eval(read('function syncComparisonRotation4(', "$('#cmp-retry').onclick="));
eval(read('function loop(ts)','function bindRulePointers('));

const original=JSON.stringify(comparisonRules);
syncComparisonRotation4();
assert.strictEqual($('#cmp-rotation4-controls').hidden,false);
drawComparison();
for(const cv of [a,b,middle])assert(cv._pts.every(p=>Math.abs(p.x-160)<1e-10));
$('#cmp-angle4').value=90;$('#cmp-angle4').oninput();
assert.strictEqual(comparisonPhase4,Math.PI/2);
assert.strictEqual(comparisonRotation,I);
assert(a._pts[0].x<150&&b._pts[0].x>170);
assert(Math.abs(middle._pts.find(p=>p.i===0).x-a._pts[0].x)<1e-10);
assert(Math.abs(middle._pts.find(p=>p.i===OV_SECOND).x-b._pts[0].x)<1e-10);
assert.strictEqual(st,saved);assert.strictEqual(st.phase4,.123);
assert.strictEqual(JSON.stringify(comparisonRules),original);

// No automatic rotation, even with stale pinned/dragging state.
const phase=comparisonPhase4;loop(100);assert.strictEqual(comparisonPhase4,phase);
// Ordinary camera motion is independent of the fourth coordinate angle.
comparisonRotation=[[0,0,1],[0,1,0],[-1,0,0]];
drawComparison();assert.strictEqual(comparisonPhase4,phase);
const vertex=[1,1,1,1],p0=perspective4(viewCoordinates4('tesseract',vertex,false,0),4),
      p1=perspective4(viewCoordinates4('tesseract',vertex,false,Math.PI),4);
assert.ok(p0.k<1&&p1.k>1);
const corners=Array.from({length:16},(_,i)=>[0,1,2,3].map(k=>i&(1<<k)?1:-1));
DOM.tesseract={dim:4,verts:corners,edges:corners.flatMap((_,i)=>[1,2,4,8].filter(k=>i<(i^k)).map(k=>[i,i^k]))};
for(const R of [I,comparisonRotation]){
 const a=camera4('tesseract',false,0,R,320,320,[]).point(vertex);
 const b=camera4('tesseract',false,Math.PI,R,320,320,[]).point(vertex);
 assert.ok(a.k<1&&b.k>1);
}


// Hypersphere: rotate nodes between the eight cubic charts; net stays fixed.
const w=[0,0,0,1],c0=camera4('sphere3',true,0,I,320,320,[],true),
      c1=camera4('sphere3',true,Math.PI/2,I,320,320,[],true);
assert.deepStrictEqual(c0.wire,c1.wire);
const p=c0.point(w),q=c1.point(w);
assert(Math.hypot(p.x-q.x,p.y-q.y)>1);
assert.notDeepStrictEqual(viewCoordinates4('sphere3',w,true,0),viewCoordinates4('sphere3',w,true,1));
// Figure A/C captions retain their localized figure names in 4D.
for(const lang of ['en','de','ru','zh']){
 const tr=JSON.parse(fs.readFileSync('i18n/'+lang+'.json','utf8')),titles={};
 const document={querySelector(q){return q.endsWith(' .figtag')?(titles[q]||(titles[q]={textContent:''})):null;}};
 new Function('document','DOM','st','t','LANG','normSrc','srcLabel','fnLabelKey',
    read('function figTitles(', 'function evalRulePts(')+';figTitles();')
   (document,{tesseract:{dim:4,lab:{[lang]:'4D'}}},{dom:'tesseract',n:1},k=>tr[k],lang,()=>'',()=>'',()=> '');
 for(const [id,key,kind] of [['#fbA','ruleCartesian','projection4'],['#fbAngle','ruleAngle','angleProjection4'],['#fbC','exampleCartesian','projection4'],['#fbCAngle','exampleAngle','angleProjection4']]){
   const label=titles[id+' .figtag'].textContent;
   assert.ok(label.startsWith(tr[key].split(/[:：]/)[0]));
   assert.ok(label.includes(tr[kind]));
 }
}

"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
