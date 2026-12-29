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
for(const id of ['cmp-angle','cmp-rotate4','cmp-angle4']){
  assert(markup.indexOf('id="'+id+'"')>markup.indexOf('id="cmp-overlay-canvas"'));
}
const DOM={hyperball:{dim:4,vol:Math.PI**2/2},sphere3:{dim:4,vol:2*Math.PI**2}};
const ctx=new Proxy({}, {get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
const canvas=()=>({clientWidth:320,clientHeight:320,getContext:()=>ctx});
const a=canvas(),b=canvas(),middle=canvas();
const controls={},$=id=>id==='#cmp-overlay-canvas'?middle:controls[id]||(controls[id]={setAttribute(k,v){this[k]=v;}});
const sides=[a,b].map(cv=>({querySelector:q=>q==='canvas'?cv:{}}));
const comparisonSides=sides,markHist=()=>{},activeBins=()=>null,exteriorNodes=()=>[],getComputedStyle=()=>({getPropertyValue:()=> '#333'});
const I=[[1,0,0],[0,1,0],[0,0,1]],rotYP=()=>I;
const comparisonRules=[{pts:[[0,0,0,.8,1]]},{pts:[[0,0,0,-.8,1]]}];
let st={dom:'hyperball',size:true,pair:['left','right'],auto4:false,phase4:.123};
const saved=st,hov={i:-1,pin:true},window={devicePixelRatio:1},cssv=()=> '#333';
const zoomCtx=()=>1,lastCol=p=>p.at(-1),OVERLAY_COLORS=['blue','red'],OV_SECOND=100000;
let workspace='comparison',last=0,drag={},exDrag={},visA=false,visC=false;
const document={hidden:false},requestAnimationFrame=()=>{},draw=()=>{},drawEx=()=>{},exV={auto:false};
eval(read('function inDomain(dm,p)','var last=0'));
eval(read('function rotate4(','function inDomain(dm,p)'));
eval(read('var comparisonLink=null','/* Symbol of rule i in the overlay'));
eval(read("$('#cmp-angle').oninput=", "$('#cmp-retry').onclick="));
eval(read('function loop(ts)','function bindRulePointers('));

const original=JSON.stringify(comparisonRules);
syncComparisonRotation4();
assert.strictEqual($('#cmp-rotation4-controls').hidden,false);
drawComparison();
for(const cv of [a,b,middle])assert(cv._pts.every(p=>Math.abs(p.x-160)<1e-10));
$('#cmp-angle4').value=90;$('#cmp-angle4').oninput();
assert.strictEqual(comparisonPhase4,Math.PI/2);
assert.strictEqual(comparisonAuto4,false);
assert.strictEqual(comparisonRotation,I);
assert(a._pts[0].x<150&&b._pts[0].x>170);
assert(Math.abs(middle._pts.find(p=>p.i===0).x-a._pts[0].x)<1e-10);
assert(Math.abs(middle._pts.find(p=>p.i===OV_SECOND).x-b._pts[0].x)<1e-10);
assert.strictEqual(st,saved);assert.strictEqual(st.phase4,.123);
assert.strictEqual(JSON.stringify(comparisonRules),original);

// The animation is not stopped by stale pinned/dragging state from Rule View.
$('#cmp-rotate4').onclick();const phase=comparisonPhase4;
loop(100);assert(comparisonPhase4>phase);
assert.strictEqual($('#cmp-rotate4')['aria-pressed'],true);
$('#cmp-rotate4').onclick();const paused=comparisonPhase4;
loop(200);assert.strictEqual(comparisonPhase4,paused);
assert.strictEqual(st.auto4,false);

// Hypersphere: rotate nodes between the eight cubic charts; net stays fixed.
const w=[0,0,0,1],c0=camera4('sphere3',true,0,I,320,320,[],true),
      c1=camera4('sphere3',true,Math.PI/2,I,320,320,[],true);
assert.deepStrictEqual(c0.wire,c1.wire);
const p=c0.point(w),q=c1.point(w);
assert(Math.hypot(p.x-q.x,p.y-q.y)>1);
assert.deepStrictEqual(viewCoordinates4('sphere3',w,true,0),viewCoordinates4('sphere3',w,true,1));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
