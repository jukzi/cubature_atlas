"""Distance histograms for all four-coordinate domains, including the S3 surface."""
import os
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Histogram4DTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_histogram_rules_and_selection(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const DOM={tesseract:{dim:4,box:true,vol:16},pentatope:{dim:4,box:false,vol:1/24},
           hyperball:{dim:4,box:false,vol:Math.PI**2/2},sphere3:{dim:4,box:false,vol:2*Math.PI**2}};
const st={dom:'tesseract',n:10,size:true,edge:true},hov={i:-1};
let r,draws=0;
const elems={};
function element(){return {innerHTML:'',textContent:'',value:'',classList:{toggle(){}},querySelectorAll:()=>[],
  setAttribute(k,v){this[k]=v;},appendChild(){}};}
const $=id=>elems[id]||(elems[id]=element());
const draw=()=>draws++,drawEx=()=>{},viewRule=()=>r,lastCol=p=>p.at(-1),t=k=>k,
      escA=String,COMMA=()=>false,NEGD=[200,0,0];
eval(read('var histSelW=','function weightHist('));
const radius1=[1,0,0,0,1],radiusHalf=[.5,0,0,0,1];
const c=[0,0,0,0,1];
assert.strictEqual(centreBin4('tesseract',c,10),0);
assert.strictEqual(centreBin4('tesseract',radius1,10),5);
assert.strictEqual(centreBin4('tesseract',[0,0,0,1.01,1],10),-1);
assert.strictEqual(centreBin4('pentatope',[.2,.2,.2,.2,1],10),0);
assert.strictEqual(centreBin4('pentatope',[.1,.2,.3,.5,1],10),-1);
assert.strictEqual(centreBin4('hyperball',c,10),0);
assert.strictEqual(centreBin4('hyperball',radius1,10),5);
assert.strictEqual(centreBin4('hyperball',[0,0,0,1.01,1],10),-1);
assert.ok(centreBin4('hyperball',radiusHalf,10)>0);
assert.strictEqual(centreBin4('sphere3',radius1,10),0);
assert.strictEqual(centreBin4('sphere3',[.5,.5,.5,.5,1],10),0);
assert.strictEqual(centreBin4('sphere3',c,10),-1);
assert.strictEqual(centreBin4('sphere3',[0,0,0,1.01,1],10),-1);
assert.strictEqual(centreBin4('sphere3',[0,0,0,1,1e99],10),0); // ignore weight
// Exercise viewer entry with a real rule and histogram rendering.
var visA=true,visC=false,dirtyA=false,dirtyC=false,ptxtDirty=false,CERT={};
const degSteps=()=>{},clearHover=()=>{hov.i=-1},srcButtons=()=>{},figTitles=()=>{},rowFacts=()=>'',renderPtxt=()=>{};
const weightHist=()=>{},upperViewRule=viewRule,embeddedViewRule=r=>r,embeddedToggleFocused=()=>false,bindEmbeddedToggle=()=>{},chooseViewerEmbedded=()=>{};
eval(read('var degreeRangeState=new WeakMap();','var comparisonRules='));
const quality={geometry:2,weights:1},fmt=String;eval(read('function pairDegree(', 'function qualityForDomain('));
eval(read('function embeddedDegreeHtml(', 'function embeddedNodeButton('));
eval(read('function hasEmbeddedView(', 'function embeddedViewRule('));
eval(read('function viewer(){','/* ---------- dancing polynomial'));
for(const [dom,pts] of Object.entries({
  tesseract:[radiusHalf,radius1,[0,0,0,1.01,1]],
  pentatope:[[.2,.2,.2,.2,1],[0,.2,.3,.3,1],[.1,.2,.3,.5,1]],
  hyperball:[radiusHalf,radius1,[0,0,0,1.01,1]],
  sphere3:[radius1,[.5,.5,.5,.5,1],c]
})){
  st.dom=dom;r={pts,n:pts.length,deg:10};
  viewer();
  let svg=$('#dhist');
  assert.ok(svg.innerHTML.includes('class="hbar"'),dom);
  assert.ok(svg.innerHTML.includes('data-bin="-1"'),dom+' outside bar');
  if(dom==='sphere3'){
    assert.strictEqual(svg['aria-label'],'sphere3DistTitle');
    assert.strictEqual((svg.innerHTML.match(/class="hbar"/g)||[]).length,2);
  }else{
    assert.ok(svg.innerHTML.includes('>0</text>'),dom+' centre axis');
  }
  hov.i=1;assert.strictEqual(nodeDistBin(),centreBin4(dom,pts[1],10));
  pickBin(histSelD,centreBin4(dom,pts[1],10),'one');
  assert.ok(histSel(pts[1]));assert.ok(!histSel(pts[2]));
}
// The two actual 4D view canvases honour both histograms, but comparisons
// retain their independent weight selection.
st.dom='tesseract';r={pts:[c,radius1],n:2,deg:10};viewer();
pickBin(histSelD,0,'one');
const cssv=()=> '#666',window={devicePixelRatio:1},zoomCtx=()=>1,OVERLAY_COLORS=['blue','red'],OV_SECOND=1e6;
DOM.tesseract.verts=Array.from({length:16},(_,i)=>[0,1,2,3].map(k=>i&(1<<k)?1:-1));
DOM.tesseract.edges=DOM.tesseract.verts.flatMap((_,i)=>[1,2,4,8].filter(k=>i<(i^k)).map(k=>[i,i^k]));
eval(read('function inDomain(dm,p)','var last=0'));
eval(read(html.includes('function rotate4(')?'function rotate4(':'function drawProjection4(','function drawRuleCanvas('));
const ctx=new Proxy({}, {get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
for(const angle of [0,2]){
  const canvas={clientWidth:320,clientHeight:320};
  drawProjection4(canvas,ctx,r,angle);
  assert.strictEqual(canvas._pts.find(p=>p.i===0).act,true);
  assert.strictEqual(canvas._pts.find(p=>p.i===1).act,false);
  drawProjection4(canvas,ctx,r,angle,{bins:null,hover:-1});
  assert.ok(canvas._pts.every(p=>p.act));
}
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)
