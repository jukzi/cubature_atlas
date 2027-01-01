"""Frontend syntax, i18n integrity, and 404.html router tests."""

import json
import os
import re
import shutil
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_atlas


class FrontendTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_four_dimensional_rule_projection_and_reference_errors(self):
        script = r"""
const assert=require('assert'),fs=require('fs'),html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const DOM={tesseract:{dim:4,box:true,vol:16},pentatope:{dim:4,box:false,vol:1/24},hyperball:{dim:4,box:false,vol:Math.PI**2/2},sphere3:{dim:4,box:false,vol:2*Math.PI**2}};
const r=JSON.parse(fs.readFileSync('rules/literature/4d/tesseract/asym/shukla_2026/CA-C4-07-52-PI-SH.json','utf8'));
const st={dom:'tesseract',size:true}, hov={i:-1}, t=k=>k, cssv=k=>'#666', window={devicePixelRatio:1};
const zoomCtx=()=>1,lastCol=p=>p.at(-1),OVERLAY_COLORS=['blue','red'];
eval(read('function inDomain(dm,p)', 'var last=0'));
eval(read('function rotate4(', 'function inDomain(dm,p)'));
const V=Array.from({length:16},(_,i)=>[0,1,2,3].map(k=>i&(1<<k)?1:-1));
DOM.tesseract.verts=V;DOM.tesseract.edges=V.flatMap((_,i)=>[1,2,4,8].filter(k=>i<(i^k)).map(k=>[i,i^k]));
DOM.pentatope.verts=[[0,0,0,0],...Array.from({length:4},(_,i)=>Array.from({length:4},(_,j)=>i===j?1:0))];
DOM.pentatope.edges=DOM.pentatope.verts.flatMap((_,i)=>Array.from({length:4-i},(_,j)=>[i,i+j+1]));

eval(read('var DELTA=', 'function exprText('));
eval(read('var REFERENCE_INTEGRALS=', 'function poRule('));
eval(read('function evalRulePts(', 'function ruleValue('));
const pts=r.nodes;assert.strictEqual(pts.length,52);assert.strictEqual(pts[0].length,5);
assert.ok(pts.every(p=>inDomain('tesseract',p)));
assert.ok(!inDomain('tesseract',[0,0,0,1.1,1]));
assert.ok(!inDomain('pentatope',[.2,.2,.2,.5,1]));
assert.ok(inDomain('pentatope',[.2,.2,.2,.2,1]));
const q=evalRulePts(pts,4,fdef('tesseract','quad4'));
assert.ok(Math.abs(q-exactValue('tesseract','quad4').val)<1e-10);
const ctx=new Proxy({}, {get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
const canvas=()=>({clientWidth:320,clientHeight:320});
const viewRule=()=>({pts});
const a=canvas(),b=canvas();st.trig=false;drawRuleCanvas(a,ctx);st.trig=true;drawRuleCanvas(b,ctx);
assert.strictEqual(a._pts.length,52);assert.strictEqual(b._pts.length,52);
assert.ok(a._pts.every(p=>Number.isFinite(p.x)&&Number.isFinite(b._pts.find(q=>q.i===p.i).y)));
assert.ok(a._pts.some(p=>Math.abs(p.x-b._pts.find(q=>q.i===p.i).x)>1e-9));
assert.ok(perspective4([1,0,0,1],4).p[0]<perspective4([1,0,0,-1],4).p[0]);
const norm=p=>Math.hypot(...p),x=[.4,.2,.1,.8];
assert.ok(Math.abs(norm(x)-norm(rotate4(x,2.1)))<1e-12);
const a4=canvas(),b4=canvas();st.phase4=0;drawProjection4(a4,ctx,{pts},0);st.phase4=.6;drawProjection4(b4,ctx,{pts},0);
assert.ok(a4._pts.some(p=>Math.abs(p.x-b4._pts.find(q=>q.i===p.i).x)>1e-6));
assert.ok(Math.abs(angleMap4('hyperball',[1,0,0,0])[0]-1)<1e-12);
assert.ok(angleMap4('hyperball',[1.1,0,0,0])[0]>1);
assert.ok(angleMap4('tesseract',[1.1,0,0,0])[0]>1);
assert.ok(norm(simplex4Map([1.2,0,0,0],true))>norm(simplex4Map([1.1,0,0,0],true)));

assert.ok(angleMap4('hyperball',[.99,0,0,0])[0]<.99); // volumetric Lambert radial map
for(const ang of [false,true]){
 const vs=DOM.pentatope.verts.map(p=>simplex4Map(p,ang)),dst=(p,q)=>norm(p.map((x,i)=>x-q[i]));
 assert.ok(vs.every(p=>Math.abs(norm(p)-1)<1e-12));
 const d=dst(vs[0],vs[1]);assert.ok(vs.every((p,i)=>vs.every((q,j)=>i===j||Math.abs(dst(p,q)-d)<1e-12)));
}
// The eight unit axis directions are the eight cube centres; ties go to
// a single chart, with the fourth coordinate taking precedence.
for(let f=0;f<8;f++){
 const p=[0,0,0,0];p[Math.floor(f/2)]=f%2?1:-1;
 assert.strictEqual(sphere3Face(p),f);
 assert.deepStrictEqual(angleMap4('sphere3',p),sphere3Cell(f).concat(0));
}
assert.strictEqual(sphere3Face([.5,.5,.5,.5]),7);
assert.ok(angleMap4('sphere3',[0,0,0,0]).every(Number.isFinite));
assert.strictEqual(geometry4('sphere3',true).length,96);
const centers=Array.from({length:8},(_,f)=>sphere3Cell(f));
assert.equal(centers.flatMap((p,i)=>centers.slice(i+1).filter(q=>norm(p.map((x,j)=>x-q[j]))===2)).length,7);
for(const q of [[.2,-.4,.6],[-.7,.1,.8],[.99,-.98,.2]]){
 const u=sphere3EqualVolume(q);assert.ok(u.every(x=>Math.abs(x)<=1));
 const step=1e-5;
 let det=1;for(let i=0;i<3;i++){
  const a=q.slice(),b=q.slice();a[i]+=step;b[i]-=step;
  det*=(sphere3EqualVolume(a)[i]-sphere3EqualVolume(b)[i])/(2*step);
 }
 const expected=32/(Math.PI*Math.PI)*(1+q.reduce((s,x)=>s+x*x,0))**-2;
 assert.ok(Math.abs(det/expected-1)<1e-8,'equal volume Jacobian');
}
assert.ok(sphere3EqualVolume([1,1,1]).every(x=>Math.abs(x-1)<1e-10));
st.dom='sphere3';
const sn=canvas(),snpts=centers.map((_,f)=>{let p=[0,0,0,0];p[Math.floor(f/2)]=f%2?1:-1;return p.concat(1);});
drawProjection4(sn,ctx,{pts:snpts},2);
assert.strictEqual(sn._pts.length,8);
assert.ok(sn._pts.every(p=>Number.isFinite(p.x)&&Number.isFinite(p.y)&&p.x>=0&&p.x<=320&&p.y>=0&&p.y<=320));
st.dom='tesseract';
assert.notDeepStrictEqual(viewCoordinates4('sphere3',[.5,.5,.5,.5],true,0),viewCoordinates4('sphere3',[.5,.5,.5,.5],true,1));

assert.strictEqual(exactValue('pentatope','poly4').val,4/11880);
assert.ok(inDomain('hyperball',[0,0,0,0,1]));assert.ok(!inDomain('hyperball',[0,0,0,1.1,1]));
assert.ok(inDomain('sphere3',[.5,.5,.5,.5,1]));assert.ok(!inDomain('sphere3',[0,0,0,0,1]));
for(const dom of ['hyperball','sphere3']){
  st.dom=dom;let arcs=[];
  const cv=canvas(),ctx2=new Proxy({arc:(...args)=>arcs.push(args)},{get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
  drawProjection4(cv,ctx2,{pts:[[.5,.5,.5,.5,1]]},0);
  assert.strictEqual(arcs.length,1);assert.strictEqual(cv._pts.length,1);assert.strictEqual(cv._pts[0].i,0);
}
// Exercise the actual manual sliders, shared A/C state, and independent comparison.
st.dom='tesseract';st.phase4=0;
const buttons={},$=id=>buttons[id]||(buttons[id]={setAttribute(k,v){this[k]=v;}});
let comparisonPhase4=0,comparisonRotation=null;
eval(read('function syncComparisonRotation4(', "$('#cmp-retry').onclick="));
eval(read('function syncRotation4()', "toggle('#b-dance'"));
let last=0,drag=null,exDrag=null,visA=true,visC=false,workspace='rule',draws=0,exampleDraws=0;
const document={hidden:false},requestAnimationFrame=()=>{},draw=()=>draws++,drawEx=()=>exampleDraws++,drawComparison=()=>{},exV={auto:false};
eval(read('function loop(ts)', 'function bindRulePointers('));
syncRotation4();assert.strictEqual($('#rotation4-rule').hidden,false);
assert.strictEqual($('#rotation4-example').hidden,false);
$('#angle4-rule').value=90;$('#angle4-rule').oninput();assert.strictEqual(st.phase4,Math.PI/2);
assert.strictEqual(draws,1);assert.strictEqual($('#angle4-example').value,90);
loop(20);assert.strictEqual(st.phase4,Math.PI/2);assert.strictEqual(draws,1);
workspace='examples';$('#angle4-example').value=-180;$('#angle4-example').oninput();
assert.strictEqual(exampleDraws,1);assert.strictEqual(st.phase4,-Math.PI);assert.strictEqual($('#angle4-rule').value,-180);
assert.strictEqual(comparisonPhase4,0);
st.dom='sphere3';syncRotation4();assert.strictEqual($('#cmp-rotation4-controls').hidden,false);
st.dom='hyperball';syncRotation4();assert.strictEqual($('#cmp-rotation4-controls').hidden,false);
st.dom='disk';DOM.disk={dim:2};syncRotation4();assert.strictEqual($('#cmp-rotation4-controls').hidden,true);
assert.strictEqual($('#rotation4-rule').hidden,true);assert.strictEqual($('#rotation4-example').hidden,true);
// Figure C actually passes the same manual phase through both 4D renderers.
st.dom='tesseract';workspace='examples';st.phase4=0;
const ex={...canvas(),getContext:()=>ctx},exAngle={...canvas(),getContext:()=>ctx};
exV.R=[[1,0,0],[0,1,0],[0,0,1]];
const setTx=()=>{},exprText=()=>'';let dirtyC=true;
eval(read('function drawEx(){','function drawExampleCanvas(').replace('function drawEx(){','function drawExActual(){'));
drawExActual();const cpts=ex._pts.map(p=>[p.x,p.y]),cang=exAngle._pts.map(p=>[p.x,p.y]);
st.phase4=Math.PI/2;drawExActual();
assert.notDeepStrictEqual(ex._pts.map(p=>[p.x,p.y]),cpts);
assert.notDeepStrictEqual(exAngle._pts.map(p=>[p.x,p.y]),cang);
// Each 4D domain rotates in its actual world/chart coordinates, before the 3D camera.
for(const [dom,p] of [['tesseract',[.3,.2,.1,.8]],['pentatope',[.1,.2,.1,.3]],['hyperball',[.2,.1,.1,.7]],['sphere3',[0,0,0,1]]]){
 for(const angle of [false,true]){
   const m=camera4(dom,angle,0,exV.R,320,320,[]),n=camera4(dom,angle,Math.PI/2,exV.R,320,320,[]);
   assert.notDeepStrictEqual(m.point(p),n.point(p));
 }
}


"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_domain_figures_show_geometry_and_axes_only(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const INTERVAL_MAXN=200,ABZ2=[],ABZ3=[],seq=()=>[],minSeq=()=>[],zSym=()=>0,
      tetraLB=()=>0,cubeLB=()=>0,LCOLS=()=>[],evenLB=()=>0;
eval(read('function diskCircle()', '\nfunction '));
eval(read('var V4=','/* One selection for the literature count'));
const LANG='en',t=k=>k;
function element(tag){
  return {tag,attrs:{},children:[],textContent:'',setAttribute(k,v){this.attrs[k]=v;},
          appendChild(e){this.children.push(e);}};
}
const document={createElementNS:(_,tag)=>element(tag)};
eval(read('function rotate4(', 'function drawProjection4('));
eval(html.split('\n').find(line=>line.startsWith('function dot3(')));
eval(html.split('\n').find(line=>line.startsWith('function rotYP(')));
eval(read('function roundDomainFigure(dom)', 'function renderDomains(force)'));
assert.strictEqual(DOM.disk.verts.length,96);
for(const [dom,D] of Object.entries(DOM)){
  const svg=domFigure(dom),nodes=svg.children;
  if(['shell','torus','sphere3','hyperball'].includes(dom)){
    const caption=dom==='torus'?'':' – domFig_'+dom;
    assert.strictEqual(svg.attrs['aria-label'],D.lab.en+' '+D.range+caption);
    const circles=nodes.filter(e=>e.tag==='circle'),paths=nodes.filter(e=>e.tag==='path');
    const labels=nodes.filter(e=>e.tag==='text').map(e=>e.textContent);
    assert.ok(paths.every(e=>!(/NaN|Infinity/.test(e.attrs.d))),dom+' finite geometry');
    if(dom==='shell'){
      assert.strictEqual(circles.length,1); // dashed full-sphere outline, not a node
      assert.strictEqual(circles[0].attrs.r,90);
      assert.strictEqual(circles[0].attrs.fill,'none');
      assert.ok(circles[0].attrs['stroke-dasharray']);
      assert.deepStrictEqual(labels,['r = 1/2','r = 1','domFig_shell']);
      assert.ok(paths.filter(e=>e.attrs.fill.startsWith('color-mix')).length>100);
    }else if(dom==='torus'){
      assert.strictEqual(circles.length,0);
      assert.deepStrictEqual(labels,['R = 2,  r = 1']);
      assert.ok(paths.filter(e=>e.attrs.fill.startsWith('color-mix')).length>500);
    }else{
      assert.strictEqual(circles.length,3);
      assert.deepStrictEqual(circles.map(c=>c.attrs.r),[-.75,0,.75].map(w=>58*Math.sqrt(1-w*w)));
      assert.ok(circles.every(c=>c.attrs.fill===(dom==='hyperball'?'url(#dm-section-hyperball)':'none')));
      assert.deepStrictEqual(labels,['w = −3/4','w = 0','w = 3/4','w','domFig_'+dom]);
    }
    continue;
  }
  assert.strictEqual(svg.attrs['aria-label'],D.lab.en+' '+D.range+(D.dim===4?' – projection4':''));
  if(dom==='cylinder'||dom==='cone'){
    const cone=dom==='cone',ellipses=nodes.filter(e=>e.tag==='ellipse'),paths=nodes.filter(e=>e.tag==='path');
    assert.strictEqual(ellipses.length,1,dom+' solid top disk');
    const cap=ellipses[0].attrs;
    assert.strictEqual(cap.rx,cone?88:65);
    assert.ok(Math.abs(cap.ry/cap.rx-Math.sin(.44))<1e-14);
    assert.strictEqual(cap.fill,'var(--w0)');
    assert.deepStrictEqual(nodes.filter(e=>e.tag==='text').map(e=>e.textContent),
        ['r = 1','z = 1',cone?'z = 0':'z = −1']);
    const zLabels=nodes.filter(e=>e.tag==='text'&&e.textContent.startsWith('z = '));
    assert.ok(Math.abs((zLabels[1].attrs.y-zLabels[0].attrs.y)/cap.rx-(cone?1:2)*Math.cos(.44))<1e-14);
    assert.ok(paths.filter(e=>e.attrs.fill.startsWith('color-mix')).length>20,dom+' shaded solid side');
    assert.ok(paths.every(e=>!(/NaN|Infinity/.test(e.attrs.d))));
    assert.strictEqual(nodes.filter(e=>e.tag==='circle').length,0,dom+' no point markers');
    continue;
  }
  if(dom==='hyperspace_gauss'){ /* sections w = -1, 0, 1 with nested level discs of the weight */
    assert.deepStrictEqual(nodes.filter(e=>e.tag==='text').map(e=>e.textContent),['w = −1','w = 0','w = 1','x','y']);
    assert.ok(nodes.filter(e=>e.tag==='circle').length>=8);continue;
  }
  assert.deepStrictEqual(nodes.filter(e=>e.tag==='text').map(e=>e.textContent),
       ['x','y','z','w'].slice(0,D.dim),dom+' axis labels only');
  const circles=nodes.filter(e=>e.tag==='circle');
  const gz=/_gauss$/.test(dom); /* unbounded domains: axes plus the weight function (bell curve / nested level sets), no frame */
  assert.strictEqual(circles.length,dom==='disk'?1:(gz&&(D.dim===2||D.dim===4))?4:0,dom+' no point markers');
  if(dom==='disk'){
    const c=circles[0].attrs;
    assert.ok(c.r>50 && c.fill==='var(--soft)');
    const arrows=nodes.filter(e=>e.attrs['marker-end']);
    assert.ok(arrows.every(e=>e.attrs.x1===c.cx&&e.attrs.y1===c.cy),'disk axes start at center');
  }
  const lines=nodes.filter(e=>e.tag==='line'&&!e.attrs['marker-end']);
  assert.strictEqual(lines.length,D.dim===4||gz?0:dom==='interval'?3:D.edges.length,dom+' geometric edges');
  assert.strictEqual(nodes.filter(e=>e.tag==='polygon').length,
      ['triangle','square'].includes(dom)?1:0);
  assert.strictEqual(nodes.filter(e=>e.tag==='path').length,
      gz?(D.dim===1?1:D.dim===3?4:0):D.dim===4?(D.edges.length||18):dom==='sphere'?3:dom==='ball'?5:0);  /* outline plus a solid and a dashed arc per great circle */
}
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_table_atlas_family_order_and_filter_delta(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const st={dom:'triangle',src:'lit',n:1},LANG='de',t=String,escA=String,fmt=String;
const quality={geometry:2,weights:1};eval(read('function pairDegree(', 'function qualityForDomain('));
const make=(id,role,order,tag,de)=>({id,role,tableOrder:order,tag,short:{de,en:id}});
const po=make('po','po',10,'MPC','Metadaten PO'),pi=make('pi','pi',20,'MPC','Metadaten PI');
const own=[make('sym','own',30,'MSYM','Symmetrisch'),make('sbp','own',40,'SBP','Randkollokiert'),
  make('sbr','own',50,'SBR','Rekursiv kollokiert'),make('eq','own',60,'EQW','Gleiche Gewichte'),
  make('tw','own',70,'TW','Theoretische Gewichte'),make('ni','own',80,'MPCNI','NI'),make('no','own',90,'MPCNO','NO')];
const ATLAS={families:[...own.slice().reverse(),pi,po]};
const FAMX=own.slice().reverse().map(f=>({k:'f:'+f.id,f}));
const isF=k=>typeof k==='string'&&k.startsWith('f:'),famOf=k=>FAMX.find(o=>o.k===k);
let available=new Set(own.map(f=>'f:'+f.id)),showPI=true,showGauss=true;
const famHas=k=>available.has(k),sourceAvailable=k=>k==='found'?showPI:true,hasStored=k=>k!=='gauss'||showGauss;
const HSYM={n:'n',low:'L',abz:'Z<sub>F</sub>',out:'N<sub>PO</sub>',found:'N<sub>PI</sub>',lit:'N<sub>Lit</sub>',gauss:'N<sub>G</sub>',delta:'Δ'};
FAMX.forEach(x=>HSYM[x.k]='N<sub>'+x.f.tag+'</sub>');
const fml=()=>null;
const pp={k:'out',arr:[7,7]},ll={k:'lit',arr:[6,11],rules:[{deg:1},{deg:2}],src:[[],[]],sym:[null,null],symRefs:[[],[]]};
const DOM={triangle:{cols:[pp,ll],low:[3,4],gauss:[16,25],maxn:2,lab:{de:'Dreieck'}}};
const OUTR={triangle:{1:{rdeg:1,n:7},2:{rdeg:3,n:7}}};
const DATA={triangle:{1:{rdeg:1,n:9},2:{rdeg:2,n:12}}};
const seriesOf=()=>[9,12],MX=()=>2;
const famRule=(k,d,n)=>({n:own.findIndex(f=>'f:'+f.id===k)+7+n,deg:n});
const efficiencyReference=(_dom,n)=>({count:n===1?8:10,value:n===1?7.2:9.1});
const efficiencyRefCell=(dom,n)=>String(efficiencyReference(dom,n).count);
const hpopClose=()=>{},starCell=()=>'',cite=()=>'',symSup=()=>'',litSymSup=()=>'',poSym=()=>null;
const trophyOf=()=>({}),trHtml=()=>'',isoMark=()=>'',optStar=()=>'',flag=()=>'',oqMark=()=>'',methMark=()=>'',inRepo=()=>true;
const node=()=>({dataset:{},style:{},setAttribute(){},replaceChildren(){},cells:[]});
const head=node(),body={style:{},rows:[],appendChild(r){this.rows.push(r)},set innerHTML(v){this.rows=[]}};
const other=node(),document={createElement:node,querySelectorAll:()=>[]};
const $=k=>k==='#tbl thead'?head:k==='#tbl tbody'?body:other;
eval(read('function familyShort(', 'function famHas('));
eval(read('function hdr(', '/* formula popup:'));
eval(read('function rlink(', 'function tableSelect('));
const headings=()=>head.innerHTML.match(/<th[^>]*>.*?<\/th>/g);
const cells=i=>body.rows[i].innerHTML.match(/<td[^>]*>.*?<\/td>/g);
const names=()=>headings().map(h=>h.match(/data-src="([^"]+)"/)?.[1]||null);
table();
assert.deepStrictEqual(names(),[null,null,null,'out',null,'found','f:sym','f:sbp','f:sbr','f:eq','f:tw','f:ni','f:no','lit','gauss']);
assert.ok(headings()[3].includes('Metadaten PO'));
assert.ok(headings()[4].includes('N<sub>PO</sub> − Z<sub>F</sub>'));
assert.ok(headings()[6].includes('Symmetrisch'));
assert.ok(headings()[8].includes('Rekursiv kollokiert'));
assert.ok(cells(0)[4].includes('−1'));
assert.ok(cells(1)[4].endsWith('></td>'),'inherited PO count must not display delta');
// Once PO is filtered out, Best PI becomes the first Atlas column.
DOM.triangle.cols=[ll];table();
assert.strictEqual(names()[3],'found');
assert.ok(headings()[4].includes('N<sub>PI</sub> − Z<sub>F</sub>'));
assert.ok(cells(0)[4].includes('+1'));
// The first selected family may be an ordinary Atlas family.
showPI=false;available=new Set(['f:eq','f:tw']);showGauss=false;table();
assert.deepStrictEqual(names(),[null,null,null,'f:eq',null,'f:tw','lit']);
assert.ok(headings()[4].includes('N<sub>EQW</sub> − Z<sub>F</sub>'));
assert.ok(cells(0)[4].includes('+3'));
assert.ok(!headings().some(h=>h.includes('N<sub>G</sub>')));
assert.equal(cells(0).length,headings().length,'hidden Gauss must remove its body cells');
available.clear();table();
assert.deepStrictEqual(names(),[null,null,null,'lit']);
assert.ok(!headings().some(h=>h.includes(' − Z<sub>F</sub>')));
// An available formula with no usable counts is also hidden.
showGauss=true;DOM.triangle.gauss=[null,null];table();
assert.deepStrictEqual(names(),[null,null,null,'lit']);
DOM.triangle.gauss=[16,25];table();
assert.deepStrictEqual(names(),[null,null,null,'lit','gauss']);
assert.equal(cells(0).length,headings().length);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_interval_samples_and_chart_limits(self):
        script = r"""
const assert=require('assert');
const html=require('fs').readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const st={dom:'interval',src:'lob',n:768,hide:{}};
const quality={geometry:2,weights:1};eval(read('function pairDegree(', 'function qualityForDomain('));
const DOM={interval:{maxn:901,cols:[],lab:{en:'Interval'},low:[],abz:Array(901).fill(1)},
           triangle:{maxn:300}};
const formulaDegrees=[17,21,51,101,201,203,251,383,501,751,767,769];
const gaussDegrees=[17,21,901],familyRules=[{deg:307,n:155},{deg:769,n:400}];
const FORMULA=['gauss','lob'], STORED={lob:{interval:formulaDegrees},gauss:{interval:gaussDegrees}},LIT={interval:[]};
const FAMX=[{k:'f:equal_weights',f:{rules:{interval:[]}}},
            {k:'f:theoretical_weights',f:{rules:{interval:familyRules}}}];
const isF=k=>!!k&&k.startsWith('f:'), famHas=()=>true;
const famOf=k=>FAMX.find(f=>f.k===k);
const blockedFormulas=new Set();
const formulaFilterMatch=k=>!blockedFormulas.has(k);
eval(read('function hasStored(', '/* Family availability'));
assert.strictEqual(hasStored('abz','interval'),true);
const formulaDeg=(k,n)=>n%2?n:n+1;
const exactView=(k,d,n)=>isF(k)?(famOf(k).f.rules.interval.find(r=>r.deg===n)||null):null;
const famRule=(k,d,n)=>(famOf(k).f.rules.interval.find(r=>r.deg>=n)||null);
const seriesOf=(d,k)=>STORED[k]?Array.from({length:901},(_,i)=>
  STORED[k].interval.includes(formulaDeg(k,i+1))?(formulaDeg(k,i+1)+(k==='lob'?3:1))/2:null):[];
const LANG='en',t=String,escA=String,fmt=String,dec=String,rlink=String;
const hpopClose=()=>{},hdr=()=>'',starCell=()=>'',cite=()=>'',trophyOf=()=>({});
const efficiencyReference=(_dom,n)=>({value:(n+1)/2,count:Math.ceil((n+1)/2),kind:'mclaren'});
const efficiencyRefCell=(dom,n)=>String(efficiencyReference(dom,n).count);
const rows=[], node=()=>({dataset:{},style:{},setAttribute(){},replaceChildren(){},
  appendChild(row){rows.push(row)},clientWidth:800,clientHeight:400});
const document={createElement:node,querySelectorAll:()=>[]}, $=node;
eval(read('function MX(', 'var GROUPS='));
eval(read('function intervalRuleDegrees(', 'function tableSelect('));
const stored=[...new Set([...formulaDegrees,...gaussDegrees,...familyRules.map(r=>r.deg)])].sort((a,b)=>a-b);
table();
assert.deepStrictEqual(rows.map(r=>+r.dataset.n),stored);
assert.ok(rows.every(r=>+r.dataset.n%2===1));
assert.ok(rows.find(r=>+r.dataset.n===307).innerHTML.includes('155'));
assert.ok(rows.find(r=>+r.dataset.n===769).innerHTML.includes('386'));
assert.ok(rows.at(-1).innerHTML.includes('451'));
// Newly stored degrees are shown automatically, including actual even rules,
// formula-only degrees and high EQW records. A removed degree disappears.
rows.length=0;
FAMX[0].f.rules.interval.push({deg:16,n:27},{deg:812,n:1000});
formulaDegrees.splice(formulaDegrees.indexOf(383),1);
formulaDegrees.push(777);
table();
const changed=[...stored.filter(n=>n!==383),16,812,777].sort((a,b)=>a-b);
assert.deepStrictEqual(rows.map(r=>+r.dataset.n),changed);
assert.ok(rows.find(r=>+r.dataset.n===812).innerHTML.includes('1000'));
// Every family has the same exact-degree-only table presentation.
FAMX.push({k:'f:gauss_kronrod',f:{rules:{interval:[{deg:203,n:135},{deg:503,n:335}]}}});
assert.strictEqual(famCell('f:gauss_kronrod','interval',201), '');
assert.strictEqual(famCell('f:gauss_kronrod','interval',203), '135');
assert.strictEqual(famCell('f:gauss_kronrod','interval',501), '');
assert.strictEqual(EXMX('triangle'),300);
// Changing the quality filter can hide every stored formula. The estimate
// column is not a formula and cannot supply any interval degrees.
blockedFormulas.add('gauss');blockedFormulas.add('lob');
rows.length=0;table();
assert.deepStrictEqual(rows.map(r=>+r.dataset.n),[16,203,307,503,769,812]);
blockedFormulas.clear();
const isEfficiencySimplex=()=>false,efficiencyKeys=()=>['lob'],allKeys=efficiencyKeys;
let plotted=Array(200).fill(1).concat([9999]);
const ownSeriesOf=()=>plotted,efficiencyCounts=ownSeriesOf;
const CEIL=Math.ceil,degStep=()=>20,chartPlot=()=>({}),SERSTY={lob:[1,'']},SERCOL={},NO_RULE={};
let drawn=[],pts=0;
function el(tag,attrs){const elem=node();drawn.push({tag,attrs,elem});return elem;}
function symEl(){pts++;}
eval(read('function renderNodeChart(', 'var overviewChartResize'));
for(const eff of [true,false]){
  drawn=[];
  pts=0;
  renderNodeChart(eff);
  assert.strictEqual(pts,200);
  assert.strictEqual(drawn.filter(o=>o.tag==='rect').length,200);
  assert.ok(!drawn.some(o=>o.attrs.class==='sel'));
}
// With only degree 1, the clickable rectangle spans the plot, not -Infinity.
DOM.interval.maxn=1;st.n=1;plotted=[1];
for(const eff of [true,false]){
  drawn=[];renderNodeChart(eff);
  const hit=drawn.filter(o=>o.tag==='rect');
  assert.strictEqual(hit.length,1);
  assert.strictEqual(hit[0].attrs.x,48);
  assert.strictEqual(hit[0].attrs.width,688);
  assert.ok(drawn.every(o=>Object.values(o.attrs).every(v=>typeof v!=='number'||Number.isFinite(v))));
}
// No results satisfy the filter: relative axes must still be finite and sane.
plotted=[null];st.mode='rel';drawn=[];renderNodeChart(false);
assert.ok(drawn.every(o=>Object.values(o.attrs).every(v=>typeof v!=='number'||Number.isFinite(v))));
assert.ok(drawn.filter(o=>o.tag==='text'&&o.attrs['text-anchor']==='end').every(o=>Number(o.elem.textContent)<2));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_ball_angle_lambert_coordinates(self):
        script = r"""
const fs=require('fs'), assert=require('assert'), crypto=require('crypto');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b));
const st={trig:true,dom:'ball'},HPI=Math.PI/2,DOM={ball:{dim:3}};
eval(read('function trigOn(', 'function drawTrigTag('));
const near=(x,y,tol=1e-10)=>assert.ok(Math.abs(x-y)<tol,x+' != '+y);
for(const r of [0,1e-10,1e-6,.01,.3,.8,.999999,1,1.00001,1.3,2]){
  const p=[r/3,2*r/3,-2*r/3],q=trigPt('ball',p),back=trigInv('ball',q);
  near(Math.hypot(...back.map((x,i)=>x-p[i])),0,2e-9);
  near(Math.hypot(...q)**3,ballLambertR3(r),1e-8);
  assert.ok(trigWeight('ball',p,.01)>0 && Number.isFinite(trigWeight('ball',p,.01)));
  if(r>0)near(q[1],2*q[0]);
  const m=ballLambert([-p[2],p[0],-p[1]]);
  near(m[0],-q[2]);near(m[1],q[0]);near(m[2],-q[1]);
}
for(const r of [.01,.3,.8,1.2]){
  const e=1e-6,R=ballLambert([r,0,0])[0],dr=(ballLambert([r+e,0,0])[0]-ballLambert([r-e,0,0])[0])/(2*e);
  near(dr*(R/r)**2,ballLambertWeight([r,0,0],1),2e-8);
}
const ideasData=JSON.parse(fs.readFileSync('site_template/construction_examples.json','utf8'));
const rows=ideasData.ball;
const trials=ideasData.ballGrid;
assert.deepStrictEqual(rows.map(d=>d.q),[9,21,25,51]);
assert.ok(rows.every(d=>d.mapped.radius<d.physical.radius));
assert.ok(trials.every(d=>d.result<=d.n&&d.start.visible>0&&d.sol.visible>0));
const en=JSON.parse(fs.readFileSync('i18n/en.json','utf8'));
for(const lang of ['en','de','ru','zh']){
  const T=JSON.parse(fs.readFileSync('i18n/'+lang+'.json','utf8'));
  for(const k of ['idea_ball1_h','idea_ball1','idea_ball2_h','idea_ball2','ideaBallPhysical','ideaBallLambert','ideaBallMetric','trigTagBall','symReadRoundBall']){
    assert.ok(T[k],k);if(lang!=='en')assert.equal(T._source[k],crypto.createHash('sha256').update(JSON.stringify(en[k])).digest('hex').slice(0,16));
  }
}
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_disk_construction_lambert_documentation(self):
        script = r"""
const fs=require('fs'), assert=require('assert'), crypto=require('crypto');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b));
function element(tag){
  return {tag,children:[],dataset:{},textContent:'',innerHTML:'',
    append(...children){for(const c of children){c.parentNode=this;this.children.push(c);}},
    replaceChildren(){this.children=[];},
    querySelectorAll(tag){return this.children.filter(c=>c.tag===tag);},
    remove(){this.parentNode.children=this.parentNode.children.filter(c=>c!==this);}};
}
const els={};
for(const id of ['ideas-cards','ideas-title','ideas-intro','ideas-toc'])els['#'+id]=element('div');
const $=id=>els[id],document={createElement:element};
let LANG='en',T,ideasRendered=null,ID_FIG=[],workspace='ideas';
const st={dom:'disk'},DOM={disk:{lab:{en:'Disk',de:'Kreisscheibe',ru:'Круг',zh:'圆盘'}}};
const t=k=>T[k],idRun=()=>{};
const idFigDiskRuns=()=>({nodes:[element('figure')],figs:[{}]}),idFigSphereCoordinates=()=>{},idFigSphereFull=()=>{};
const idFigInterval=()=>{},idFigTriOctant=()=>{},idFigTriTurn=()=>{},idFigTriRemove=()=>{},idFigTriFills=()=>{},idFigSqRemove=()=>{};
eval(read('var ID_SECTIONS=', "window.addEventListener('resize',function(){if(workspace==='ideas'"));
const en=JSON.parse(fs.readFileSync('i18n/en.json','utf8'));
for(const lang of ['en','de','ru','zh']){
  LANG=lang;T=JSON.parse(fs.readFileSync('i18n/'+lang+'.json','utf8'));
  renderIdeas(false);
  const items=els['#ideas-toc'].children[0].children;
  assert.equal(items.length,3);
  assert.equal(items[0].children[0].textContent,T.ideaMain1);
  assert.deepStrictEqual(items[0].children[1].children.map(a=>a.href),['#idea-disk1']);
  assert.equal(items[1].children[0].textContent,T.ideaMain2);
  assert.deepStrictEqual(items[1].children[1].children.map(a=>a.href),['#idea-disk2','#idea-disk3']);
  assert.equal(items[2].children[0].textContent,T.ideaMain4);
  assert.deepStrictEqual(items[2].children[1].children.map(a=>a.href),['#idea-disk4']);
  assert.equal(T.idea_disk4_h,T.idea_tri6_h);
  const cards=els['#ideas-cards'].children;
  assert.equal(cards.length,4);
  for(const [i,key] of ['disk1','disk2','disk3','disk4'].entries()){
    assert.equal(cards[i].id,'idea-'+key);
    assert.equal(cards[i].children[0].textContent,T['idea_'+key+'_h']);
    assert.equal(cards[i].children[1].innerHTML,T['idea_'+key]);
    assert.equal(cards[i].children[2].children[0].tag,'figure');
  }
  for(const s of ['R<sup>2</sup> = 1 − √(1 − r<sup>2</sup>)','w/(2√(1 − r<sup>2</sup>))','486'])
    assert.ok(T.idea_disk1.includes(s),lang+' missing '+s);
  for(const s of ['r = R√(2 − R<sup>2</sup>)','√(1 − r<sup>2</sup>) = 1 − R<sup>2</sup>',
                  '119 → 117 → 116','481 → 479 → 475 → 471 → 469 → 468'])
    assert.ok(T.idea_disk2.includes(s),lang+' missing '+s);
  for(const s of ['m = ⌈(d + 1)/2⌉','2m','469','467','465','463','462','458','85'])
    assert.ok(T.idea_disk3.includes(s),lang+' missing '+s);
  const proofStatus={
    en:'The final 462-node PI rule subsequently passed the strict interval proof',
    de:'Die endgültige PI-Regel mit 462 Knoten bestand anschließend den strengen Intervallbeweis',
    ru:'Окончательное PI-правило с 462 узлами впоследствии прошло строгую интервальную проверку',
    zh:'最终的 462 节点 PI 规则随后通过了严格的区间证明'
  };
  assert.ok(cards[2].children[1].innerHTML.includes(proofStatus[lang]),lang+' missing proved result');
  for(const s of ['(ih<sub>x</sub>, jh<sub>y</sub>)','(i + 1/2)h<sub>x</sub>','R = √(X<sup>2</sup> + Y<sup>2</sup>) &lt; 1',
                  '465','463','461','459','462','231 → 229 → 225'])
    assert.ok(T.idea_disk4.includes(s),lang+' missing '+s);
  if(lang!=='en'){
    for(const k of ['idea_disk1_h','idea_disk1','trigTagDisk','idea_disk2_h','idea_disk2','idea_disk3_h','idea_disk3','idea_disk4_h','idea_disk4']){
      const hash=crypto.createHash('sha256').update(JSON.stringify(en[k])).digest('hex').slice(0,16);
      assert.equal(T._source[k],hash,lang+' stale '+k);
    }
  }
}
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_disk_angle_lambert_coordinates(self):
        script = r"""
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b));
const st={trig:true,dom:'disk',fn:'test'}, HPI=Math.PI/2;
const DOM={disk:{dim:2},sphere:{dim:3},ball:{dim:3},square:{dim:2,box:true}};
eval(read('function trigOn(', 'function drawTrigTag('));
DOM.disk.verts=diskCircle();
const near=(a,b,tol=1e-10)=>assert.ok(Math.abs(a-b)<tol,a+' != '+b);
const distance=(p,q)=>Math.hypot(p[0]-q[0],p[1]-q[1]);
for(const r of [0,1e-9,.1,.5,.9,.999999,1,1.00001,1.2,2]){
  for(const a of [0,.5,2,Math.PI,-Math.PI,4]){
    const p=[r*Math.cos(a),r*Math.sin(a)],q=trigPt('disk',p);
    assert.ok(q.every(Number.isFinite));
    near(distance(trigInv('disk',q),p),0);
    if(r>1)assert.ok(Math.hypot(...q)>1);
    if(r===1)near(Math.hypot(...q),1,2e-8);
    assert.ok(Number.isFinite(trigWeight('disk',p,.01)));
  }
}
assert.deepStrictEqual(trigPt('disk',[0,0]),[0,0]);
near(trigWeight('disk',[0,0],.25),.125);
assert.ok(distance(trigPt('disk',[-.7,1e-9]),trigPt('disk',[-.7,-1e-9]))<2e-9);
for(const p of [[0,0],[.2,.3],[.6,-.4],[.9,0],[1.2,.1]]){
  const h=1e-6;
  const dx=trigPt('disk',[p[0]+h,p[1]]).map((v,i)=>(v-trigPt('disk',[p[0]-h,p[1]])[i])/(2*h));
  const dy=trigPt('disk',[p[0],p[1]+h]).map((v,i)=>(v-trigPt('disk',[p[0],p[1]-h])[i])/(2*h));
  const J=dx[0]*dy[1]-dx[1]*dy[0];
  near(J,trigWeight('disk',p,1),2e-7);
}
for(const v of diskCircle())near(Math.hypot(...trigPt('disk',v)),1,2e-8);
assert.equal(diskCircle().length,96);
// Sphere uses QSC, not longitude/latitude; its equal-area weights are unchanged.
near(trigPt('sphere',[0,1,0])[0],QSC_H);
near(trigPt('sphere',[0,0,1])[1],2*QSC_H);
near(trigWeight('sphere',[0,0,1],.25),.25);
near(trigPt('square',[.5,0])[0],1/3);
st.trig=false;
assert.deepStrictEqual(trigPt('disk',[.2,.3]),[.2,.3]);
assert.equal(trigWeight('disk',[.2,.3],.1),.1);
st.trig=true;
// Geometry sampling uses the inverse map, retaining original function coordinates.
var exCache={};const fdef=()=>p=>p[0]*p[0]+p[1]*p[1];
eval(read('function lcg(seed)', 'function drawEx'));
const mesh=exGeom();
for(const j of [0,5,17,34]){
  const p=mesh.V[j*35+6];near(Math.hypot(...trigPt('disk',p)),j/34,2e-8);
  near(p[2],p[0]*p[0]+p[1]*p[1]);
}
assert.ok(html.includes("st.dom==='disk'?polyArea(VV)"));
const cellApi=new Function("$","DOM","st","isBox","lastCol","gl","cssv","t",
  "function glNodes(m){return gl(m);}" + read("function polyClip(","function figureTicks(") +
  "\nreturn {cells2,polyArea,trigPt};"
)(()=>null,DOM,st,d=>!!DOM[d].box,p=>p[p.length-1],()=>({x:[],w:[]}),()=>"#000",k=>k);
const four={n:4,pts:[[.5,0,Math.PI/4],[0,.5,Math.PI/4],[-.5,0,Math.PI/4],[0,-.5,Math.PI/4]]};
const polys=cellApi.cells2(four,DOM.disk);
const area=polys.reduce((a,p)=>a+cellApi.polyArea(p.map(q=>cellApi.trigPt("disk",q))),0);
near(area,cellApi.polyArea(DOM.disk.verts),1e-6);
assert.ok(area>3.1&&area<Math.PI);

assert.ok(html.includes("else if(st.dom==='disk'){diskCircle().forEach"));
assert.ok(html.includes("st={...saved,trig:true,edge:true,size:true"));
// Quantitative regression on the actual atlas PI rule, not a synthetic grid.
const rule=JSON.parse(fs.readFileSync('rules/atlas/asym/PI/disk/CA-B2-51-486-PI-MPC.json','utf8'));
const rows=rule.nodes,cv=a=>{const m=a.reduce((s,v)=>s+v,0)/a.length;return Math.sqrt(a.reduce((s,v)=>s+(v-m)**2,0)/a.length)/m;};
const oldPt=p=>[Math.atan2(p[1],p[0])/Math.PI,2*Math.hypot(p[0],p[1])-1];
const oldWeight=p=>{const r=Math.hypot(p[0],p[1]),rw=Math.sqrt(p[2]/Math.PI),ra=Math.max(0,r-rw),rb=Math.min(1,r+rw);return p[2]/Math.max(1e-6,(ra+rb)/2*.5*Math.PI);};
const nearD=points=>points.map((p,i)=>Math.min(...points.map((q,j)=>i===j?Infinity:distance(p,q))));
const oldCV=cv(rows.map(p=>Math.sqrt(oldWeight(p)))),newCV=cv(rows.map(p=>Math.sqrt(trigWeight('disk',p,p[2]))));
const oldNN=cv(nearD(rows.map(oldPt))),newNN=cv(nearD(rows.map(p=>trigPt('disk',p))));
assert.equal(rows.length,486);
assert.ok(newCV<.12&&newCV<oldCV/4,[oldCV,newCV]);
assert.ok(newNN<.19&&newNN<oldNN/3,[oldNN,newNN]);
// Real rule canvas rendering: projected circle, physical marker area, hit testing,
// zoom/pan, and exterior-aware fit through the existing common drawing entry.
Object.assign(DOM.disk,{c:[0,0],s:1.1,vol:Math.PI});
Object.assign(st,{R2:[[1,0,0],[0,0,-1],[0,1,0]],edge:true,size:true,sym:false,pack:false,cells:false,dance:false});
const window={devicePixelRatio:1},hov={i:-1},workspace='rule';
const r={n:rows.length,deg:51,pts:rows,_orb:{onMirror:rows.map(()=>false)}};
const canvas={clientWidth:400,clientHeight:400,width:400,height:400,getBoundingClientRect:()=>({left:0,top:0})},cvAlt={};
const paths=[];let path=[];
const ctx=new Proxy({}, {get:(o,k)=>k==='beginPath'?()=>{path=[];}:k==='moveTo'||k==='lineTo'?(x,y)=>path.push([x,y]):k==='closePath'?()=>{}:k==='stroke'?()=>{if(path.length)paths.push(path.slice());}:()=>{},set:()=>true});
const zoomCtx=()=>1, octOn=()=>false, shpOn=()=>false, shpDet=()=>1;
const dot3=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),cssv=()=>'',parse=()=>[0,0,0];
const drawTrigTag=()=>{},figureTicks=()=>{},viewRule=()=>r,figureRepresentatives=()=>rows.map(()=>1),drawMirrorSides=()=>{},histAny=()=>false,histSel=()=>true,lerpc=(a,b,t)=>a;
const lastCol=p=>p[p.length-1],clearHover=()=>{},inDomain=(dom,p)=>Math.hypot(p[0],p[1])<=1+1e-12;
eval(read('function gaussGuidesAvailable(', 'function shellGuideLevels('));
eval(read('var angleBoundaryCache=', 'function inDomain('));
st.guides=true;
eval(read('function hitNode(', '/* One deterministic'));
drawRuleCanvas(canvas,ctx);
assert.equal(paths[0].length,96);
for(const p of paths[0])near(Math.hypot(p[0]-200,p[1]-200),170,2e-5);
for(const p of canvas._pts){
  const u=trigPt('disk',rows[p.i]);
  near(p.x,200+170*u[0],2e-5);near(p.y,200-170*u[1],2e-5);
  near(p.r,Math.max(.8,170*Math.sqrt(trigWeight('disk',rows[p.i],rows[p.i][2])/Math.PI)),2e-5);
}
assert.ok(cv(canvas._pts.map(p=>p.r))<.12);
canvas.__zm={z:2,x:12,y:-7};const hit=canvas._pts[100];
assert.equal(hitNode(canvas,{clientX:2*hit.x+12,clientY:2*hit.y-7},false),hit.i);
const bounds=ruleViewBounds('disk',false,p=>{const q=trigPt('disk',p);return{x:q[0],y:q[1]};},{pts:[[1.2,0,1]]});
assert.ok(bounds[2]>1&&bounds[0]<-.99999);
console.log({oldCV,newCV,oldNN,newNN});
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_lazy_point_chunks_versioned_stable_paths_and_retry(self):
        script = r"""
const fs=require('fs'), assert=require('assert'), zlib=require('zlib');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b));
const key='tetra~low', version='0123456789abcdef0123456789abcdef';
const PTS_HASH={[key]:'pts-tetra-low.json.gz?v='+version};
var PTS_BASE, PTS_ST, PTS_STALE, PTS_CH, PTS_NEED, PTS_ID, VIEWC, exErrCache, exErrExactCache;
var ATLAS, DATA, OUTR, LIT, st={dom:'tetra'}, calls, queue, reloads;
const rid='CA-T3-01-1-PI-MPC', map={[rid]:[[.25,.25,.25,1/6]]};
const location={reload(){reloads++;}};
function viewer(){ensurePts(st.dom);}
function exChart(){ensurePts(st.dom);}
function renderComparison(){ensurePts(st.dom);ensureRule(ATLAS.families[0].rules.tetra[0]);}
function fetch(url,options){
  calls.push([url,options.cache]);
  const response=queue.shift();
  if(response instanceof Error)return Promise.reject(response);
  assert.ok(response,'unexpected request');
  return Promise.resolve(response);
}
function decoded(v,points=map){
  return new Response(JSON.stringify({version:v,points}),{headers:{'content-encoding':'gzip'}});
}
function raw(v,points=map){
  return new Response(zlib.gzipSync(JSON.stringify({version:v,points})));
}
eval(read('function hydratePts(dom,map)', '/* true when everything the current figures draw'));
function reset(base,baseUri){
  PTS_BASE=new URL(base,baseUri).href;PTS_ST={tetra:'idle'};PTS_STALE={};PTS_CH={};PTS_NEED={};
  PTS_ID={[rid]:key}; VIEWC={};exErrCache={};exErrExactCache={};calls=[];queue=[];reloads=0;
  ATLAS={families:[{rules:{tetra:[{id:rid}]}}]};
  DATA={tetra:{1:{id:rid}}}; OUTR={tetra:{1:{id:rid}}}; LIT={tetra:[{id:rid}]};
}
function assertHydrated(){
  for(const r of [ATLAS.families[0].rules.tetra[0],DATA.tetra[1],OUTR.tetra[1],LIT.tetra[0]])
    assert.deepStrictEqual(r.pts,map[rid]);
}
function assertUnhydrated(){
  for(const r of [ATLAS.families[0].rules.tetra[0],DATA.tetra[1],OUTR.tetra[1],LIT.tetra[0]])
    assert.strictEqual(r.pts,undefined);
}
(async()=>{
  for(const [base,uri,prefix] of [
    ['data/','https://example.test/cubature_atlas/','https://example.test/cubature_atlas/data/'],
    ['../data/','https://example.test/cubature_atlas/de/','https://example.test/cubature_atlas/data/'],
    ['data/','https://example.test/cubature_atlas/pr-preview/pr-12/','https://example.test/cubature_atlas/pr-preview/pr-12/data/'],
    ['../data/','https://example.test/cubature_atlas/pr-preview/pr-12/zh/','https://example.test/cubature_atlas/pr-preview/pr-12/data/']
  ]){
    reset(base,uri); queue=[raw(version)];
    await ensureChunk(key);assertHydrated();
    assert.deepStrictEqual(calls,[[prefix+PTS_HASH[key],'default']]);assert.equal(PTS_CH[key],'ready');
  }
  reset('data/','https://example.test/cubature_atlas/');
  queue=[decoded('other'),decoded(version)];
  await ensureChunk(key);assertHydrated();assert.equal(PTS_CH[key],'ready');
  assert.deepStrictEqual(calls.map(c=>c[1]),['default','reload']);assert.equal(reloads,0);

  reset('data/','https://example.test/cubature_atlas/');
  queue=[decoded('other'),decoded('other')];
  await ensureChunk(key);assertUnhydrated();
  assert.equal(PTS_ST.tetra,'err');assert.equal(PTS_CH[key],'err');assert.equal(PTS_STALE.tetra,true);
  viewer();exChart();renderComparison();assert.equal(calls.length,2);assert.equal(reloads,0);
  retryPts('tetra');assert.equal(reloads,1);assert.equal(calls.length,2);assertUnhydrated();

  reset('data/','https://example.test/cubature_atlas/');
  queue=[new Response('',{status:404}),new Response('',{status:410})];
  await ensureChunk(key);assertUnhydrated();assert.equal(PTS_STALE.tetra,true);retryPts('tetra');assert.equal(reloads,1);

  reset('data/','https://example.test/cubature_atlas/');
  queue=[new Error('offline'),new Response('',{status:503})];
  await ensureChunk(key);assertUnhydrated();assert.equal(PTS_ST.tetra,'err');assert.equal(PTS_STALE.tetra,undefined);
  viewer();exChart();renderComparison();assert.equal(calls.length,2);
  queue=[decoded(version)];retryPts('tetra');
  for(let i=0;i<20&&PTS_CH[key]!=='ready';i++)await new Promise(resolve=>setTimeout(resolve,5));
  assertHydrated();assert.equal(reloads,0);assert.equal(calls.length,3);
  assert.ok(html.includes("$('#cmp-retry').onclick=function(){retryPts(st.dom)"));
  assert.ok(html.includes("if(PTS_ST[st.dom]==='err'){retryPts(st.dom);viewer()"));
  assert.ok(html.includes("msg.onclick=function(){retryPts(dom)"));
})().catch(err=>{console.error(err);process.exitCode=1;});
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_chart_hover_symbols_match_plot(self):
        script = r"""
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const SERCOL={noise:'--unused'}, SERSYM={noise:'plus'}, SERSTY={};
const shapes=['circle','square','diamond','tri','hex','tria','cross','plus',
              'pent','star','left','right','ring','box'];
for(const shape of shapes){
  SERSYM[shape]=shape;
  SERCOL[shape]='--'+shape;
}
function el(tag,attrs,parent){
  const node={tag,attrs,children:[],
    setAttribute(k,v){this.attrs[k]=v;},
    get innerHTML(){return this.children.map(c=>c.outerHTML).join('');},
    get outerHTML(){return '<'+tag+Object.entries(this.attrs).map(([k,v])=>' '+k+'="'+v+'"').join('')+'>'+this.innerHTML+'</'+tag+'>';}};
  if(parent)parent.children.push(node);
  return node;
}
eval(html.slice(html.indexOf('function symD('),html.indexOf('function legSvg(')));
for(const shape of shapes.concat(['noise'])){
  for(const hollow of [false,true]){
    const plotted=symEl(null,shape,6,6,3.2,hollow);
    assert.ok(chartTipSymbol(shape,hollow).includes(plotted.outerHTML),shape);
  }
}
assert.ok(chartTipSymbol('tria',false).includes('fill="var(--tria)"'));
assert.ok(chartTipSymbol('tria',true).includes('fill="var(--surface)"'));
assert.ok(chartTipSymbol('ring',false).includes('fill="var(--surface)"'));
assert.ok(chartTipSymbol('box',false).includes('fill="var(--surface)"'));
assert.ok(chartTipSymbol('cross',false).includes('fill="none"'));
assert.ok(chartTipSymbol('noise',false).includes('stroke="var(--s-abz)"'));
assert.ok(chartTipSymbol('tria',true,false,.32).includes('opacity="0.32"'));
SERSTY.low=[2,'2 4']; SERCOL.low='--s-low';
const line=chartTipSymbol('low',false,true);
assert.ok(line.includes('<line ')&&line.includes('stroke-dasharray="2 4"'));
assert.ok(!line.includes('<path ')&&!line.includes('<circle '));
assert.ok(!html.includes('<span class="csw" style="background:'));
assert.ok(html.includes('chartTipSymbol(o.k,false,!eff&&NO_RULE[o.k])'));
assert.ok(html.includes('chartTipSymbol(best.key,best.hollow,false,best.opacity)'));
assert.ok(html.includes('chartTipSymbol(selk,rw.err/ev<1e-16||logs[nn-1]<=FLOOR)'));
assert.ok(html.includes("chartTipSymbol('noise',false)"));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_sphere_qsc_coordinates_and_construction(self):
        script = r"""
const fs=require('fs'), assert=require('assert'), crypto=require('crypto');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b));
const st={trig:true,dom:'sphere'}, HPI=Math.PI/2, DOM={sphere:{dim:3}};
eval(read('function trigOn(', 'function drawTrigTag('));
const near=(a,b,tol=1e-10)=>assert.ok(Math.abs(a-b)<tol,a+' != '+b);
const unit=p=>{const r=Math.hypot(...p);return p.map(v=>v/r)};
const dis=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
for(let f=0;f<6;f++){
  const p=QSC_N[f],q=sphereQSC(p);near(q[0],QSC_H*QSC_C[f][0]);near(q[1],QSC_H*QSC_C[f][1]);near(dis(sphereQSCInv(q),p),0);
  for(const a of [-.9,-.3,0,.2,.9])for(const b of [-.8,-.4,0,.6,.95]){
    const p0=unit(p.map((v,i)=>v+a*QSC_U[f][i]+b*QSC_V[f][i])),q0=trigPt('sphere',p0);
    assert.equal(sphereQSCFace(p0),f);assert.ok(q0.every(Number.isFinite));
    assert.ok(Math.abs(q0[0]/QSC_H-QSC_C[f][0])<=1+1e-12);assert.ok(Math.abs(q0[1]/QSC_H-QSC_C[f][1])<=1+1e-12);
    near(dis(trigInv('sphere',q0),p0),0,1e-9);near(trigWeight('sphere',p0,.01),.01);
    if(a!==0&&b!==0&&Math.abs(a)!==Math.abs(b)){
      const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
      const u=unit(cross(p0,QSC_U[f])),v=cross(p0,u),h=1e-6;
      function diff(t){const ap=sphereQSC(unit(p0.map((v,i)=>v+h*t[i]))),am=sphereQSC(unit(p0.map((v,i)=>v-h*t[i])));return ap.map((v,i)=>(v-am[i])/(2*h))}
      const dx=diff(u),dy=diff(v);near(Math.abs(dx[0]*dy[1]-dx[1]*dy[0]),1,2e-6);
    }
  }
}
near(6*4*QSC_H*QSC_H,4*Math.PI);assert.equal(sphereQSCFace([1,1,1]),0);assert.equal(sphereQSCFace([0,1,1]),2);
for(const p of [[0,0,0],[1.5,0,0],[.5,.4,.3],[1,1,1]])assert.ok(sphereQSC(p).every(Number.isFinite));
st.trig=false;assert.deepStrictEqual(trigPt('sphere',[0,1,0]),[0,1,0]);
const en=JSON.parse(fs.readFileSync('i18n/en.json','utf8'));
for(const lang of ['en','de','ru','zh']){
 const T=JSON.parse(fs.readFileSync('i18n/'+lang+'.json','utf8'));
 for(const k of ['trigTagSphere','idea_sphere1_h','idea_sphere1','idea_sphere2_h','idea_sphere2','idea_sphere3_h','idea_sphere3','idea_sphere4_h','idea_sphere4','symDom_sphere','symx_sphere_full','symx_sphere_central']){
 assert.ok(T[k],lang+' '+k);if(lang!=='en')assert.equal(T._source[k],crypto.createHash('sha256').update(JSON.stringify(en[k])).digest('hex').slice(0,16));}
 assert.ok(T.idea_sphere1.includes('QSC'));assert.ok(T.idea_sphere3.includes('HEALPix'));assert.ok(T.symx_sphere_full.includes('48'));
}
assert.ok(html.includes("sphere:[['sphere1',1,idFigSphereCoordinates]"));
assert.ok(html.includes("['sphere4',4,idFigSphereFull]"));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_round_symmetry_and_construction_figures(self):
        script = r"""
const fs=require('fs'), assert=require('assert'), crypto=require('crypto');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b));
const dot3=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),cross3=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const sySameP=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]))<1e-9;
eval(read('var SY_SQ3=', '/* ---- figures ---- */'));
eval(read('var SY_KEYS=', 'function symAnchor('));
eval(read('function syUnit(', 'function sySphericArc('));
const area=P=>P.reduce((a,p)=>{for(let j=1;j+1<p.length;j++)a+=2*Math.atan2(Math.abs(dot3(p[0],cross3(p[j],p[j+1]))),1+dot3(p[0],p[j])+dot3(p[j],p[j+1])+dot3(p[j+1],p[0]));return a;},0);
for(const key of SY_KEYS.sphere){const g=syGroup('sphere',key),p=sySphericPiece(g.hs);assert.ok(Math.abs(area(p)*g.G.length-4*Math.PI)<1e-9,key);for(const poly of p)for(const x of poly){assert.ok(Math.abs(Math.hypot(...x)-1)<1e-12);assert.ok(g.hs.every(a=>dot3(a,x)<1e-10));}const n=syUnit([.31,.84,-.23]),front=p.map(v=>sySphericClip(v,n)),back=p.map(v=>sySphericClip(v,n.map(x=>-x)));assert.ok(Math.abs(area(front)+area(back)-area(p))<1e-9);}
eval(read('function syDiskSpec(', 'function syDrawDisk('));assert.equal(syDiskSpec('c2').order,2);assert.equal(syDiskSpec('d2').order,4);assert.equal(syDiskSpec('d6').order,12);assert.equal(syDiskSpec('none').order,1);
assert.ok(html.includes("if(dom==='sphere'||(dom==='ball'||dom==='space_gauss'))return syDrawRound(fig,grp,ctx,C,sel)"));
assert.ok(html.includes("if(fig.dom==='disk')return syDrawDisk(fig)"));
const data=JSON.parse(fs.readFileSync('site_template/construction_examples.json','utf8')).round;
for(const [k,n,m] of [['lambert',220,220],['qsc',220,220],['fibonacci',220,220],['healpix',300,220],['full',220,252],['diskUniform',111,111],['diskGauss',225,225],['diskSquare',121,121],['diskInterleaved',231,225]]){const r=data[k],d=k.startsWith('disk')?2:3;assert.equal(r.start.length,n);assert.equal(r.sol.length,m);for(const p of r.start.concat(r.sol)){assert.equal(p.length,d+1);assert.ok(p[d]>0);if(d===3)assert.ok(Math.abs(Math.hypot(...p.slice(0,3))-1)<2e-7);else assert.ok(Math.hypot(...p.slice(0,2))<=1+1e-7);}}
const en=JSON.parse(fs.readFileSync('i18n/en.json','utf8'));for(const lang of ['en','de','ru','zh']){const T=JSON.parse(fs.readFileSync('i18n/'+lang+'.json','utf8'));for(const k of Object.keys(en).filter(k=>k.startsWith('ideaRound')||['symReadSphere','symReadRoundBall','symDiskMaps','symDiskNone','symDiskCyclic','symDiskDihedral','symDiskRead'].includes(k))){assert.ok(T[k],lang+' '+k);if(lang!=='en')assert.equal(T._source[k],crypto.createHash('sha256').update(JSON.stringify(en[k])).digest('hex').slice(0,16));}}
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_sphere_angle_view_stays_front_facing(self):
        script = r"""
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b));
const HPI=Math.PI/2, DOM={
  sphere:{dim:3,c:[0,0,0],s:1,verts:[[0,0,0]]},
  cube:{dim:3,c:[0,0,0],s:1,verts:[[-1,-1,-1],[1,1,1]],box:true}
};
eval(read('function rotYP(', '/* Canvas zoom'));
eval(read('function trigOn(', 'function trigInv('));
eval(read('function gaussGuidesAvailable(', 'function shellGuideLevels('));
eval(read('function draw(){', 'var last=0,drag=null'));
function canvas(){
  const handlers={};
  return {clientWidth:400,clientHeight:400,width:400,height:400,
    getContext:()=>ctx,addEventListener:(name,fn)=>handlers[name]=fn,
    fire:(name,e)=>handlers[name](e),setPointerCapture(){}};
}
const ctx=new Proxy({}, {get:()=>()=>{},set:()=>true});
const cv=canvas(), alt=canvas(), $=id=>alt;
const st={dom:'sphere',R:rotYP(-.7,.45),auto:true,trig:false,guides:true};
const r={n:3,pts:[[1,0,0,1],[0,1,0,1],[0,0,1,1]],_orb:{onMirror:[false,false,false]}};
const workspace='rule', window={devicePixelRatio:1}, hov={i:-1,pin:false};
const zoomCtx=()=>1, octOn=()=>false, shp=(dom,x,y,z)=>[x,y,z];
const dot3=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0), cssv=()=>'', parse=()=>[0,0,0];
const drawTrigTag=()=>{}, viewRule=()=>r, figureRepresentatives=()=>[1,1,1];
const inSymDomain=()=>true,histAny=()=>false,histSel=()=>true,lerpc=(a,b,t)=>a;
const lastCol=p=>p[p.length-1],visA=true,visC=false,requestAnimationFrame=()=>{};
const PTS_ST={}, hitNode=()=>1, updateHistSelection=()=>{}, clearHover=()=>{hov.i=-1;hov.pin=false;};
const ruleOrbits=()=>({oid:[0,1,2],orbits:[[0],[1],[2]]}), renderTip=()=>{}, placeTip=()=>{};
eval(read('var last=0,drag=null',"document.addEventListener('keydown',function(e){if(e.key==='Escape'&&(hov.pin"));
const positions=c=>c._pts.slice().sort((a,b)=>a.i-b.i).map(q=>[q.x,q.y,q.z]);
const pointer=(x,y)=>({pointerId:1,clientX:x,clientY:y,pointerType:'mouse'});
draw();
const cart=positions(cv), angles=positions(alt);
assert.deepStrictEqual(angles.map(p=>p[2]),[0,0,0]);
assert.ok(angles[1][0]>angles[0][0]&&angles[2][1]<angles[0][1]);
assert.strictEqual(angles[0][1],angles[1][1]);
cv.fire('pointerdown',pointer(10,10));
cv.fire('pointermove',pointer(60,40));
cv.fire('pointerup',pointer(60,40));
assert.notDeepStrictEqual(positions(cv),cart);
assert.deepStrictEqual(positions(alt),angles);
const turned=positions(cv);
loop(100);
assert.notDeepStrictEqual(positions(cv),turned);
assert.deepStrictEqual(positions(alt),angles);
const before=JSON.stringify(st.R);
alt.fire('pointerdown',pointer(10,10));
alt.fire('pointermove',pointer(60,40));
alt.fire('pointerup',pointer(60,40));
assert.strictEqual(JSON.stringify(st.R),before);
alt.fire('pointerdown',pointer(10,10));
alt.fire('pointerup',pointer(10,10));
assert.strictEqual(hov.i,1);
assert.strictEqual(hov.pin,true);
clearHover();
st.dom='cube';st.guides=false;
draw();
const cubeAngles=positions(alt);
cv.fire('pointerdown',pointer(10,10));
cv.fire('pointermove',pointer(60,40));
cv.fire('pointerup',pointer(60,40));
assert.notDeepStrictEqual(positions(alt),cubeAngles);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_comparison_distances_effective_counts_and_deltas(self):
        script = """
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const DOM={interval:{dim:1,box:true,vol:2},pyramid:{dim:3,vol:4/3}};
const lastCol=p=>p[p.length-1];
eval(html.slice(html.indexOf('function edgeDist('),html.indexOf('function centreEdgeDist(')));
eval(html.slice(html.indexOf('function comparisonNumbers('),html.indexOf('function comparisonHint(')));
function close(x,y){assert.ok(Math.abs(x-y)<1e-12,[x,y].join(' != '));}
const measured=comparisonNumbers('interval',{n:3,deg:5,interpolation:{degree:2,condition:1.5}});
const unmeasured=comparisonNumbers('interval',{n:3,deg:5});
const missing=comparisonNumbers('interval',{missing:true,n:3,deg:5});
const number=new Intl.NumberFormat('en');
assert.strictEqual(comparisonInterpolationDegreeText(measured,number),'2');
assert.strictEqual(comparisonInterpolationDegreeText(unmeasured,number),'≥ 2');
assert.strictEqual(comparisonInterpolationDegreeText(missing,number),'—');
assert.strictEqual(unmeasured.interpolationDegree,undefined);
assert.strictEqual(unmeasured.interpolationCondition,undefined);
const equal=comparisonNumbers('interval',{n:2,pts:[[-.5,1],[.5,1]]});
close(equal.distance,60);
close(equal.effective,2);
const weighted=comparisonNumbers('interval',{n:3,pts:[[-1,1/3],[0,4/3],[1,1/3]]});
close(weighted.effective,2);
close(weighted.distance,0);
const pyramid=p=>comparisonNumbers('pyramid',{n:1,pts:[[...p,4/3]]}).distance;
close(pyramid([0,0,.1]),.1);
close(pyramid([.6,0,.3]),.1/Math.sqrt(2));
assert.ok(pyramid([.6,0,.5])<0);
assert.strictEqual(comparisonDelta(30,27,false),-3);
close(comparisonDelta(4,5,true),25);
close(comparisonDelta(-4,-3,true),25);
assert.strictEqual(comparisonDelta(0,5,true),null);
assert.strictEqual(comparisonDelta(undefined,5,false),null);
assert.strictEqual(comparisonDelta(1,1+Number.EPSILON,false),0);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_rules_of_unknown_domain_are_skipped(self):
        """Data of a domain the page does not support yet must not break page start-up."""
        script = r"""
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const a=html.indexOf('var KNOWN_DOMAINS=');
const b=html.indexOf('\n',html.indexOf('KNOWN_DOMAINS.forEach(function(d){DATA[d]'));
assert.ok(a>0&&b>a,'KNOWN_DOMAINS block missing');
const ATLAS={families:[{rules:{interval:[{n:1}],tesseract:[{n:52}],pentatope:[{n:1}],sphere3:[{n:8}],hyperball:[{n:1}],torus:[{n:3}],knot:[{n:3}],hyper4:[{n:5}]}},{role:'x'}]};
const DATA={},CERT={},LIT={};
eval(html.slice(a,b));
assert.deepStrictEqual(Object.keys(ATLAS.families[0].rules),['interval','tesseract','pentatope','sphere3','hyperball','torus']);
assert.ok(DATA.tesseract&&DATA.pentatope&&DATA.interval&&DATA.sphere&&DATA.ball&&DATA.disk&&DATA.shell&&DATA.torus&&DATA.cylinder&&DATA.cone&&!DATA.knot);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_gauss_product_rules_of_new_domains(self):
        """The on-demand product rules of shell, cylinder, cone and torus integrate monomials exactly."""
        script = r"""
const fs=require('fs'),assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const a=html.indexOf('var grc={}'),b=html.indexOf('var irc={}'),c0=html.indexOf('function gaussJacobi('),c1=html.indexOf('\nfunction ',html.indexOf('function gaussJacobiInterlaced(')+10);
const DOM={shell:{dim:3},torus:{dim:3},cylinder:{dim:3},cone:{dim:3},sphere:{dim:3},disk:{dim:2}};
const isBox=()=>false;var gjc={},gic={},glc={};var MAX_PRODUCT_4D_POINTS=65536;function gaussCount4(){return 0;}const HPI=Math.PI/2;
eval(html.slice(html.indexOf('function glNodes('),html.indexOf('\nfunction ',html.indexOf('function glNodes(')+10)));eval(html.slice(c0,c1));eval(html.slice(a,b));
function df(n){return n<=0?1:n*df(n-2);}
const PI=Math.PI;
var GL={};function mkGL(m){const z=[],w=[];for(let i=0;i<Math.ceil(m/2);i++){let x=Math.cos(PI*(i+.75)/(m+.5));for(let it=0;it<100;it++){let p0=1,p1=x;for(let k=2;k<=m;k++){const p2=((2*k-1)*x*p1-(k-1)*p0)/k;p0=p1;p1=p2;}const dp=m*(x*p1-p0)/(x*x-1);const dx=p1/dp;x-=dx;if(Math.abs(dx)<1e-16)break;}let p0=1,p1=x;for(let k=2;k<=m;k++){const p2=((2*k-1)*x*p1-(k-1)*p0)/k;p0=p1;p1=p2;}const dp=m*(x*p1-p0)/(x*x-1);z.push(Math.abs(x)<1e-15?0:-x);w.push(2/((1-x*x)*dp*dp));}return [z,w];}for(let m=1;m<=30;m++)GL[m]=mkGL(m);
function diskI(a,b){return a%2||b%2?0:2*PI*df(a-1)*df(b-1)/(df(a+b)*(a+b+2));}
const exact={
 cylinder:(a,b,c)=>c%2?0:diskI(a,b)*2/(c+1),
 cone:(a,b,c)=>diskI(a,b)/(a+b+c+3),
 shell:(a,b,c)=>{if(a%2||b%2||c%2)return 0;const k=a+b+c;const ang=4*PI*df(a-1)*df(b-1)*df(c-1)/df(k+1);return ang*(1-Math.pow(.5,k+3))/(k+3);},
};
for(const d of Object.keys(exact)){const g=gaussRule(d,9);let worst=0;
 for(let a=0;a<=9;a++)for(let b=0;a+b<=9;b++)for(let c=0;a+b+c<=9;c++){let s=0;g.pts.forEach(p=>s+=p[3]*p[0]**a*p[1]**b*p[2]**c);worst=Math.max(worst,Math.abs(s-exact[d](a,b,c)));}
 console.log(d,g.n,worst);assert.ok(worst<1e-12);}
// torus: area 8 pi^2, int (x^2+y^2) = 44 pi^2 (see tests/test_torus.py)
const t=gaussRule('torus',9);let A=0,Q=0;t.pts.forEach(p=>{A+=p[3];Q+=p[3]*(p[0]**2+p[1]**2);});
console.log('torus',t.n,A/(PI*PI),Q/(PI*PI));assert.ok(Math.abs(A-8*PI*PI)<1e-9&&Math.abs(Q-44*PI*PI)<1e-8);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_comparison_symmetry_inclusion(self):
        script = r"""
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
eval(html.split('\n').find(line=>line.startsWith('function dot3(')));
eval(html.slice(html.indexOf('var SY_SQ3='),html.indexOf('var SY_FIG=')));
eval(html.slice(html.indexOf('function comparisonSymmetry('),html.indexOf('function renderComparison(')));
for(const dom of Object.keys(SY_GEN)){
  for(const key of Object.keys(SY_GEN[dom])){
    assert.strictEqual(comparisonSymmetry(dom,'full',key),key!=='none');
    assert.strictEqual(comparisonSymmetry(dom,'none',key),key==='none');
  }
}
assert.ok(comparisonSymmetry('square','chiral','central'));
assert.ok(!comparisonSymmetry('square','chiral','mirror'));
assert.ok(comparisonSymmetry('square','axes','axis_mirror'));
assert.ok(!comparisonSymmetry('square','axes','mirror'));
assert.ok(comparisonSymmetry('tetra','s4','c2'));
assert.ok(comparisonSymmetry('tetra','c3v','mirror'));
assert.ok(comparisonSymmetry('cube','d3d','central'));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_comparison_defaults_and_degree_changes(self):
        script = """
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const tabs=[...html.matchAll(/data-workspace-tab="([^"]+)"/g)];
assert.strictEqual(tabs.at(-1)[1],'comparison');
const comparison=html.split('<section id="comparison"')[1].split('</section>')[0];
for(const suffix of ['-a', '-b']){
  assert.ok(comparison.includes('<input id="cmp-degree'+suffix+'"'));
  assert.ok(comparison.includes('<output for="cmp-degree'+suffix+'">'));
}
assert.strictEqual(comparison.match(/data-delta="-1"/g).length,2);
assert.strictEqual(comparison.match(/data-delta="1"/g).length,2);
eval(html.slice(html.indexOf('function comparisonCatalog('),html.indexOf('var comparisonSides=')));
eval(html.slice(html.indexOf('function changeComparisonDegree('),html.indexOf("$('#cmp-shared').onchange")));
eval(html.slice(html.indexOf('function comparisonStep('),html.indexOf('function renderComparisonControls(')));
const pi={id:'pi',role:'pi'}, sym={id:'minimal_fully_symmetric'}, lit={role:'literature',id:'lit'};
const rules=[['PI',8,16,pi],['sym',8,19,sym],['lit',8,20,lit],['lit2',8,22,lit],
  ['higher',9,22,lit],['higherSym',9,24,sym],['solo',10,29,pi]]
  .map(([id,deg,n,family])=>({rule:{id,deg,n},family}));
const pair=(ids,degree)=>comparisonPair(rules,ids,degree).map(item=>item.rule.id);
assert.deepStrictEqual(pair([],8), ['sym','lit']);
assert.deepStrictEqual(pair(['bad','stale'],8), ['sym','lit']);
assert.deepStrictEqual(pair(['lit','lit2'],8), ['lit','lit2']);
assert.deepStrictEqual(pair(['PI','higher'],8), ['PI','higher']);
assert.deepStrictEqual(pair([],10), ['solo','solo']);
const DOM={triangle:{dim:2}};
const st={dom:'triangle',pair:['PI','sym']},ruleCatalog={triangle:rules};
let viewer=rules[3].rule;
function upperViewRule(){return viewer;}
compareViewedRule();
assert.deepStrictEqual(pair(st.pair,11),['lit2','sym']);
st.pair=['PI','sym'];
assert.strictEqual(comparisonStep(rules,pi,8,1),10);
assert.strictEqual(comparisonStep(rules,sym,8,1),9);
assert.strictEqual(comparisonStep(rules,pi,10,-1),8);
assert.strictEqual(comparisonStep(rules,sym,9,1),null);
assert.strictEqual(comparisonStep(rules,pi,9,-1),8);
changeComparisonDegree(comparisonStep(rules,sym,8,1));
assert.deepStrictEqual(st.pair,['pi@9','higherSym']);
st.pair=['sym','lit'];
changeComparisonDegree(9,1);
assert.deepStrictEqual(st.pair,['sym','higher']);
changeComparisonDegree(9);
assert.deepStrictEqual(st.pair,['higherSym','higher']);
changeComparisonDegree(10);
assert.deepStrictEqual(st.pair,['minimal_fully_symmetric@10','lit@10']);
const missing=comparisonPair(rules,st.pair,8);
assert.ok(missing.every(item=>item.rule.missing));
assert.deepStrictEqual(missing.map(item=>item.family),[sym,lit]);
changeComparisonDegree(8,1);
assert.deepStrictEqual(st.pair,['minimal_fully_symmetric@10','lit']);
changeComparisonDegree(8);
assert.deepStrictEqual(st.pair,['sym','lit']);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    def test_rule_index_degree_uses_data_cell_typography(self):
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            html = fh.read()
        # Row headings keep their bold emphasis but inherit the same type size
        # and line-height as the numeric data cells, not the column header font.
        self.assertIn('#all-rules tbody th[scope="row"]{font:inherit;font-weight:600;letter-spacing:normal}', html)
        self.assertIn("degreeHeading.scope='row'", html)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_rounding_estimate_depends_only_on_the_node_count(self):
        script = """
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const section=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const EXMX=()=>3, st={src:'found'}, ruleFor=(d,n)=>n===2?null:{pts:Array(4*n)};
eval(section('function noiseOf(', 'var glc={};'));
eval(section('function noiseSeries(', 'function exStem('));
assert.strictEqual(noiseOf(1),2*Number.EPSILON);
assert.deepStrictEqual(noiseBounds('cube'),[4*Number.EPSILON,NaN,2*Math.sqrt(12)*Number.EPSILON]);
const curve=noiseSeries(1000,-15);
assert.strictEqual(curve[0].N,1);
assert.strictEqual(curve[0].l,-15);
assert.strictEqual(curve[curve.length-1].N,1000);
assert.strictEqual(curve[curve.length-1].l,Math.log10(noiseOf(1000)));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_equidistant_example_series(self):
        script = """
const fs = require('fs'), assert = require('assert');
const html = fs.readFileSync('site_template/index.html','utf8');
const section = (start,end) => html.slice(html.indexOf(start),html.indexOf(end,html.indexOf(start)));
const irc={}, DOM={interval:{dim:1,box:true}}, st={fn:'cos'}, EXMX=()=>200;
const quality={geometry:2,weights:1};eval(section('function ruleCost(', 'function qualityForDomain('));
const ruleFor=(dom,n,k)=>interpRule(k,n);
eval(section('function symN(', 'var D1SRC').replace('/*__NEWTON_COTES__*/null',
    fs.readFileSync(0,'utf8')));
eval(section('var DELTA=', 'function exprText('));
eval(section('function evalRulePts(', '/* Estimate of the relative rounding'));
eval(section('var tsCache=', '/* ----------'));
assert.deepStrictEqual(newtonCotesWeights(3),[1/3,4/3,1/3]);
const normSrc=()=>st.src;
st.src='nc';
st.dom='interval';
for(const k of FNL('interval')){
    st.fn=k;
    const f=fdef('interval',k);
    const exact=k==='cos'?2+2*Math.sin(1):1;
    const series=typeSeries('interval','nc',f,exact,Math.abs(exact),-16);
    assert.strictEqual(series.length,200);
    for(const n of [1,3,27,29,51,101,200]){
        const rule=interpRule('nc',n);
        const sum=rule.pts.reduce((s,[x,w])=>s+w*f([x]),0);
        assert.strictEqual(ruleValue('interval',n,k),sum);
        assert.strictEqual(series[n-1].err,Math.abs(sum-exact)/Math.abs(exact));
        assert(!('q' in ncTable[rule.n]));
    }
    if(k==='cos')assert(series[199].err>1);
}
eval(section('function ncPointRows(', 'function renderPtxt('));
st.dom='interval';
for(const n of [1,3,27,29,51,201]){
    const rule=interpRule('nc',n);
    const csv=formatRule(rule,DOM.interval,'csv').trim().split('\\n').slice(1);
    assert.deepStrictEqual(csv.map(line=>line.split(';').slice(1).map(Number)),rule.pts);
    assert.strictEqual(csv.length,rule.n);
    const sum=csv.reduce((s,line)=>{
        const w=line.split(';')[2], parts=w.split('.');
        return s+BigInt(parts[0]+(parts[1]||'').padEnd(120,'0'));
    },0n);
    const error=sum-2n*10n**120n;
    assert(error<10n**72n && error>-(10n**72n));
    for(const fmt of ['py','jl','m']){
        assert(formatRule(rule,DOM.interval,fmt).includes(csv[0].split(';')[2]));
    }
}

"""
        table = build_atlas.load_newton_cotes()
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True, input=table, text=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_example_reference_integrals_are_precomputed(self):
        script = r"""
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const DOM={interval:{dim:1,box:true},triangle:{dim:2},square:{dim:2,box:true},
  tetra:{dim:3},cube:{dim:3,box:true},pyramid:{dim:3},prism:{dim:3},
  sphere:{dim:3},ball:{dim:3},disk:{dim:2},shell:{dim:3},torus:{dim:3},cylinder:{dim:3},cone:{dim:3},tesseract:{dim:4,box:true},pentatope:{dim:4},hyperball:{dim:4},sphere3:{dim:4},
line_gauss:{dim:1},plane_gauss:{dim:2},space_gauss:{dim:3},hyperspace_gauss:{dim:4}};
eval(read('var DELTA=', 'function exprText('));
eval(read('var REFERENCE_INTEGRALS=', 'function poRule('));
assert.deepStrictEqual(Object.keys(REFERENCE_INTEGRALS).sort(),Object.keys(DOM).sort());
for(const dom of Object.keys(DOM)){
  assert.deepStrictEqual(Object.keys(REFERENCE_INTEGRALS[dom]).sort(),FNL(dom).sort());
  for(const k of FNL(dom)){
    const r=exactValue(dom,k);
    assert.ok(Number.isFinite(r.val),dom+'/'+k);
    assert.ok(r.src==='A'||r.src==='R');
    assert.strictEqual(exactValue(dom,k),r);
  }
}
assert.strictEqual(Object.values(REFERENCE_INTEGRALS).reduce((n,r)=>n+Object.keys(r).length,0),139);
// 60-digit exponential divided difference and independent one-dimensional integral.
assert.strictEqual(exactValue('triangle','gosc').val,-0.033213774365191025);
assert.strictEqual(exactValue('square','cos').val,4);
assert.strictEqual(exactValue('cube','cos').val,8);
// Independent Fourier formulas for the true 4*pi surface and 4*pi/3 volume.
const R=2*Math.hypot(1,Math.PI,2), phase=1+Math.PI+2;
const sphere=r=>4*Math.PI*Math.sin(r)/r;
const ball=r=>4*Math.PI*(Math.sin(r)-r*Math.cos(r))/(r*r*r);
const near=(a,b)=>assert.ok(Math.abs(a-b)<2e-15*Math.max(1,Math.abs(b)),[a,b]);
near(exactValue('sphere','cos').val,4*Math.PI+Math.cos(phase)*sphere(R));
near(exactValue('ball','cos').val,4*Math.PI/3+Math.cos(phase)*ball(R));
near(exactValue('sphere','sin').val,Math.sin(1)*sphere(4*Math.sqrt(3)));
near(exactValue('ball','sin').val,Math.sin(1)*ball(4*Math.sqrt(3)));
const shifted=Math.sin(7*Math.sqrt(3))/(7*Math.sqrt(3));
near(exactValue('sphere','sinc').val,sphere(14)*shifted);
near(exactValue('ball','sinc').val,ball(14)*shifted);
near(exactValue('disk','sinc').val,2*Math.PI*(1-Math.cos(7))/49);
assert.strictEqual(exactValue('prism','runge').val,0.051216089063281366);
assert.strictEqual(exactValue('pyramid','runge').val,0.04516870174128487);

assert.ok(!html.includes('function refIntegral(')&&!html.includes('function analytic('));
assert.ok(!html.includes('refCache')&&!html.includes('window.__selftest='));
const st={dom:'triangle',fn:'gosc',src:'found'}, normSrc=()=>st.src, EXMX=()=>1;
const quality={geometry:2,weights:1};eval(read('function ruleCost(', 'function qualityForDomain('));
const ruleFor=()=>({n:1,pts:[[0,0,1]]}), viewRuleAt=()=>ruleFor();
eval(read('function evalRulePts(', '/* Estimate of the relative rounding'));
eval(read('var exErrCache=', 'function fnButtons('));
for(const fn of [exErrors,exErrorsExact]){
  const r=fn(),q=fdef(st.dom,st.fn)([0,0]);
  assert.strictEqual(r.ex,exactValue(st.dom,st.fn));
  assert.strictEqual(r.rows[0].err,Math.abs(q-r.ex.val));
}
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    def test_template_scripts_parse_cleanly_in_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        scripts = re.findall(r"<script>([\s\S]*?)</script>", tpl)
        self.assertGreaterEqual(len(scripts), 1)
        for idx, body in enumerate(scripts):
            js = re.sub(r"__[A-Z0-9_]+__", "null", body)
            proc = subprocess.run(
                [node, "-e", "new Function(require('fs').readFileSync(0,'utf8'))"],
                input=js, text=True, capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, f"Script #{idx} syntax error:\n{proc.stderr}")

    def test_efficiency_counts_use_smallest_rule_of_exactly_that_degree(self):
        # A rule beaten by a rule of higher degree with fewer nodes is dropped, as in the table.
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        helper = tpl[tpl.index("function ruleCost("):tpl.index("function qualityForDomain(")] + tpl[tpl.index("function efficiencyCounts("):tpl.index("function chartLabel(")]
        harness = """
const st = {dom: 'square'},quality={geometry:2,weights:1};
const MX = () => 6;
const EFF_FAMILIES = {test: {rules: {square: [
  {deg: 2, n: 8}, {deg: 3, n: 9}, {deg: 5, n: 8}, {deg: 5, n: 10}
]}}};
""" + helper + """
const result = efficiencyCounts('test');
if (JSON.stringify(result) !== JSON.stringify([null, 8, null, null, 8, null])) {
  throw Error(JSON.stringify(result));
}
quality.geometry=3;
const partial={deg:5,n:7,embedding:{points:4,shared:2,extra:2,evaluations:9}};
const full={deg:5,n:10,embedding:{points:5,shared:5,extra:0,evaluations:10}};
EFF_FAMILIES.test.rules.square=[partial,full,{deg:3,n:5,embedding:{points:2,shared:1,extra:1,evaluations:6}}];
const pairs=efficiencyCounts('test');
if(JSON.stringify(pairs)!==JSON.stringify([null,null,6,null,9,null]))throw Error(JSON.stringify(pairs));
if(ruleCost(partial)!==9||ruleRank(partial,full)>=0||partial.n!==7)throw Error('wrong pair ranking');
"""
        proc = subprocess.run([node, "-e", harness], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_partial_embedding_selection_cost_keeps_high_nodes(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const quality={geometry:3,weights:1},fmt=String;
eval(read('function pairDegree(', 'function qualityForDomain('));
const p=(id,n,lower,shared)=>({id,deg:5,n,embedding:{degree:3,points:lower,shared,extra:lower-shared,evaluations:n+lower-shared},src:id});
const partial=p('partial',7,4,2),full=p('full',10,5,5),tooExpensive=p('low-high-count',6,5,1),tied=p('tied',9,5,5);
const list=[tooExpensive,full,tied,partial];
const famOf=()=>({f:{rules:{square:list}}}),isF=()=>true;
eval(read('function famRule(', '/* literature count of exactly degree'));
eval(read('function selectLiterature(', 'function rebuildColumns('));
assert.strictEqual(famRule('f:test','square',4),null);
assert.strictEqual(famRule('f:test','square',5).id,'partial');
assert.strictEqual(famRule('f:test','square',5).n,7);
assert.strictEqual(exactBest(list,5).id,'partial');
const selection=selectLiterature(5,[],list,{},[]);
assert.strictEqual(selection.rule.id,'partial');
assert.strictEqual(selection.n,9);
assert.strictEqual(selection.rule.n,7);
quality.geometry=1;
assert.strictEqual(exactBest(list,5).id,'low-high-count');
assert.strictEqual(famRule('f:test','square',5).n,6);
assert.strictEqual(selectLiterature(5,[],list,{},[]).n,6);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    def test_figure_search_angle_scales(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        helpers = tpl[tpl.index("function figureTaylorDegree("):tpl.index("function figureTicks(")]
        gl = tpl[tpl.index("function gl(m)"):tpl.index("/* ---------- Gebiete", tpl.index("function gl(m)"))]
        harness = """
const HPI = Math.PI / 2;
""" + helpers + gl + """
function near(a,b) { if (Math.abs(a-b)>1e-12) throw Error(a+' != '+b); }
near(figureTaylor(0.5, 1), 0.5);
near(figureTaylor(0.5, 3), 0.5+0.125/6);
near(figureTaylor(0.5, 4), figureTaylor(0.5, 3));
near(figureTaylor(0.5, 5), 0.5+0.125/6+3*Math.pow(0.5,5)/40);
near(figureTaylor(-1, 5), -figureTaylor(1, 5));
const c=figureScaleTicks('cart',5), a=figureScaleTicks('angle',5), t=figureScaleTicks('taylor',5);
for(const [i,h] of [[0,24],[32,20],[16,16],[8,12],[4,8],[2,4],[1,0]])near(figureTickHeight(i,64),h);
for(const kind of ['cart','angle','taylor']){
  const ticks=figureScaleTicks(kind,80);
  const fn=kind==='cart'?x=>x:kind==='angle'?Math.asin:x=>figureTaylor(x,81);
  const high=fn(1);
  for(const tick of ticks.slice(1,-1)){
    const half=32,index=Math.round(fn(tick.x)/high*half);
    near(fn(tick.x),high*index/half);
    near(tick.height,figureTickHeight(index,half));
  }
  near(fn(ticks.find(t=>t.height===20&&t.x>0).x),high/2);
}
for(const [ticks,fn] of [[c,x=>x],[a,Math.asin],[t,x=>figureTaylor(x,5)]]){
  if(ticks.length!==65||ticks.some(t=>t.height<=0))throw Error('all regular ticks must remain visible');
  const active=ticks.filter(t=>t.alpha===1);
  if(active.length!==5||ticks.filter(t=>t.alpha===.5).length!==60)throw Error('degree 5 opacity levels');
  for(let i=0;i<5;i++){
    near(fn(active[i].x),fn(1)*(i-2)/2);
    near(active[i].height,[24,20,24,20,24][i]);
  }
}
if(a[0].label!=='−π/2'||a[a.length-1].label!=='π/2'||!a.some(t=>t.x===0&&t.height===24))throw Error('labels');
if(!(figureTaylor(1,5)<HPI)) throw Error('Taylor endpoint must not be normalized');
for(let n=1;n<=199;n++){
  const degree=figureTaylorDegree(n),N=figureLegendreOrder(n);
  if(degree!==2*N-1||degree!==(n%2?n:n+1))throw Error('Taylor degree N='+N);
  if(n%2===0&&!(figureTaylor(1,degree)>figureTaylor(1,n)))throw Error('missing extra Taylor term');
  if(n%2===0){
    const even=figureScaleTicks('taylor',n),odd=figureScaleTicks('taylor',n+1);
    if(JSON.stringify(even)!==JSON.stringify(odd))throw Error('paired degrees must have identical Taylor scales');
  }
  const ticks=figureScaleTicks('taylor',n);
  const endpoint=figureTaylor(1,degree);
  if(ticks[ticks.length-1].label!==endpoint.toFixed(3))throw Error('Taylor endpoint degree');
}
if(figureLegendreOrder(16)!==9||figureLegendreOrder(33)!==17)throw Error('Legendre order');
for(let N=1;N<=100;N++){
  const roots=gl(N).x, delta=Math.PI/(N+.5);
  near(figureLegendrePhase(0,N),0);
  near(figureLegendrePhase(1,N),HPI*(N+1)/(N+.5));
  near(figureLegendrePhase(-1,N),-HPI*(N+1)/(N+.5));
  const ticks=figureScaleTicks('legendre',2*N-1);
  for(let i=0;i<N;i++){
    near(figureLegendrePhase(roots[i],N),(i-(N-1)/2)*delta);
    const tick=ticks.find(t=>Math.abs(t.x-roots[i])<1e-12);
    const rank=Math.ceil(Math.abs(i-(N-1)/2)),half=Math.min(32,figureTickBudget(2*N-1)/2);
    const level=rank===0?0:Math.log2(half)-Math.min(Math.log2(half),Math.log2(rank&-rank));
    if(!tick||tick.height!==24-4*level||tick.height<=0)throw Error('missing or incorrectly graded node tick N='+N);
  }
  const middle=ticks.filter(t=>t.x===0);
  if(middle.length!==1||middle[0].height!==24)throw Error('missing unique central major tick N='+N);
  if(ticks.length!==N+2+(N%2===0?1:0))throw Error('unexpected extra phase ticks');
  const cap=figureTickBudget(2*N-1);
  const half=Math.min(32,cap/2);
  for(const tick of ticks.slice(1,-1)){
    const rank=Math.ceil(Math.abs(ticks.indexOf(tick)-(ticks.length-1)/2));
    near(tick.height,figureTickHeight(rank,half));
  }
  // The endpoint phase is exactly one node spacing beyond the last root.
  near(figureLegendrePhase(1,N)-figureLegendrePhase(roots[N-1],N),delta);
  const boundaryRank=Math.ceil((N+1)/2);
  const boundaryLevel=Math.log2(half)-Math.min(Math.log2(half),Math.log2(boundaryRank&-boundaryRank));
  const boundaryHeight=24-4*boundaryLevel;
  near(ticks[0].alpha,ticks.length<=cap?1:.5);
  near(ticks[ticks.length-1].alpha,ticks[0].alpha);
  near(ticks[0].height,boundaryHeight);
  near(ticks[ticks.length-1].height,boundaryHeight);
  for(const kind of ['cart','angle','taylor','legendre']){
    const marks=figureScaleTicks(kind,2*N-1);
    const count=marks.filter(t=>t.height>0&&(t.alpha==null||t.alpha===1)).length;
    const cap=Math.pow(2,1+Math.floor(Math.log2(N)));
    if(kind==='legendre'?count>cap:count!==Math.min(64,cap)+1)throw Error('opaque tick budget '+kind+' N='+N+' '+count);
    if(kind!=='legendre'&&(marks.length!==65||marks.some(t=>t.height<=0||![.5,1].includes(t.alpha))))throw Error('regular tick visibility');
    if(!marks[0].label||!marks[marks.length-1].label)throw Error('missing endpoint label');
    for(let i=0;i<marks.length;i++){
      near(marks[i].x,-marks[marks.length-1-i].x);
      near(marks[i].height,marks[marks.length-1-i].height);
      if(marks[i].alpha!==marks[marks.length-1-i].alpha)throw Error('asymmetric opacity');
    }
  }
  if(N%2===0){
    for(const root of roots.slice(N/2-1,N/2+1)){
      const tick=ticks.find(t=>Math.abs(t.x-root)<1e-12);
      if(!tick||tick.height>=24)throw Error('double central major tick N='+N);
    }
  }
  for(let i=0;i<ticks.length;i++){
    near(ticks[i].x,-ticks[ticks.length-1-i].x);
    near(ticks[i].height,ticks[ticks.length-1-i].height);
  }
  let prev=-Infinity;
  for(let i=0;i<=2000;i++){
    const u=figureLegendrePhase(-1+2*i/2000,N);
    if(!(u>prev))throw Error('nonmonotone N='+N);
    prev=u;
  }
}
for(const kind of ['cart','angle']){
  const low=figureScaleTicks(kind,5),high=figureScaleTicks(kind,80);
  for(let i=0;i<low.length;i++){
    near(low[i].x,high[i].x);near(low[i].height,high[i].height);
    near(high[i].alpha,1);
  }
}
const ticks38=figureScaleTicks('legendre',38);
const positive38=ticks38.filter(t=>t.x>0&&t.x<1).map(t=>t.height);
if(positive38.join(',')!=='8,12,8,16,8,12,8,20,8,12')throw Error('degree 38 tick hierarchy');
const ticks66=figureScaleTicks('legendre',66);
const middle66=ticks66.findIndex(t=>t.x===0);
if(middle66<0||ticks66[middle66].height!==24||
   ticks66[middle66-1].height>=24||ticks66[middle66+1].height>=24)throw Error('degree 66 double central tick');
const ticks84=figureScaleTicks('legendre',84);
if(ticks84[0].height!==8||ticks84[ticks84.length-1].height!==8)throw Error('degree 84 boundary tick hierarchy');
const ticks80=figureScaleTicks('legendre',80);
const heights80=new Set(ticks80.map(t=>t.height));
if(ticks80.filter(t=>t.height>0).length>64)throw Error('degree 80 tick budget');
const roots80=gl(41).x;
const major80=roots80.map(x=>ticks80.find(t=>Math.abs(t.x-x)<1e-12).height);
if(new Set(major80).size<5)throw Error('root ticks are not hierarchically graded at degree 80');
if(figureAxisTitle('taylor',80,'x')!=='arcsinTaylor₈₁(x)'||figureAxisTitle('legendre',80,'x')!=='LegendrePhase₄₁(x)')throw Error('subscript axis title');
const squareAxes=figureAxes('square',{dim:2,box:true,c:[0,0]});
if(squareAxes.length!==4)throw Error('four square edges');
for(let i=0;i<4;i++){
  const axis=squareAxes[i],k=i%2,fixed=1-k;
  near(axis.a[k],-1);near(axis.b[k],1);
  near(axis.a[fixed],axis.b[fixed]);
  near(Math.abs(axis.a[fixed]),1);
}
if(new Set(squareAxes.map(a=>JSON.stringify(a))).size!==4)throw Error('duplicate square edges');
const cube={dim:3,box:true,c:[0,0,0],
  verts:[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],
  edges:[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]};
const fixed=JSON.stringify(figureAxes('cube',cube));
for(const perspective of [false,true])for(let i=0;i<24;i++)for(let j=0;j<=12;j++){
  const yaw=i*Math.PI/12,pitch=j*Math.PI/12-Math.PI/2;
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  const proj=p=>{const x=p[0],y=p[1],z=p[2],x1=cy*x+sy*z,z1=-sy*x+cy*z,y1=cp*y-sp*z1,z2=sp*y+cp*z1,k=perspective?1/(1-z2*.18):1;return {x:400+100*x1*k,y:400-100*y1*k};};
  const axes=figureAxes('cube',cube,proj);
  if(JSON.stringify(axes)!==fixed)throw Error('cube axis identity changes with camera');
  if(axes.length!==4||new Set(axes.map(a=>JSON.stringify([a.a,a.b]))).size!==4)throw Error('four distinct cube edges');
  for(const a of axes){
    const changed=a.a.map((v,k)=>v!==a.b[k]).filter(Boolean).length;
    if(!a.outer||changed!==1||a.a[a.coord]!==-1||a.b[a.coord]!==1)throw Error('not a positive-oriented cube edge');
    for(let k=0;k<3;k++)if(k!==a.coord)near(Math.abs(a.a[k]),1);
  }
}
for(const dim of [2,3]){
  const c=Array(dim).fill(1/(dim+1)),verts=[Array(dim).fill(0),...c.map((_,i)=>c.map((_,j)=>i===j?1:0))];
  const d={dim,c,verts,box:false},axes=figureAxes(dim===2?'triangle':'tetra',d);
  if(axes.length!==dim)throw Error('one axis per Cartesian coordinate');
  for(const [i,axis] of axes.entries()){
    if(!axis.outer||axis.a!==verts[0]||axis.b!==verts[i+1])throw Error('wrong Cartesian edge');
    for(const tick of figureScaleTicks('cart',33)){
      const p=figureAxisPoint(axis,tick.x);
      for(let j=0;j<dim;j++)near(p[j],j===i?(tick.x+1)/2:0);
    }
  }
}
"""
        proc = subprocess.run([node, "-e", harness], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_template_data_i_keys_exist_in_all_languages(self):
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        with open(os.path.join(ROOT, "i18n", "en.json"), encoding="utf8") as fh:
            en = json.load(fh)
        translated = {}
        for lang in ("de", "ru", "zh"):
            with open(os.path.join(ROOT, "i18n", lang + ".json"), encoding="utf8") as fh:
                translated[lang] = json.load(fh)
        keys = set(re.findall(r'data-i="([^"]+)"', tpl))
        self.assertTrue(keys)
        for k in sorted(keys):
            self.assertIn(k, en, f"data-i='{k}' missing from i18n/en.json")
            for lang, tr in translated.items():
                self.assertIn(k, tr, f"data-i='{k}' missing from i18n/{lang}.json")

    def test_404_router_handles_en_de_preview_and_invalid_paths(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        fams = [
            {"id": "xiao_gimbutas_2010", "role": "literature", "rules": [{"domain": "triangle"}]},
            {"id": "minimal_pi", "role": "pi", "rules": [{"domain": "tetra"}]},
            {"id": "polytopes_s3_2010", "role": "literature", "rules": [{"domain": "sphere3", "id": "CA-S3-03-8-PI-PS3"}]},
            {"id": "shukla_2026", "role": "literature", "rules": [{"domain": "tesseract", "id": "CA-C4-07-52-PI-SH"}]},
            {"id": "womersley_2018", "role": "literature", "rules": [{"domain": "sphere", "id": "CA-S2-03-6-PI-WO"}]},
            {"id": "gauss_kronrod", "role": "literature", "rules": [{"domain": "interval", "id": "CA-C1-05-3-PI-GK"}]},
            {"id": "diallo_worku_2026", "role": "literature", "rules": [{"domain": "prism", "id": "CA-W3-05-16-PI-DW"}]},
            {"id": "minimal_fully_symmetric", "role": "own", "rules": [{"domain": "ball"}, {"domain": "cube"}]},
        ]
        page = build_atlas.render_404(fams)
        m = re.search(r"<script>([\s\S]*?)</script>", page)
        self.assertIsNotNone(m)
        script = m.group(1)
        harness = """
const script = process.argv[1];
const cases = [
  ["/cubature_atlas/tetra/npi/8/", "", "", "/cubature_atlas/?dom=tetra&src=found&n=8"],
  ["/cubature_atlas/de/square/npo/12/", "?mode=rel", "#tbl", "/cubature_atlas/de/?dom=square&src=out&n=12&mode=rel#tbl"],
  ["/cubature_atlas/de/square/npi/12/", "?preferredSrc=f%3Aexample", "", "/cubature_atlas/de/?dom=square&src=found&n=12&preferredSrc=f%3Aexample"],
  ["/cubature_atlas/pr-preview/pr-412/cube/npi/53/", "", "", "/cubature_atlas/pr-preview/pr-412/?dom=cube&src=found&n=53"],
  ["/cubature_atlas/pr-preview/pr-412/de/triangle/xiao_gimbutas_2010/10/", "", "", "/cubature_atlas/pr-preview/pr-412/de/?dom=triangle&src=f%3Axiao_gimbutas_2010&n=10"],
  ["/square/", "", "", "/?dom=square"],
  ["/cubature_atlas/de/tesseract/lit/7/", "?tab=examples", "", "/cubature_atlas/de/?dom=tesseract&src=lit&n=7&tab=examples"],
  ["/cubature_atlas/zh/pentatope/npi/3/", "", "", "/cubature_atlas/zh/?dom=pentatope&src=found&n=3"],
  ["/cubature_atlas/de/hyperball/npi/5/", "?tab=domains", "", "/cubature_atlas/de/?dom=hyperball&src=found&n=5&tab=domains"],
  ["/cubature_atlas/zh/sphere3/npi/7/", "", "", "/cubature_atlas/zh/?dom=sphere3&src=found&n=7"],
  ["/cubature_atlas/zh/hypersphere/npi/7/", "", "", "/cubature_atlas/zh/?dom=sphere3&src=found&n=7"],
  ["/cubature_atlas/rules/literature/3d/sphere3/sym/polytopes_s3_2010/CA-S3-03-8-PI-PS3.json", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/literature/3d/hypersphere/sym/polytopes_s3_2010/CA-S3-03-8-PI-PS3.json"],
  ["/cubature_atlas/rules/literature/3d/hypersphere/sym/polytopes_s3_2010/CA-S3-03-8-PI-PS3.json", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/literature/3d/hypersphere/sym/polytopes_s3_2010/CA-S3-03-8-PI-PS3.json"],
  ["/cubature_atlas/rules/literature/4d/shukla_2026/tesseract/CA-C4-07-52-PI-SH.json", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/literature/4d/tesseract/asym/shukla_2026/CA-C4-07-52-PI-SH.json"],
  ["/cubature_atlas/rules/literature/4d/tesseract/asym/shukla_2026/CA-C4-07-52-PI-SH.json", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/literature/4d/tesseract/asym/shukla_2026/CA-C4-07-52-PI-SH.json"],
  ["/cubature_atlas/interval/lob/5/", "", "", "/cubature_atlas/?dom=interval&src=lob&n=5"],
  ["/cubature_atlas/de/cube/fully_symmetric/29/", "?tab=views", "#tbl", "/cubature_atlas/de/?dom=cube&src=f%3Aminimal_fully_symmetric&n=29&tab=views#tbl"],
  ["/cubature_atlas/ball/fully_symmetric/6/", "", "", "/cubature_atlas/?dom=ball&src=f%3Aminimal_fully_symmetric&n=7"],
  ["/cubature_atlas/rules/fully_symmetric/cube/CA-C3-29-1243-PI-SYM.json", "", "", "https://github.com/jukzi/cubature_atlas/blob/9866147f5494dcb832a2e3290818e6aca39c4ee9/rules/fully_symmetric/cube/CA-C3-29-1243-PI-SYM.json"],
  ["/cubature_atlas/tetra/invalid_src/8/", "", "", null],
  ["/cubature_atlas/rules/foo/square/", "", "", null],
  ["/cubature_atlas/rules/gauss_kronrod/interval/CA-C1-05-3-PI-GK.json", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/literature/1d/interval/sym/gauss_kronrod_1964/CA-C1-05-3-PI-GK.json"],
  ["/cubature_atlas/rules/womersley_2018/sphere/CA-S2-03-6-PI-WO.json", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/literature/2d/sphere/sym/womersley_2018/CA-S2-03-6-PI-WO.json"],
  ["/cubature_atlas/de/rules/literature/3d/diallo_worku_2026/prism/CA-W3-05-16-PI-DW.html", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/literature/3d/prism/sym/diallo_worku_2026/CA-W3-05-16-PI-DW.json"],
  ["/cubature_atlas/rules/foo/square/CA-C2-01-1-PI-T.html", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/foo/square/CA-C2-01-1-PI-T.json"],
  ["/cubature_atlas/de/rules/foo/square/CA-C2-01-1-PI-T.html", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/foo/square/CA-C2-01-1-PI-T.json"],
  ["/cubature_atlas/ru/cube/npi/8/", "", "", "/cubature_atlas/ru/?dom=cube&src=found&n=8"],
  ["/cubature_atlas/zh/rules/foo/square/CA-C2-01-1-PI-T.html", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/foo/square/CA-C2-01-1-PI-T.json"],
  ["/cubature_atlas/not-a-domain/", "", "", null],
];
for (const [pathname, search, hash, expected] of cases) {
  let replaced = null;
  const location = { pathname, search, hash, replace(u) { replaced = u; } };
  new Function("location", script)(location);
  if (replaced !== expected) {
    throw new Error(`For ${pathname}${search}${hash}: got ${replaced}, expected ${expected}`);
  }
}
"""
        proc = subprocess.run([node, "-e", harness, script], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, f"404 router test failed:\n{proc.stderr}")

    def test_view_caches_survive_dual_canvas_alternation(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        code = tpl[tpl.index("function polyClip("):tpl.index("function figureTicks(")]
        rule_path = os.path.join(ROOT, "rules", "atlas/asym/PI", "triangle", "CA-T2-05-7-PI-MPC.json")
        harness = """
const fs = require("fs");
const code = process.argv[1];
const rulePath = process.argv[2];
const DOM = {
  triangle: {dim:2, box:false, c:[1/3,1/3], s:1.7, verts:[[0,0],[1,0],[0,1]], edges:[[0,1],[1,2],[2,0]], vol:0.5}
};
const st = {dom:"triangle", n:5, equi:true, trig:false};
const api = new Function("$", "DOM", "st", "isBox", "lastCol", "gl", "cssv", "t",
  "function glNodes(m){return gl(m);}\\n" + code + "\\nreturn {cells2, nnRadii, figureScaleTicks, polyArea};"
)(()=>null, DOM, st, d=>DOM[d].box, p=>p[p.length-1], ()=>({x:[],w:[]}), ()=>"#000", k=>k);
const j = JSON.parse(fs.readFileSync(rulePath, "utf8"));
const r = {n: j.points, deg: j.degree, pts: j.nodes.map(p=>p.slice())};

st.trig = false;
const c0 = api.cells2(r, DOM.triangle);
const nn0 = api.nnRadii(r, DOM.triangle, 2);
st.trig = true;
const c1 = api.cells2(r, DOM.triangle);
const nn1 = api.nnRadii(r, DOM.triangle, 2);
st.trig = false;
if (api.cells2(r, DOM.triangle) !== c0) throw new Error("cells2 trig=false cache evicted");
if (api.nnRadii(r, DOM.triangle, 2) !== nn0) throw new Error("nnRadii trig=false cache evicted");
st.trig = true;
if (api.cells2(r, DOM.triangle) !== c1) throw new Error("cells2 trig=true cache evicted");
if (api.nnRadii(r, DOM.triangle, 2) !== nn1) throw new Error("nnRadii trig=true cache evicted");

const area0 = c0.reduce((s, pl) => s + api.polyArea(pl), 0);
const area1 = c1.reduce((s, pl) => s + api.polyArea(pl), 0);
if (Math.abs(area0 - 0.5) > 1e-3 || Math.abs(area1 - 0.5) > 1e-3) {
  throw new Error(`Unexpected total cell area: ${area0}, ${area1}`);
}
if (api.figureScaleTicks("taylor", 50) !== api.figureScaleTicks("taylor", 50)) {
  throw new Error("figureScaleTicks not cached");
}
"""
        proc = subprocess.run([node, "-e", harness, code, rule_path], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, f"Dual-canvas cache test failed:\n{proc.stderr}")

    def test_weight_histogram_bin_and_toggle(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        code = tpl[tpl.index("var histSelW="):tpl.index("function weightHist(")]
        harness = """
const code = process.argv[1];
let draws = 0;
const hov = {i: -1};
const rule = {pts: [[0, 0, 1e-3], [1, 0, -0.1]]};
const DOM = {square: {dim: 2, box: true}, triangle: {dim: 2}, tetra: {dim: 3}, cube: {dim: 3, box: true}, interval: {dim: 1}};
const st = {dom: "square", n: 10};
const api = new Function("$", "draw", "hov", "viewRule", "lastCol", "DOM", "st", code + "\\nreturn {weightHistBin, pickBin, activeHistBin, nodeHistBin, histSel, edgeDist, distHistBin, centreEdgeDist, clearHistSel, selW: histSelW, selD: histSelD, setHover: v => { histHover = v; }, setN: v => { distN = v; }};")(
  () => null, () => { draws += 1; }, hov, () => rule, p => p[p.length - 1], DOM, st
);
const bins = s => s === null ? null : [...s].sort((a, b) => a - b).join(",");
if (api.weightHistBin(-0.1) !== -1 || api.weightHistBin(0) !== -1) throw new Error("negative/zero bin");
if (api.weightHistBin(1e-9) !== 0) throw new Error("lower clamp");
if (api.weightHistBin(1e-6) !== 0) throw new Error("1e-6 bin");
if (api.weightHistBin(1e-3) !== 12) throw new Error("1e-3 bin");
if (api.weightHistBin(1.0) !== 23 || api.weightHistBin(5.0) !== 23) throw new Error("upper clamp");
api.pickBin(api.selW, 12, "one");
if (bins(api.selW) !== "12" || bins(api.activeHistBin()) !== "12" || draws !== 1) throw new Error("select bin");
api.setHover(5);
if (bins(api.activeHistBin()) !== "5,12") throw new Error("hover adds the bar under the pointer");
api.setHover(null);
if (bins(api.activeHistBin()) !== "12") throw new Error("leave restores pinned bins");
api.pickBin(api.selW, 14, "toggle");
if (bins(api.selW) !== "12,14") throw new Error("multi-select adds a bin");
api.pickBin(api.selW, 12, "toggle");
if (bins(api.selW) !== "14") throw new Error("multi-select removes a bin");
api.pickBin(api.selW, 3, "one");
if (bins(api.selW) !== "3") throw new Error("plain click replaces the selection");
api.pickBin(api.selW, 3, "one");
if (api.selW.size !== 0 || api.activeHistBin() !== null) throw new Error("deselect bin");
api.pickBin(api.selW, 7, "range");
if (bins(api.selW) !== "7") throw new Error("range without anchor selects one bar");
api.pickBin(api.selW, 4, "range");
if (bins(api.selW) !== "4,5,6,7") throw new Error("range selects the bars between anchor and click");
api.pickBin(api.selW, 10, "toggle");
api.pickBin(api.selW, 12, "range");
if (bins(api.selW) !== "4,5,6,7,10,11,12") throw new Error("range from the last clicked bar is added");
api.pickBin(api.selW, 12, "one");
api.pickBin(api.selW, 12, "one");
hov.i = 0;
if (api.nodeHistBin() !== 12) throw new Error("nodeHistBin positive");
hov.i = 1;
if (api.nodeHistBin() !== -1) throw new Error("nodeHistBin negative");
const near = (a, b) => Math.abs(a - b) < 1e-12;
if (!near(api.edgeDist("square", [0, 0]), Math.PI / 2) || !near(api.edgeDist("square", [1, 0]), 0)) throw new Error("square edge distance");
if (api.edgeDist("square", [1.5, 0]) !== -1) throw new Error("outside square");
st.dom = "triangle";
if (!near(api.edgeDist("triangle", [1 / 3, 1 / 3]), api.centreEdgeDist("triangle"))) throw new Error("triangle centre");
if (!near(api.centreEdgeDist("tetra"), Math.PI / 6)) throw new Error("tetra centre");
api.setN(10);
const h = Math.PI / 12, l = Math.pow(Math.sin(0.75 * h), 2);
const l2 = Math.pow(Math.sin(1.75 * h), 2);
if (api.distHistBin([l, l]) !== 0 || api.distHistBin([l2, l2]) !== 1 || api.distHistBin([-0.1, 0.2]) !== -1) throw new Error("distance bins");
st.dom = "square";
const g = Math.sqrt(3) * h;
if (api.distHistBin([Math.cos(0.66 * g), 0]) !== 0 || api.distHistBin([Math.cos(1.66 * g), 0]) !== 1) throw new Error("box shells");
st.dom = "triangle";
api.clearHistSel();
api.pickBin(api.selD, 0, "one");
if (!api.histSel([l, l, 1e-3]) || api.histSel([1 / 3, 1 / 3, 1e-3])) throw new Error("distance selection");
api.pickBin(api.selW, 0, "one");
if (api.histSel([l, l, 1e-3])) throw new Error("both selections combine");
"""
        proc = subprocess.run([node, "-e", harness, code], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, f"Histogram bin test failed:\n{proc.stderr}")

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_pyramid_product_and_angles(self):
        script = """
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const section=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const GL={3:[[Math.sqrt(.6),0],[5/9,8/9]]}, DOM={pyramid:{dim:3},cube:{dim:3,box:true}}, grc={}, st={trig:true};
eval(section('function gaussRule(', 'var irc='));
eval(section('var glc={};', 'function noiseSeries('));
eval(section('var HPI=Math.PI/2;', 'function drawTrigTag('));
const pts=gaussRule('pyramid',5).pts;
assert.equal(pts.length,27);
const sum=f=>pts.reduce((a,[x,y,z,w])=>a+w*f(x,y,z),0);
assert(Math.abs(sum(()=>1)-4/3)<1e-13);
assert(Math.abs(sum((x,y,z)=>x*x*z)-2/45)<1e-13);
for(const p of pts){
  const u=trigPt('pyramid',p), q=trigInv('pyramid',u);
  assert(Math.max(Math.abs(u[0]),Math.abs(u[1]))+u[2]<1);
  assert(q.every((x,i)=>Math.abs(x-p[i])<1e-13));
  assert(trigWeight('pyramid',p,p[3])>0);
}
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_four_dimensional_gauss_products(self):
        """Generate 4D products on demand and check every advertised low-degree moment."""
        script = r"""
const assert=require('assert'),fs=require('fs'),html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const GL=JSON.parse(fs.readFileSync(0,'utf8'));
const DOM={tesseract:{dim:4,box:true,vol:16},pentatope:{dim:4,box:false,vol:1/24},hyperball:{dim:4,box:false,vol:Math.PI**2/2},sphere3:{dim:4,box:false,vol:2*Math.PI**2}},st={fn:'test'};
const isBox=dom=>DOM[dom].box;
const STORED={gauss:{interval:[1,3,5,7,9,31,33]},lob:{interval:[1]}};
const symN=n=>n%2?n:n+1;
eval(read('var FORMULA=', '/* Family availability'));
eval(read('function inRepo(', 'function seriesOf('));
eval(read('var grc={};','var irc={};'));
eval(read('var glc={};','function noiseSeries('));
eval(read('function evalRulePts(', 'function ruleValue('));
eval(read('var gpCache={};','var litCache={};'));
const fact=n=>n<2?1:n*fact(n-1);
const round=dom=>['hyperball','sphere3'].includes(dom);
const ex=(dom,a)=>round(dom)?
  (a.some(k=>k%2)?0:a.reduce((p,k)=>p*fact(k)/(4**(k/2)*fact(k/2)),1)*Math.PI**2*(dom==='sphere3'?2:1)/fact(a.reduce((p,k)=>p+k/2,dom==='sphere3'?1:2))):
  dom==='tesseract'?a.reduce((p,k)=>p*(k%2?0:2/(k+1)),1):a.reduce((p,k)=>p*fact(k),1)/fact(a.reduce((p,k)=>p+k,4));
let maxError=0;
for(const dom of Object.keys(DOM)){
  assert(hasStored('gauss',dom));assert(inRepo('gauss',dom,33));assert(!inRepo('lob',dom,1));
  assert(!inRepo('gauss',dom,11));
  for(const m of [1,2,3,4,5,16]){
    const r=gaussRule(dom,2*m-1);
    assert.strictEqual(r.n,gaussCount4(dom,m));assert.strictEqual(r.pts.length,gaussCount4(dom,m));
    assert(r.pts.every(p=>p.length===5&&p[4]>0&&(round(dom)?(dom==='sphere3'?Math.abs(p.slice(0,4).reduce((a,b)=>a+b*b,0)-1)<1e-12:p.slice(0,4).reduce((a,b)=>a+b*b,0)<1):dom==='tesseract'?p.slice(0,4).every(x=>Math.abs(x)<1):p.slice(0,4).every(x=>x>0)&&p.slice(0,4).reduce((a,b)=>a+b,0)<1)));
    const n=2*m-1, powers=[];
    if(m<6){for(let a=0;a<=n;a++)for(let b=0;b<=n-a;b++)for(let c=0;c<=n-a-b;c++)for(let d=0;d<=n-a-b-c;d++)powers.push([a,b,c,d]);}
    else powers.push([0,0,0,0],[30,0,0,0],[0,31,0,0],[0,0,30,0],[0,0,0,31],[4,6,8,12]);
    for(const a of powers){
      const f=x=>a.reduce((z,k,i)=>z*x[i]**k,1);
      const err=Math.abs(evalRulePts(r.pts,4,f)-ex(dom,a))/DOM[dom].vol;
      maxError=Math.max(maxError,err);assert(err<2e-12,dom+' '+a+' '+err);
    }
    const f=x=>x[3]**2;
    assert(Math.abs(gaussProduct(dom,m,f)-evalRulePts(r.pts,4,f))<1e-14);
  }
  const cm=dom==='sphere3'?40:17;const cap=gaussRule(dom,2*cm-1);assert.strictEqual(cap.n,gaussCount4(dom,cm));assert.strictEqual(cap.pts,null);assert(cap.tooLarge);
}
const jacobi={};for(const a of [1,2,3])for(const m of [1,2,5,10,16])jacobi[a+'|'+m]=gaussJacobiInterlaced(m,a);
process.stdout.write(JSON.stringify({jacobi,maxError}));
"""
        import numpy as np
        from scipy.special import roots_jacobi
        proc = subprocess.run(["node", "-e", script], cwd=ROOT, check=True,
                              capture_output=True, text=True, input=json.dumps(build_atlas.stored_legendre()))
        out = json.loads(proc.stdout)
        for key, (x, w) in out["jacobi"].items():
            a, m = map(int, key.split("|"))
            X, W = roots_jacobi(m, a, 0)
            np.testing.assert_allclose(x, X, atol=1e-14, rtol=0)
            np.testing.assert_allclose(w, W, atol=2e-13, rtol=0)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_browser_gauss_rules_match_on_demand_products(self):
        """Compare stored interval rules and independently generated multidimensional products."""
        import glob
        import numpy as np
        script = """
const fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const section=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const GL=JSON.parse(fs.readFileSync(0,'utf8'));
const DOM={interval:{dim:1},square:{dim:2},triangle:{dim:2}}, isBox=d=>d!=='triangle', grc={};
eval(section('function gaussRule(', 'var irc='));
eval(section('var glc={};', 'function noiseSeries('));
const out={jacobi:{}};
for(const [dom,m] of JSON.parse(process.argv[1]))out[dom+m]=gaussRule(dom,2*m-1).pts;
out.stored=gaussRule('interval',201).pts;
for(const m of [1,2,30,76,384])for(const a of [1,2])out.jacobi[a+'|'+m]=gaussJacobi(m,a);
process.stdout.write(JSON.stringify(out));
"""
        cases = [(dom, m) for dom, top in (("interval", 101), ("square", 76), ("triangle", 76)) for m in (1, 2, 3, 40, top)]
        proc = subprocess.run(["node", "-e", script, json.dumps(cases)], cwd=ROOT, check=True, capture_output=True, text=True,
                              input=json.dumps(build_atlas.stored_legendre()))
        got = json.loads(proc.stdout)
        for dom, m in cases:
            with self.subTest(domain=dom, m=m):
                if dom == "interval":
                    path, = glob.glob(os.path.join(build_atlas.domain_directory(os.path.join(ROOT, "rules"), "gauss_legendre", dom), "CA-*-%02d-%d-PI-GL.json" % (2 * m - 1, m)))
                    with open(path, encoding="utf8") as fh:
                        want = np.array(json.load(fh)["nodes"])
                else:
                    from gauss_proof import product_rule
                    from scipy.special import roots_jacobi
                    table = {a: tuple(map(list, roots_jacobi(m, a, 0))) for a in (0, 1, 2)}
                    pts, weights = product_rule(dom, m, table)
                    want = np.column_stack((pts, weights))
                have = np.array(got[dom + str(m)])
                order = lambda p: p[np.lexsort(np.round(p[:, :-1], 11).T)]
                np.testing.assert_allclose(order(have), order(want), rtol=0, atol=2e-15)
        with open(os.path.join(ROOT, "rules", "literature", "1d", "interval", "sym", "gauss_legendre_1814", "CA-C1-201-101-PI-GL.json"), encoding="utf8") as fh:
            np.testing.assert_allclose(got["stored"], json.load(fh)["nodes"], rtol=0, atol=1e-100)
        for key, (x, w) in got["jacobi"].items():
            a, m = map(int, key.split("|"))
            with self.subTest(a=a, m=m):
                X, W = build_atlas.gauss_jacobi(m, a)
                self.assertEqual(len(x), m)
                np.testing.assert_allclose(x, X, rtol=0, atol=1e-14)
                np.testing.assert_allclose(w, W, rtol=0, atol=1e-13)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_full_screen_fills_the_window_without_browser_support(self):
        """iPhones have no full screen for page elements; a refused request must not leave the button without effect."""
        script = """
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const section=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const SY_ICON_FS='', SY_ICON_FSX='', t=k=>k, window={addEventListener(){}};
const make=extra=>{
  const set=new Set(['figbox']);
  const classList={contains:c=>set.has(c),add:c=>set.add(c),remove:(...c)=>c.forEach(x=>set.delete(x)),toggle:(c,on)=>on?set.add(c):set.delete(c)};
  return {isConnected:true,classList,set,...extra};};
let boxes=[];
const document={addEventListener(){},querySelectorAll:q=>q==='.fsb'?[]:boxes.filter(b=>b.set.has('fs'))};
eval(section('var fsWin=', 'function syInteract('));
let calls=0;
fsHooks.push(()=>calls++);
const phone=make({});
const refused=make({requestFullscreen:()=>Promise.reject(new Error('no'))});
boxes=[phone,refused];
fsToggle(phone);
assert.strictEqual(fsEl(),phone);
assert(phone.set.has('fs')&&phone.set.has('fswin'));
fsToggle(phone);
assert.strictEqual(fsEl(),null);
assert(!phone.set.has('fs')&&!phone.set.has('fswin'));
assert.strictEqual(calls,2);
fsToggle(refused);
setTimeout(()=>{assert.strictEqual(fsEl(),refused);assert(refused.set.has('fswin'));},0);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_formula_rules_are_shown_only_if_stored(self):
        script = """
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const section=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const STORED={gauss:{interval:[1,3],square:[1]},lob:{},cc:{interval:[1,3]},nc:{interval:[1]}};
eval(html.match(/^function symN.*$/m)[0]);
eval(section("var FORMULA=", 'function seriesOf('));
const shown=(k,d)=>[1,2,3,4,5].filter(n=>inRepo(k,d,n));
assert.deepStrictEqual(shown('gauss','interval'),[1,2,3]);
// the products of all domains are built from the stored rules of the interval
assert.deepStrictEqual(shown('gauss','square'),[1,2,3]);
assert.deepStrictEqual(shown('gauss','cube'),[1,2,3]);
assert.deepStrictEqual(shown('cc','interval'),[1,2,3]);
assert.deepStrictEqual(shown('lob','interval'),[]);
assert.deepStrictEqual(shown('nc','interval'),[1]);
assert(hasStored('gauss','cube') && !hasStored('lob','interval') && hasStored('found','cube'));
assert(inRepo('found','cube',5));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_view_domain_switch_preserves_family(self):
        script = r"""
const fs=require('fs'), assert=require('assert');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const DOM={interval:{dim:1},triangle:{dim:2},square:{dim:2},disk:{dim:2},cube:{dim:3}};
const STORED={gauss:{interval:[1,3,5]},cc:{interval:[1,3]},lob:{interval:[1,3]}};
const OUT={square:[1]}, D1SRC=['nc','cc','lob'];
const FAMX=['selected','other'].map((id,i)=>({k:'f:'+id,f:{id,role:'own',name:{en:id},short:{en:id},rules:
  i?{disk:[{deg:3}]}:{triangle:[{deg:3}],square:[{deg:5}],cube:[{deg:1}]}}}));
eval(read('function isF(', 'function famRule('));
eval(read('var FORMULA=', 'function seriesOf('));
eval(read('function normSrc(', 'function ruleFor('));
const st={dom:'triangle',src:'found',n:3,rule:null,preferredSrc:null,hide:{},mode:'abs',fn:'cos'};
let workspace='rule', dataDomain=null, refreshed=0, buttons={}, comparisonPhase4=0;
const LANG='en', URLL={en:'/'},URLDEF={dom:'interval',n:2,mode:'abs',fn:'cos',exauto:false,drill:false,tog:{}};
const URLTOG=[],exV={auto:false},DRILL={on:false},quality={geometry:0,weights:0};
const location={search:'',hash:''};const document={createElement:()=>element(),querySelectorAll:()=>[]};
const history={states:[],replaceState(s,_,u){this.states.push([structuredClone(s),u]);},
  pushState(s,_,u){this.states.push([structuredClone(s),u]);}};
function element(){
  return {children:[],style:{},attrs:{},classList:{add(){}},setAttribute(k,v){this.attrs[k]=String(v);},append(...a){this.children.push(...a);},
    appendChild(a){this.children.push(a);},insertBefore(){},set innerHTML(v){this.children=[];}};
}
const elems={'#srcbtns':element(),'#srcinfo':element(),'#tabbar':element(),'#tabbar .tabs':element()};
const $=id=>elems[id]||element();
const buildDomainBar=(_,configure)=>Object.keys(DOM).map(d=>{const b=element();buttons[d]=b;configure(b,d);return b;});
const t=k=>k, refresh=()=>{refreshed++;normSrc();srcButtons();},showWorkspace=w=>workspace=w;
const viewer=()=>srcButtons(),table=()=>{},drawEx=()=>{},exChart=()=>{},srcCnt=()=>null;
const exactView=(k,d,n)=>isF(k)?(famOf(k).f.rules[d]||[]).find(r=>r.deg===n)||null:null;
const gaussRule=()=>({m:2,deg:3}),interpRule=()=>({pts:[],n:3}),symN=n=>n;
let selectedRule=null;
const storedSelection=()=>st.rule&&selectedRule?.rule.id===st.rule?selectedRule:null,
  srcLabel=k=>k,MX=()=>100,litOwnCount=()=>null;
eval(read('function homeRuleSource(', 'function homeBestRule('));
eval(read('function buildTabs(', 'function flag('));
eval(read('function viewRuleAt(', '/* trophy:'));
eval(read('function urlDefSrc(', "window.addEventListener('popstate'"));
function clickSource(label){
  srcButtons();
  const b=elems['#srcbtns'].children.find(x=>x.children[0].textContent===label);
  assert.ok(b,label);
  b.onclick();
}
buildTabs();
clickSource('selected');
assert.strictEqual(st.src,'f:selected');
buttons.square.onclick();
assert.strictEqual(st.src,'f:selected');  // degree 3 absent here, but the family exists
assert.strictEqual(st.n,3);
assert.strictEqual(viewRuleAt(st.n),null);
assert.strictEqual(st.preferredSrc,'f:selected');
st.n=5;
assert.ok(viewRuleAt(st.n));
assert.strictEqual(st.src,'f:selected');
buttons.disk.onclick();
assert.strictEqual(st.src,'found');
assert.strictEqual(st.preferredSrc,'f:selected');
assert.ok(urlState().includes('preferredSrc=f%3Aselected'));
assert.strictEqual(history.states.at(-1)[0].ruleState.preferredSrc,'f:selected');
location.search='?dom=disk&src=found&n=5&preferredSrc=f%3Aselected';
st.preferredSrc=null;
urlRead();
assert.strictEqual(st.src,'found');
assert.strictEqual(st.preferredSrc,'f:selected');
buttons.cube.onclick();
assert.strictEqual(st.src,'f:selected');
buttons.interval.onclick();
assert.strictEqual(st.src,'gauss');
buttons.square.onclick();
assert.strictEqual(st.src,'f:selected');
buttons.disk.onclick();
clickSource('other');
assert.strictEqual(st.preferredSrc,'f:other');
buttons.triangle.onclick();
assert.strictEqual(st.src,'found');
buttons.disk.onclick();
assert.strictEqual(st.src,'f:other');
// Explicitly selecting the fallback replaces the old preference.
buttons.square.onclick();
clickSource('srcFound');
assert.strictEqual(st.preferredSrc,'found');
buttons.disk.onclick();
assert.strictEqual(st.src,'found');
buttons.interval.onclick();
clickSource('srcCcB');
buttons.cube.onclick();
assert.strictEqual(st.src,'found');
buttons.interval.onclick();
assert.strictEqual(st.src,'cc');
clickSource('srcGaussL');
buttons.triangle.onclick();
assert.strictEqual(st.src,'gauss');
assert.ok(refreshed>10);
// A Home cell passes a specific rule ID in addition to its source.
// Even a direct URL with a stale source must highlight the real family,
// without losing the exact rule ID (including ties between rules).
selectedRule={family:FAMX[0].f,rule:{id:'home-winning-rule',deg:3,n:4,q:'PI'}};
st.rule=selectedRule.rule.id;st.src='gauss';st.preferredSrc='gauss';st.n=3;
srcButtons();
assert.strictEqual(st.src,'f:selected');
assert.strictEqual(st.preferredSrc,'f:selected');
assert.strictEqual(st.rule,'home-winning-rule');
let pressed=elems['#srcbtns'].children.filter(b=>b.attrs['aria-pressed']==='true');
assert.deepStrictEqual(pressed.map(b=>b.children[0].textContent),['selected']);
// Selecting a different family explicitly clears the exact-ID override.
clickSource('srcGaussB');
assert.strictEqual(st.rule,null);
srcButtons();
pressed=elems['#srcbtns'].children.filter(b=>b.attrs['aria-pressed']==='true');
assert.deepStrictEqual(pressed.map(b=>b.children[0].textContent),['srcGaussB']);
assert.ok(html.includes("selectViewSource(th.getAttribute('data-src'))"));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    def test_symmetry_tab_groups_match_symmetry_keys(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        from atlas_symmetry import SYMMETRY_KEYS
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        code = tpl[tpl.index("function polyClip("):tpl.index("function polyArea(")]
        code += "\n" + tpl[tpl.index("function clipFace3("):tpl.index("function baseCell3(")]
        code += "\n" + tpl[tpl.index("var SY_SQ3="):tpl.index("/* ---- figures ---- */")]
        harness = """
const code = process.argv[1], want = JSON.parse(process.argv[2]);
function dot3(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function cross3(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
eval(code);
for (const dom in want) for (const key in want[dom]) {
  const g = syGroup(dom, key), order = want[dom][key][0], sch = want[dom][key][1];
  if (g.G.length !== order) throw new Error(dom + " " + key + ": order " + g.G.length + " instead of " + order);
  if (SY_SCH[dom][key] !== sch) throw new Error(dom + " " + key + ": symbol " + SY_SCH[dom][key]);
  /* the shaded piece is 1/|G| of the domain */
  const P = syPiece(dom, g); let v = 0, full = {interval: 2, square: 4, triangle: 3 * Math.sqrt(3) / 4, cube: 8, tetra: 8 / 3, pyramid: 4 / 3}[dom];
  if (g.d === 1) v = P[1][0] - P[0][0];
  else if (g.d === 2) { for (let i = 0; i < P.length; i++) { const A = P[i], B = P[(i + 1) % P.length]; v += (A[0] * B[1] - B[0] * A[1]) / 2; } v = Math.abs(v); }
  else { P.forEach(F => { for (let i = 1; i + 1 < F.length; i++) v += dot3(F[0], cross3(F[i], F[i + 1])) / 6; }); v = Math.abs(v); }
  if (Math.abs(v * order - full) > 1e-9) throw new Error(dom + " " + key + ": piece " + v);
}
"""
        want = {d: {k: list(v) for k, v in keys.items()} for d, keys in SYMMETRY_KEYS.items()
                if d not in ("tesseract", "pentatope", "hyperball", "sphere3")}   # the website has no symmetry figure of the 4D domains
        proc = subprocess.run([node, "-e", harness, code, json.dumps(want)], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_sym_domain_edges(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        code = tpl[tpl.index("function polyClip("):tpl.index("var hov={")]
        code += "\n" + tpl[tpl.index("function inDomain("):tpl.index("var last=0,drag=")]
        code += "\n" + tpl[tpl.index("var figureRepCache="):tpl.index("/* Figure 1 uses the actual centered box search angle")]
        harness = """
const code = process.argv[1];
const DOM = {
  interval: {dim:1, box:true, c:[0], verts:[[-1],[1]], edges:[]},
  triangle: {dim:2, box:false, c:[1/3,1/3], verts:[[0,0],[1,0],[0,1]], edges:[[0,1],[1,2],[2,0]]},
  square: {dim:2, box:true, c:[0,0], verts:[[-1,-1],[1,-1],[1,1],[-1,1]], edges:[[0,1],[1,2],[2,3],[3,0]]},
  tetra: {dim:3, box:false, c:[.25,.25,.25], verts:[[0,0,0],[1,0,0],[0,1,0],[0,0,1]], edges:[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]]},
  cube: {dim:3, box:true, c:[0,0,0], verts:[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], edges:[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]}
};
const api = new Function("DOM", "isBox", "st", code + "\\nreturn {domGroup, symDomainEdges, symDomainPlanes, inSymDomain, ruleOrbits, figureRepresentatives};")(
  DOM, d => DOM[d].box, {equi:false, trig:false}
);
// Asymmetric group -> no edges.
if (api.symDomainEdges("triangle", [p => p]).length !== 0) throw new Error("asymmetric should have 0 edges");
// Interval C2 -> 1 segment [0, 1].
const ie = api.symDomainEdges("interval", api.domGroup("interval"));
if (ie.length !== 1 || Math.abs(ie[0][0][0]) > 1e-9 || Math.abs(ie[0][1][0] - 1) > 1e-9) throw new Error("interval C2");
// Triangle S3 -> 3 edges (1/6 triangle).
if (api.symDomainEdges("triangle", api.domGroup("triangle")).length !== 3) throw new Error("triangle S3");
// Triangle C3 (even permutations only) -> 4 edges (1/3 quad).
const c3 = api.domGroup("triangle").filter(g => {
  const a = g([1, 0]), b = g([0, 1]), o = g([0, 0]);
  return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0]) > 0;
});
if (c3.length !== 3 || api.symDomainEdges("triangle", c3).length !== 4) throw new Error("triangle C3");
// Square D4 -> 3 edges (1/8 triangle).
if (api.symDomainEdges("square", api.domGroup("square")).length !== 3) throw new Error("square D4");
// Cube Oh -> 6 edges (1/48 tetrahedron).
if (api.symDomainEdges("cube", api.domGroup("cube")).length !== 6) throw new Error("cube Oh");
// Tetra S4 -> 6 edges (1/24 tetrahedron).
if (api.symDomainEdges("tetra", api.domGroup("tetra")).length !== 6) throw new Error("tetra S4");
const tetraGroup = api.domGroup("tetra"), planes = api.symDomainPlanes("tetra", tetraGroup);
// Degree 2: four nodes in one S4 orbit, all fixed by some reflection.
// Its representative must still be colored by weight, never mirror gray.
const a = (5 + 3 * Math.sqrt(5)) / 20, b = (5 - Math.sqrt(5)) / 20;
const deg2 = {n:4, pts:[[a,b,b,1], [b,a,b,1], [b,b,a,1], [b,b,b,1]]};
const representatives = api.figureRepresentatives(deg2, "tetra");
if (representatives.reduce((s,v)=>s+v,0)!==1 || !representatives[0]) throw new Error("wrong degree-2 representative");
if (deg2._orb.onMirror.some(Boolean)) throw new Error("degree-2 nodes move under some reflection");

if (!api.inSymDomain("tetra", [.4,.3,.2], planes)) throw new Error("interior excluded");
if (api.inSymDomain("tetra", [.2,.4,.3], planes)) throw new Error("outside retained");
if (!api.inSymDomain("tetra", [.4,.4,.1], planes)) throw new Error("boundary excluded");
if (api.inSymDomain("tetra", [.6,.4,.1], planes)) throw new Error("outside tetra retained");
const makeRule = pts => ({n:pts.length, pts:pts.map(p=>[...p,1])});
const unique = pts => pts.filter((p,i)=>pts.findIndex(q=>p.every((v,k)=>Math.abs(v-q[k])<1e-10))===i);
const generic = [0,.2,.3];
const fixed = [0,.2,.2];
let r = makeRule(unique([...tetraGroup.map(g=>g(generic)), ...tetraGroup.map(g=>g(fixed))]));
let orb = api.ruleOrbits(r, "tetra");
if (orb.onMirror[0]) throw new Error("domain boundary is not a reflection plane");
const fixedIdx = r.pts.findIndex(p=>p.slice(0,3).every((v,k)=>Math.abs(v-fixed[k])<1e-10));
if (orb.onMirror[fixedIdx]) throw new Error("point fixed by only some reflections marked dark");
const interval = {n:27, pts:Array.from({length:27},(_,i)=>[(i-13)/14,1])};
const iorb=api.ruleOrbits(interval,"interval");
if (!iorb.onMirror[13] || iorb.onMirror.filter(Boolean).length!==1) throw new Error("interval center must be the only fully fixed point");
if (!api.figureRepresentatives(interval,"interval")[13]) throw new Error("interval center must remain dark despite being a representative");
const a4 = tetraGroup.filter(g=>{
  const o=g([0,0,0]), a=g([1,0,0]).map((v,i)=>v-o[i]), b=g([0,1,0]).map((v,i)=>v-o[i]), c=g([0,0,1]).map((v,i)=>v-o[i]);
  return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])>0;
});
r=makeRule(unique([[.25,.25,.25],...a4.map(g=>g([.1,.2,.3]))]));
orb=api.ruleOrbits(r,"tetra");
if (orb.order!==12 || !orb.onMirror[0]) throw new Error("rotation-only center must be dark");
const j = JSON.parse(require("fs").readFileSync(process.argv[2],"utf8"));
const tri = {n:j.points,pts:j.nodes.map(p=>p.slice())};
const triOrb = api.ruleOrbits(tri,"triangle");
const center = tri.pts.findIndex(p=>Math.hypot(p[0]-1/3,p[1]-1/3)<1e-10);
if (center<0 || !triOrb.onMirror[center]) throw new Error(`triangle degree 28 center not dark, symmetry order ${triOrb.order}`);
if (triOrb.onMirror.filter(Boolean).length!==1) throw new Error("triangle degree 28 should have only one fixed point");

"""
        rule_path = os.path.join(ROOT, "rules", "atlas/asym/PI", "triangle", "CA-T2-28-145-PI-MPC.json")
        proc = subprocess.run([node, "-e", harness, code, rule_path], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, f"symDomainEdges test failed:\n{proc.stderr}")

    def test_ui_quick_win_regressions(self):
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            html = fh.read()
        # 1. Data-tab domain bar keeps buildDomainBar labels instead of overwriting with dom_* keys.
        data_tabs_block = html[html.index("var dataTabs=buildDomainBar("):html.index("function markExternalLink(")]
        self.assertNotIn("name.dataset.i='dom_'", data_tabs_block)
        # All four languages define dom_* keys for the 4D/3-sphere domains used by static pages.
        for lang in ("en", "de", "ru", "zh"):
            with open(os.path.join(ROOT, "i18n", f"{lang}.json"), encoding="utf8") as fh:
                texts = json.load(fh)
            for key in ("dom_tesseract", "dom_pentatope", "dom_sphere3", "dom_hyperball"):
                self.assertTrue(texts.get(key), (lang, key))
        # 2. #gebiete references a static heading present even before #tabbar is built.
        self.assertIn('<section id="gebiete" role="tabpanel" aria-labelledby="domains-title"', html)
        self.assertIn('<h2 id="domains-title" data-i="domainsH"></h2>', html)
        # 3. Quality filter buttons avoid mid-word splits on narrow viewports.
        self.assertNotIn(".quality-segments button{appearance:none;min-width:0;border:0;border-radius:5px;padding:5px 7px;background:transparent;color:var(--muted);font:500 12px/1.15 var(--f-body);text-align:center;cursor:pointer;overflow-wrap:anywhere;", html)
        self.assertIn("@media(max-width:680px){", html)
        # 4. Triangle octant view reserves bottom padding for edge ticks and caption.
        self.assertIn("var padBot=O&&dim===2?", html)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_graphics_layout_and_mobile_regressions(self):
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            html = fh.read()
        self.assertIn(".qg-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}", html)
        self.assertIn("#statistik .workspace-columns{grid-template-columns:minmax(0,1.38fr) minmax(380px,1fr)}", html)
        self.assertIn(".tablewrap thead th{position:sticky;top:-1px;", html)
        self.assertIn(".rule-controls>.slider{order:1;", html)
        self.assertIn(".rule-inspector>.viewer{order:4}", html)
        script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>{const i=html.indexOf(a);assert.ok(i>=0,a);const j=html.indexOf(b,i);assert.ok(j>i,b);return html.slice(i,j);};
const en=JSON.parse(fs.readFileSync('i18n/en.json','utf8'));
eval(read('function gl(m)', '/* ---------- Gebiete'));
eval(read('function syUnit(', '\nfunction '));
eval(read('function syRGBA(', '\nfunction '));
eval(read('function syDepthPath(', 'function syRoundBase('));
eval(read('var SQ2=Math.SQRT2', 'function knnGrid('));
eval(read('var HPI=Math.PI/2;', '/* Octant view of the triangle'));
eval(read('function figureTaylorDegree(', 'function draw(){'));
eval(read('var angleBoundaryCache=', 'function rotate4('));
eval(read('function drawRuleCanvas(', 'var last=0'));
const rotYP=(y,p)=>{const cy=Math.cos(y),sy=Math.sin(y),cp=Math.cos(p),sp=Math.sin(p);return [[cy,0,-sy],[-sp*sy,cp,-sp*cy],[cp*sy,sp,cp*cy]];};
const dot3=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const octOn=()=>false,zoomCtx=()=>1,cssv=()=>'#333',parse=()=>[20,60,90],lerpc=a=>a;
const lastCol=p=>p[p.length-1],t=k=>en[k]||k,viewRule=()=>curRule,clearHover=()=>{},histAny=()=>false,histSel=()=>true;
const drawMirrorSides=()=>{},drawSymDomain=()=>{},drawRuleGaussGuides=()=>{},packBall=(ctx,q,r)=>{ctx.beginPath();ctx.arc(q.x,q.y,r,0,6.2832);ctx.fill();};
const DOM={
  sphere:{dim:3,box:false,c:[0,0,0],s:1,verts:[[0,0,0]],edges:[],vol:4*Math.PI},
  cube:{dim:3,box:true,c:[0,0,0],s:1,vol:8,
    verts:[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],
    edges:[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]}
};
const window={devicePixelRatio:1},hov={i:-1};
let st={dom:'sphere',n:5,R:rotYP(.55,.38),R2:rotYP(0,0),size:true,pack:false,edge:true,sym:false,trig:false,persp:false,guides:false,cells:false,dance:false};
const leb=JSON.parse(fs.readFileSync('rules/literature/2d/sphere/sym/lebedev_laikov_1999/CA-S2-05-14-PI-LEB.json','utf8'));
let curRule={n:leb.points,deg:leb.degree,pts:leb.nodes};
const figureRepresentatives=r=>{r._orb={onMirror:r.pts.map(()=>false),mirrorSides:[],symEdges:[],symPlanes:[]};return r.pts.map(()=>1);};
function makeCanvas(w,h){
  const texts=[],arcs=[];let tx=0,ty=0,ang=0,stack=[];
  const cv={clientWidth:w,clientHeight:h,width:w,height:h};
  const ctx={canvas:cv,font:'11px sans-serif',lineWidth:1,strokeStyle:'#333',fillStyle:'#333',globalAlpha:1,
    save(){stack.push([tx,ty,ang,this.font,this.globalAlpha]);},
    restore(){[tx,ty,ang,this.font,this.globalAlpha]=stack.pop();},
    translate(x,y){tx+=x;ty+=y;},rotate(a){ang+=a;},
    beginPath(){},closePath(){},moveTo(){},lineTo(){},rect(){},stroke(){},fill(){},setLineDash(){},
    arc(x,y,r){arcs.push({x,y,r});},
    measureText(s){return {width:String(s).length*6.6};},
    fillText(s,x,y,mw){texts.push({s:String(s),x:tx+x,y:ty+y,ang,mw,w:String(s).length*6.6});}
  };
  cv.ctx=ctx;cv.texts=texts;cv.arcs=arcs;
  return cv;
}
// 1. Sphere N=14 literal-weight markers fit completely inside canvas bounds in both A1 and QSC A2.
for(const trig of [false,true]){
  st.dom='sphere';st.trig=trig;
  for(const sz of [280,420]){
    const cv=makeCanvas(sz,sz);
    drawRuleCanvas(cv,cv.ctx);
    assert.strictEqual(cv._pts.length,14);
    for(const q of cv._pts){
      assert.ok(q.x-q.r>=0 && q.x+q.r<=sz && q.y-q.r>=0 && q.y+q.r<=sz,
        `clipped sphere marker (${trig?'QSC':'A1'} ${sz}px): x=${q.x} y=${q.y} r=${q.r}`);
    }
  }
}
// 2. Cube Angle view wraps drawTrigTag on narrow Comparison canvases and separates shared-corner labels.
st.dom='cube';st.n=5;st.trig=true;
curRule={n:1,deg:5,pts:[[0,0,0,8]]};
for(const [sz,cmp] of [[280,{rule:curRule,bounds:{pts:[],allPts:curRule.pts}}],[420,null]]){
  const cv=makeCanvas(sz,sz);
  drawRuleCanvas(cv,cv.ctx,cmp);
  const tagLines=cv.texts.filter(t=>t.s.includes('sin u')||t.s.includes('−π/2, π/2]'));
  assert.ok(tagLines.length>=(sz<360?2:1),'expected formula tag lines');
  for(const l of tagLines)assert.ok(l.w<=sz-16,`formula line overflows ${sz}px canvas: ${l.s} (${l.w})`);
  const endpoints=cv.texts.filter(t=>t.ang===0&&!t.s.includes('sin u')&&!t.s.includes('−π/2, π/2]'));
  for(let i=0;i<endpoints.length;i++){
    const a=endpoints[i];
    if(!cmp)assert.ok(!(a.y-6<33&&a.x-a.w/2<Math.min(sz*.58,195)),`endpoint overlaps .figtag: ${a.s}`);
    for(let j=i+1;j<endpoints.length;j++){
      const b=endpoints[j];
      const overlap=Math.abs(a.x-b.x)<(a.w+b.w)/2 && Math.abs(a.y-b.y)<11;
      assert.ok(!overlap,`overlapping cube endpoint labels at ${sz}px: "${a.s}" (${a.x.toFixed(1)},${a.y.toFixed(1)}) vs "${b.s}" (${b.x.toFixed(1)},${b.y.toFixed(1)})`);
    }
  }
}
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
