"""Hypersphere Cartesian wire agrees with the eight cube charts."""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("node"), "node not installed")
class HypersphereWireTests(unittest.TestCase):
    def test_curved_qsc_edges_and_views(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');
const read=(a,b)=>{let i=html.indexOf(a),j=html.indexOf(b,i);assert.ok(i>=0&&j>i,a);return html.slice(i,j);};
eval(read('function rotate4(', 'function inDomain(dm,p)'));
eval(read('function inDomain(dm,p)', 'var last=0'));
eval(read('function setTx(', 'function drawExampleCanvas('));
const V=Array.from({length:16},(_,i)=>[0,1,2,3].map(k=>i&(1<<k)?1:-1));
const DOM={sphere3:{dim:4,vol:2*Math.PI**2},hyperball:{dim:4,vol:Math.PI**2/2},
 tesseract:{dim:4,vol:16,verts:V,edges:V.flatMap((_,i)=>[1,2,4,8].filter(k=>i<(i^k)).map(k=>[i,i^k]))},
 pentatope:{dim:4,vol:1/24,verts:[[0,0,0,0],...Array.from({length:4},(_,i)=>Array.from({length:4},(_,j)=>i===j?1:0))],edges:[]}};
DOM.pentatope.edges=DOM.pentatope.verts.flatMap((_,i)=>Array.from({length:4-i},(_,j)=>[i,i+j+1]));
const edges=geometry4('sphere3',false),degree=new Map(),pairs=new Set();
assert.strictEqual(edges.length,32);
function pointKey(p){return p.map(v=>v.toFixed(12)).join(',');}
for(const edge of edges){
 assert.strictEqual(edge.length,65);
 const a=edge[0],b=edge.at(-1),changed=a.map((v,k)=>v!==b[k]?k:-1).filter(k=>k>=0);
 assert.strictEqual(changed.length,1);
 const free=changed[0],fixed=[0,1,2,3].filter(k=>k!==free);
 for(const p of edge){
   assert.ok(Math.abs(Math.hypot(...p)-1)<1e-14);
   assert.ok(fixed.every(k=>Math.abs(p[k])>=Math.abs(p[free])-1e-14));
   assert.ok(fixed.every(k=>Math.abs(Math.abs(p[k])-Math.abs(p[fixed[0]]))<1e-14));
   assert.ok(fixed.every(k=>Math.sign(p[k])===Math.sign(a[k])));
 }
 assert.ok(edge[32][free]===0);
 for(const p of [a,b]){let key=pointKey(p);degree.set(key,(degree.get(key)||0)+1);}
 pairs.add([pointKey(a),pointKey(b)].sort().join(';'));
}
assert.strictEqual(pairs.size,32);assert.strictEqual(degree.size,16);
assert.ok([...degree.values()].every(n=>n===4));
assert.strictEqual(geometry4('sphere3',true).length,96);
assert.strictEqual(geometry4('sphere3',false,true).length,18); // Domains overview unchanged
assert.deepStrictEqual(geometry4('hyperball',false),geometry4('sphere3',false,true));
assert.strictEqual(geometry4('tesseract',false).length,32);
assert.strictEqual(geometry4('pentatope',false).length,10);

const R=[[1,0,0],[0,1,0],[0,0,1]],R2=[[0,0,1],[0,1,0],[-1,0,0]];
const st={dom:'sphere3',phase4:0,size:true,edge:true,R,fn:'test'},hov={i:-1},window={devicePixelRatio:1};
const zoomCtx=()=>1,lastCol=p=>p.at(-1),OVERLAY_COLORS=['blue','red'],cssv=()=> '#666',t=k=>k;
const rule={pts:[[.5,.5,.5,.5,1]],n:1},viewRule=()=>rule;
const makeCanvas=()=>{const lines=[];let path;
 const c=new Proxy({beginPath(){path=[];},moveTo(x,y){path.push([x,y]);},lineTo(x,y){path.push([x,y]);},stroke(){if(path.length)lines.push(path);}},
 {get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
 return {clientWidth:320,clientHeight:320,lines,getContext:()=>c};};
const ex=makeCanvas(),exAngle=makeCanvas(),exV={R},$=()=>({}),exprText=()=>'';
var workspace='examples',dirtyC=true;
function check(cam,cv){assert.strictEqual(cv.lines.length,32);assert.deepStrictEqual(cv.lines,cam.wire.map(path=>path.map(q=>[q.x,q.y])));}
for(const phase of [0,Math.PI/4,Math.PI]){
 st.phase4=phase;
 for(const camera of [R,R2]){
  st.R=camera;exV.R=camera;
  const cam=camera4('sphere3',false,phase,camera,320,320,[]);
  for(let i=0;i<edges.length;i++)for(let j of [0,32,64]){
   const edge=cam.wire[i][j],node=cam.point(edges[i][j]);
   assert.deepStrictEqual(edge,node); // identical vertex and node transforms
  }
  const a=makeCanvas();drawRuleCanvas(a,a.getContext('2d'));check(cam,a);
  ex.lines.length=0;exAngle.lines.length=0;drawEx();check(cam,ex);
  assert.strictEqual(exAngle.lines.length,96); // fixed eight-chart net
  assert.strictEqual(a._pts.length,1);assert.strictEqual(ex._pts.length,1);
  assert.strictEqual(st.phase4,phase); // normal camera motion cannot alter phase
 }
}
assert.notDeepStrictEqual(camera4('sphere3',false,0,R,320,320,[]).wire,
 camera4('sphere3',false,Math.PI/4,R,320,320,[]).wire);
assert.deepStrictEqual(camera4('sphere3',true,0,R,320,320,[]).wire,
 camera4('sphere3',true,Math.PI/4,R,320,320,[]).wire);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)
