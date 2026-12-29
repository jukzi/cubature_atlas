"""Comparison legends and overlay nodes use nested blue disks/red rings."""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("node"), "node not installed")
class OverlayRingTests(unittest.TestCase):
    def test_ring_contains_disk_and_preserves_layer_hits(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');
const read=(a,b)=>{let i=html.indexOf(a),j=html.indexOf(b,i);assert.ok(i>=0&&j>i,a);return html.slice(i,j);};
eval(read('function rotate4(', 'function inDomain(dm,p)'));
eval(read('function inDomain(dm,p)', 'var last=0'));
eval(read('function overlayMark(', 'comparisonSides.forEach(function(side)'));
eval(read('function hitNode(', '/* One deterministic, lexicographically greatest node'));
const OVERLAY_COLORS=['#1b3a8c','#9b1c1c'],OV_SECOND=1e6;
const blue=OVERLAY_COLORS[0],red=OVERLAY_COLORS[1],surf='#fff';
assert.ok(overlayMark(0).includes('r="5" fill="'+blue+'"'));
assert.ok(overlayMark(1).includes('<circle cx="7" cy="7" r="6" stroke="'+red+'"'));
assert.ok(overlayMark(1).includes('fill="none"'));
assert.ok(!overlayMark(1).includes('<path'));

const R=[[1,0,0],[0,1,0],[0,0,1]],V=Array.from({length:16},(_,i)=>[0,1,2,3].map(k=>i&(1<<k)?1:-1));
const DOM={interval:{dim:1,c:[0],s:1,vol:2},tesseract:{dim:4,vol:16,box:true,verts:V,
 edges:V.flatMap((_,i)=>[1,2,4,8].filter(k=>i<(i^k)).map(k=>[i,i^k]))}};
const st={dom:'interval',R,R2:R,size:true,trig:false,edge:false},window={devicePixelRatio:1},hov={i:-1};
const cssv=k=>k==='--surface'?surf:'#666',parse=()=>[0,0,0],trigOn=()=>false,octOn=()=>false,trigPt=(dom,p)=>p,shpOn=()=>false;
const drawTrigTag=()=>{},ruleViewBounds=()=>[-1,-1,1,1],lastCol=p=>p.at(-1),zoomCtx=()=>1;
function makeCanvas(){
 const filled=[],stroked=[];let path;
 const ctx=new Proxy({beginPath(){path=null;},arc(x,y,r){path={x,y,r};},
  fill(){if(path)filled.push({...path,color:this.fillStyle});},
  stroke(){if(path)stroked.push({...path,color:this.strokeStyle,width:this.lineWidth});}},
  {get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
 return {clientWidth:320,clientHeight:320,filled,stroked,getBoundingClientRect:()=>({left:0,top:0}),ctx};
}
function nested(cv){
 const b=cv.filled.filter(p=>p.color===blue),r=cv.stroked.filter(p=>p.color===red);
 assert.strictEqual(b.length,1);assert.strictEqual(r.length,1);
 assert.strictEqual(r[0].x,b[0].x);assert.strictEqual(r[0].y,b[0].y);
 assert.ok(r[0].r-r[0].width/2>b[0].r,'red ring must clear the blue disk');
 assert.strictEqual(cv.filled.filter(p=>p.color===red).length,0);
 assert.strictEqual(cv._pts.length,2);
 assert.strictEqual(hitNode(cv,{clientX:b[0].x,clientY:b[0].y},false),0);
 assert.strictEqual(hitNode(cv,{clientX:r[0].x+r[0].r,clientY:r[0].y},false),OV_SECOND);
}
const a=makeCanvas();drawRuleCanvas(a,a.ctx,{rule:{n:1,pts:[[0,2]]},overlay:{n:1,pts:[[0,1]]}});
nested(a);
st.dom='tesseract';
const b=makeCanvas();drawRuleCanvas(b,b.ctx,{rule:{n:1,pts:[[.2,.1,.3,.4,16]]},overlay:{n:1,pts:[[.2,.1,.3,.4,1]]}});
nested(b);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
