"""Verify Figure A1 uses the same QSC edges as the sphere's angle view."""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("node"), "node not installed")
class QSCA1Tests(unittest.TestCase):
    def test_sphere_rule_canvas(self):
        script = r"""
const assert=require('assert'), fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>{let i=html.indexOf(a),j=html.indexOf(b,i);assert.ok(i>=0&&j>i,a);return html.slice(i,j);};
const extract=read('function syUnit(', '\nfunction ')+read('function syRGBA(', '\nfunction ')+read('function syDepthPath(', 'function syRoundBase(')+
 read('var QSC_H=', 'function trigPt(')+read('function drawRuleCanvas(', 'function inDomain(');
new Function('assert',extract+`
var identity=[[1,0,0],[0,1,0],[0,0,1]],st={dom:'sphere',R:identity,R2:identity,edge:true,persp:false,trig:false};
var DOM={sphere:{dim:3,c:[0,0,0],s:1,verts:[]},ball:{dim:3,c:[0,0,0],s:1,verts:[]}};
var window={devicePixelRatio:1};
var viewRule=()=>null,zoomCtx=()=>1,trigOn=()=>st.trig,rotYP=()=>identity,octOn=()=>false;
var ruleViewPoint3=(d,p)=>p,exteriorNodes=()=>[],dot3=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),cssv=()=> '#555555',parse=()=>[0,0,0];
var figureTicks=()=>{},clearHover=()=>{},drawTrigTag=()=>{};
function render(dom,trig,R,persp=false){
 st.dom=dom;st.trig=trig;st.R=R;st.persp=persp;
 const trace=[];let path=[],dash=[],stack=[];
 const cv={clientWidth:320,clientHeight:320};
 const ctx={lineWidth:1.5,strokeStyle:'#555555',beginPath(){path=[];},closePath(){path.push(['Z']);},
 moveTo(x,y){path.push(['M',x,y]);},lineTo(x,y){path.push(['L',x,y]);},arc(...a){path.push(['A',...a]);},
 save(){stack.push([this.lineWidth,this.strokeStyle,dash]);},restore(){[this.lineWidth,this.strokeStyle,dash]=stack.pop();},
 setLineDash(d){dash=d.slice();},stroke(){trace.push({width:this.lineWidth,dash:dash.slice(),path:path.slice()});}};
 drawRuleCanvas(cv,ctx,null);return trace;
}
const a=render('sphere',false,identity);
const edges=a.filter(x=>x.width===1.35);assert.strictEqual(edges.length,24);
assert.ok(edges.some(x=>x.dash.length===0&&x.path.some(p=>p[0]==='L')));
assert.ok(edges.some(x=>x.dash.length>0&&x.path.some(p=>p[0]==='L')));
assert.strictEqual(a.at(-1).path[0][0],'A');assert.equal(a.at(-1).path[0][3],130);
const b=render('sphere',false,[[0,0,1],[0,1,0],[-1,0,0]]);
assert.notDeepStrictEqual(a,b);
const p=render('sphere',false,identity,true);assert.ok(Math.abs(p.at(-1).path[0][3]-a.at(-1).path[0][3])<1e-10);
const net=render('sphere',true,identity),net2=render('sphere',true,[[0,0,1],[0,1,0],[-1,0,0]]);
assert.deepStrictEqual(net,net2);assert.strictEqual(net[0].path.filter(x=>x[0]==='Z').length,6);
assert.strictEqual(render('ball',false,identity)[0].path.filter(x=>x[0]==='M').length,3);
`)(assert);
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
