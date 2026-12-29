"""Check that the Construction QSC diagram shows the true six spherical faces."""

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("node"), "node not installed")
class QSCConstructionTests(unittest.TestCase):
    def test_spherical_cube_edges_and_fixed_net(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');

const read=(a,b)=>{const i=html.indexOf(a);assert.ok(i>=0,a);const j=html.indexOf(b,i);assert.ok(j>i,b);return html.slice(i,j);};
const extract=read('function syUnit(', 'function sySphericClip(')+
 read('function sySphereCircle(', 'function syDrawRound(')+
 read('function syRGBA(', '\nfunction ')+
 read('function dot3(', 'function mirrorSides(')+
 read('function idProj(', 'function idDrag(')+
 read('function idOctView(', '/* the octant of')+
 read('function idOctPts(', '/* the right triangle')+
 read('function idDot(', 'function idCross(')+
 read('function idText(', 'var ID_SHELLV=')+
 read('function idRoundRadius(', 'function idRoundTitle(')+
 read('function idFigSphereCoordinates(', '/* The same figure pattern')+
 read('var QSC_H=', 'function qscNetBounds(');
const run=new Function('assert',extract+`
const edges=syQSCEdges();assert.strictEqual(edges.length,12);
const endpoints=new Map(),faceCount=Array(6).fill(0);
for(const edge of edges){
 const mid=edge[32],fixed=mid.map((v,i)=>Math.abs(v)>1e-10?i:-1).filter(i=>i>=0);
 assert.strictEqual(fixed.length,2);
 for(const i of fixed)faceCount[2*i+(mid[i]<0?1:0)]++;
 for(const p of edge){
  const m=Math.max(...p.map(Math.abs));assert.ok(Math.abs(Math.hypot(...p)-1)<1e-12);
  assert.ok(fixed.every(i=>Math.abs(Math.abs(p[i])-m)<1e-12));
  const f=sphereQSCFace(p),uv=sphereQSC(p),c=QSC_C[f];
  assert.ok(Math.abs(Math.max(Math.abs(uv[0]/QSC_H-c[0]),Math.abs(uv[1]/QSC_H-c[1]))-1)<1e-10);
 }
 for(const p of [edge[0],edge.at(-1)]){let k=p.map(Math.sign).join(',');endpoints.set(k,(endpoints.get(k)||0)+1);}
}
assert.ok(faceCount.every(n=>n===4));assert.strictEqual(endpoints.size,8);assert.ok([...endpoints.values()].every(n=>n===3));
function context(){
 const trace=[];let dash=[],path=[];
 const fn={trace,save(){},restore(){},beginPath(){path=[];},moveTo(x,y){path.push(['M',x,y]);},lineTo(x,y){path.push(['L',x,y]);},
   arc(...a){path.push(['A',...a]);},setLineDash(v){dash=v;},stroke(){trace.push(['stroke',this.lineWidth,dash.slice(),path.slice()]);},
   fill(){trace.push(['fill',this.fillStyle,path.slice()]);},fillRect(...a){trace.push(['rect',...a]);},strokeRect(){},fillText(){},createRadialGradient(){return {addColorStop(){}};}};
 return fn;
}
const C={ink:'#222222',edge:'#333333',muted:'#666666',acc:'#888888',img:'#000000',pal:['#004411','#003322','#557722','#334455','#112233','#442233']};
const cssv=()=> '#111111',t=k=>k,idW=()=>320,syColors=()=>C;
const canvases=[],idCv=()=>{const cv={ctx:context()};canvases.push(cv);return cv;},idCanvas=({cv})=>cv.ctx,idLegend=()=>null,idPair=()=>null;
let drag;const idDrag=(get,set,cvs,redraw)=>{drag={set,cvs,redraw};},idRun=fig=>fig.draw();
const card=idFigSphereCoordinates(),fig=card.figs[0];
fig.draw();const left=drag.cvs[0].ctx;
const first=left.trace.filter(x=>x[0]==='stroke'&&x[1]===1.35);
assert.strictEqual(first.length,24);assert.ok(first.some(x=>x[2].length===0&&x[3].some(p=>p[0]==='L')));
assert.ok(first.some(x=>x[2].length>0&&x[3].some(p=>p[0]==='L')));
assert.strictEqual(left.trace.filter(x=>x[0]==='fill'&&x[2][0]?.[0]==='A').length,151);
const right=canvases[1].ctx,net=right.trace.slice();
assert.strictEqual(net.filter(x=>x[0]==='rect').length,6);
assert.strictEqual(net.filter(x=>x[0]==='fill').length,150);
assert.ok(C.pal.every(col=>net.filter(x=>x[0]==='fill'&&x[1]===col).length===25));
left.trace.length=0;right.trace.length=0;drag.set([[1,0,0],[0,1,0],[0,0,1]]);drag.redraw();
assert.deepStrictEqual(right.trace,net);
assert.notDeepStrictEqual(left.trace.filter(x=>x[0]==='stroke'&&x[1]===1.35),first);
const ordinary=context();idRoundSpherePanel(ordinary,320,C,idOctView(),[[1,0,0,1]],'start',3);
assert.strictEqual(ordinary.trace.filter(x=>x[0]==='stroke'&&x[1]===.85).length,6);
assert.strictEqual(ordinary.trace.filter(x=>x[0]==='stroke'&&x[1]===1.35).length,0);
`);run(assert);

"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
