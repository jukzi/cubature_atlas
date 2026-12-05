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

    def test_best_stored_rule_respects_degree_and_support(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        helper = tpl[tpl.index("function bestStoredRule("):tpl.index("function viewRule(")]
        harness = """
const assert = require('node:assert/strict');
const rule = (id, deg, n, q) => ({id, deg, n, q, url: id + '.html'});
const atlas = {name: {en: 'Atlas'}, rules: {tetra: [
  rule('own',20,445,'PI'), rule('outside',20,430,'PO'),
  rule('insufficient',19,383,'PI'), rule('negative',20,420,'NI')
]}};
const published = rule('published',21,441,'PI');
const literature = {name: {en: 'Literature'}, rules: {tetra: [
  published, rule('externalTie',22,441,'PO'),
  {id:'countOnly',deg:21,n:400,q:'PI'}
]}};
const ATLAS = {families: [atlas, literature]};
""" + helper + """
const inside = bestStoredRule('tetra',20,false);
assert.equal(inside.id,'published');
assert.equal(inside.deg,21);
assert.equal(inside.family,literature);
assert.equal(inside.po,false);
assert.equal(bestStoredRule('tetra',20,true).id,'outside');
assert.equal(bestStoredRule('tetra',21,true).id,'published');
assert.equal(bestStoredRule('tetra',22,true).po,true);
assert.equal(bestStoredRule('tetra',22,false),null);
assert.equal(bestStoredRule('square',20,true),null);
published.pts = [[1,2,3,4]];
assert.equal(bestStoredRule('tetra',20,false).pts,published.pts);
"""
        proc = subprocess.run([node, "-e", harness], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_efficiency_counts_use_smallest_rule_of_exactly_that_degree(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        helper = tpl[tpl.index("function efficiencyCounts("):tpl.index("function chartLabel(")]
        harness = """
const st = {dom: 'square'};
const MX = () => 6;
const EFF_FAMILIES = {test: {rules: {square: [
  {deg: 3, n: 9}, {deg: 5, n: 8}, {deg: 5, n: 10}
]}}};
""" + helper + """
const result = efficiencyCounts('test');
if (JSON.stringify(result) !== JSON.stringify([null, null, 9, null, 8, null])) {
  throw Error(JSON.stringify(result));
}
"""
        proc = subprocess.run([node, "-e", harness], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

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
const axis1={a:[-1],b:[1]};
if(figureAxisTitle('taylor',80,{box:true},axis1)!=='arcsinTaylor₈₁(x)'||figureAxisTitle('legendre',80,{box:true},axis1)!=='LegendrePhase₄₁(x)')throw Error('subscript axis title');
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
  if(axes.length!==4||axes.some(a=>!a.outer))throw Error('all simplex scales must be outer');
  for(const a of axes){if(!verts.includes(a.a)||!verts.includes(a.b)||a.a===a.b)throw Error('not a simplex edge');}
  if(dim===2){
    if(axes[3].a!==axes[1].a||axes[3].b!==axes[1].b||axes[3].bary!==axes[1].bary||!axes[3].inward||axes[1].inward)throw Error('phase must share arcsin edge facing inward');
    for(let i=0;i<24;i++){
      const angle=i*Math.PI/12,proj=p=>({x:100*(p[0]*Math.cos(angle)-p[1]*Math.sin(angle)),y:100*(p[0]*Math.sin(angle)+p[1]*Math.cos(angle))});
      const a=proj(axes[1].a),b=proj(axes[1].b),center=proj(c);
      const n=figureEdgeNormal(a,b,center,false),m=figureEdgeNormal(a,b,center,true);
      near(n[0],-m[0]);near(n[1],-m[1]);near(Math.hypot(...n),1);
      if(m[0]*(center.x-(a.x+b.x)/2)+m[1]*(center.y-(a.y+b.y)/2)<=0)throw Error('phase ticks must face triangle interior');
    }
  }else if(axes.some(a=>a.inward))throw Error('tetra scales must face outward');
  if(new Set(axes.map(a=>a.bary)).size!==dim+1)throw Error('missing barycentric component');
  for(const [i,axis] of axes.entries()){
    if(verts[axis.bary]!==axis.b)throw Error('wrong barycentric component');
    const kind=['cart','angle','taylor','legendre'][i],title=figureAxisTitle(kind,33,d,axis);
    if(!title.includes('2λ'+'₀₁₂₃'[axis.bary]+'−1'))throw Error('wrong axis label');
    const bary=p=>axis.bary===0?1-p.reduce((a,b)=>a+b,0):p[axis.bary-1];
    for(const t of figureScaleTicks(kind,33)){
      const p=figureAxisPoint(axis,t.x);
      near(2*bary(p)-1,t.x);
      if(p.some(v=>v<0)||p.reduce((a,b)=>a+b,0)>1+1e-12)throw Error('tick outside simplex');
    }
    const mid=figureAxisPoint(axis,0);
    near(bary(mid),0.5);
    if(kind==='legendre'){
      for(const root of gl(17).x){
        const tick=figureScaleTicks(kind,33).find(t=>t.height>0&&Math.abs(t.x-root)<1e-12);
        if(!tick)throw Error('missing simplex Gauss node tick');
        near(bary(figureAxisPoint(axis,tick.x)),(root+1)/2);
      }
    }
  }
}
for(const dim of [2,3]){
  const c=Array(dim).fill(1/(dim+1));
  const verts=[Array(dim).fill(0),...c.map((_,i)=>c.map((_,j)=>i===j?1:0))];
  for(const axis of figureCenterAxes({dim,c,verts,box:false})){
    for(let i=0;i<dim;i++) near(axis.a[i]+(axis.b[i]-axis.a[i])/(dim+1),c[i]);
  }
  const q=u=>[Math.sin(u),...Array(dim).fill(Math.cos(u)/Math.sqrt(dim))];
  const a=q(Math.PI/8), b=q(Math.PI/4);
  near(Math.acos(a.reduce((sum,v,i)=>sum+v*b[i],0)),Math.PI/8);
}
"""
        proc = subprocess.run([node, "-e", harness], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_template_data_i_keys_exist_in_en_and_de(self):
        with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
            tpl = fh.read()
        with open(os.path.join(ROOT, "i18n", "en.json"), encoding="utf8") as fh:
            en = json.load(fh)
        with open(os.path.join(ROOT, "i18n", "de.json"), encoding="utf8") as fh:
            de = json.load(fh)
        keys = set(re.findall(r'data-i="([^"]+)"', tpl))
        self.assertTrue(keys)
        for k in sorted(keys):
            self.assertIn(k, en, f"data-i='{k}' missing from i18n/en.json")
            self.assertIn(k, de, f"data-i='{k}' missing from i18n/de.json")

    def test_404_router_handles_en_de_preview_and_invalid_paths(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        fams = [
            {"id": "xiao_gimbutas_2010", "role": "literature", "rules": [{"domain": "triangle"}]},
            {"id": "minimal_pi", "role": "pi", "rules": [{"domain": "tetra"}]},
        ]
        page = build_atlas.render_404(fams)
        m = re.search(r"<script>([\s\S]*?)</script>", page)
        self.assertIsNotNone(m)
        script = m.group(1)
        harness = """
const script = process.argv[1];
const cases = [
  ["/cubature_atlas/tetra/npi/8/", "", "", "/cubature_atlas/?dom=tetra&src=found&n=8"],
  ["/cubature_atlas/de/tetra/bestpi/20/", "", "", "/cubature_atlas/de/?dom=tetra&src=bestpi&n=20"],
  ["/cubature_atlas/square/bestpo/8/", "", "", "/cubature_atlas/?dom=square&src=bestpo&n=8"],
  ["/cubature_atlas/de/square/npo/12/", "?mode=rel", "#tbl", "/cubature_atlas/de/?dom=square&src=out&n=12&mode=rel#tbl"],
  ["/cubature_atlas/pr-preview/pr-412/cube/npi/53/", "", "", "/cubature_atlas/pr-preview/pr-412/?dom=cube&src=found&n=53"],
  ["/cubature_atlas/pr-preview/pr-412/de/triangle/xiao_gimbutas_2010/10/", "", "", "/cubature_atlas/pr-preview/pr-412/de/?dom=triangle&src=f%3Axiao_gimbutas_2010&n=10"],
  ["/square/", "", "", "/?dom=square"],
  ["/cubature_atlas/interval/lob/5/", "", "", "/cubature_atlas/?dom=interval&src=lob&n=5"],
  ["/cubature_atlas/tetra/invalid_src/8/", "", "", null],
  ["/cubature_atlas/rules/foo/square/", "", "", null],
  ["/cubature_atlas/rules/foo/square/CA-C2-01-1-PI-T.html", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/foo/square/CA-C2-01-1-PI-T.json"],
  ["/cubature_atlas/de/rules/foo/square/CA-C2-01-1-PI-T.html", "", "", "https://github.com/jukzi/cubature_atlas/blob/main/rules/foo/square/CA-C2-01-1-PI-T.json"],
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


if __name__ == "__main__":
    unittest.main()
