"""Homepage uses the actual filtered rule catalogue and navigates to a selected rule."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HomepageTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_best_viewable_rule_filters_grid_and_direct_navigation(self):
        script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
eval(read('var GROUPS=', 'var SERCOL='));
const domains=GROUPS.flatMap(g=>g[1]);
const DOM=Object.fromEntries(domains.map(d=>[d,{lab:{en:d},gauss:Array(25).fill(25)}]));
DOM.interval.gauss=Array.from({length:25},(_,i)=>Math.ceil((i+2)/2));
DOM.disk.gauss=Array.from({length:25},(_,i)=>(i+2)*Math.ceil((i+3)/4));
const F=(id,role,geometry,weights,rules,formula)=>({id,role,filter:{geometry,weights},rules,formula,
  short:{en:id},name:{en:id}});
const R=(id,deg,n,geometry,weights)=>({id,deg,n,filter:{geometry,weights}});
const P=['positive'],E=['positive','equal'],T=['positive','theoretical'];
const families=[
 F('sym','own',2,P,{triangle:[R('exact-five',5,9,2,P),R('more-exact',7,8,2,P),R('high-sym',37,70,2,P)],tetra:[R('high-tetra',45,100,2,P)]}),
 F('free','own',1,P,{triangle:[R('smaller-but-free',5,7,1,P),R('high-free',52,110,1,P)]}),
 F('equal','own',1,E,{triangle:[R('equal',5,12,1,E)]}),
 F('mixed','literature',0,[],{triangle:[R('lit-sym',5,8,2,P),R('lit-out',5,5,0,[])]}),
 F('gauss_legendre','own',2,P,{interval:[R('GL3',3,2,2,P)]},'gauss'),
 F('limit','own',5,P,{})];
families.at(-1).filter.geometryLimitByDomain={sphere:4};
// Fixed formula families are kept as compact analytic selectors normally,
// but expose certified stored pairs separately under Embedded.
const boole=R('Boole',5,5,5,P);
boole.filter.embedded=true;boole.filter.embeddedWeights=P;
boole.embedding={degree:3,points:3,status:'found',certified:true};
families.push({...F('boole','gauss',5,P,{interval:[boole]},'nc'),embeddedOnly:true});
const ATLAS={families,formulaFilters:{gauss:{geometry:2,weights:P},lob:{geometry:5,weights:P}}};
const FORMULA=['gauss','lob','cc','nc'], STUB_FORMULA={gauss:{interval:[1,3,5,7,9,11,13,15,17,19]},lob:{interval:[1,3,5,7,9,11,13,15,17,19]}};
const FORMULA_FILTERS=ATLAS.formulaFilters,ALL_FAMILY_RULES=new Map(families.map(f=>[f,f.rules]));
const QUALITY_WEIGHTS=[null,'positive','equal','theoretical'];
let quality={geometry:2,weights:1},ruleCatalog={};
eval(read('function qualityGeometryLimit(', 'function readQuality('));
function rebuild(){
  ruleCatalog={};
  for(const f of families)for(const d of Object.keys(ALL_FAMILY_RULES.get(f)))
    for(const rule of filterFamilyRules(f,d,ALL_FAMILY_RULES.get(f)[d],quality))
      (ruleCatalog[d] ||= []).push({rule,family:f});
}
const famHas=()=>false;
const formulaDeg=(k,n)=>k==='lob'?2*Math.max(2,Math.ceil((n+3)/2))-3:2*Math.ceil((n+1)/2)-1;
const symN=n=>n<2?2:n%2?n:n+1;
const inRepo=(k,d,n)=>!!STUB_FORMULA[k]&&formulaFilterMatch(k,d)&&STUB_FORMULA[k].interval.includes(formulaDeg(k,n));
// Minimal DOM surface exercised by the real renderer and click handler.
class Elt {
  constructor(tag){this.tag=tag;this.children=[];this.dataset={};this.attrs={};this.classList={toggle(){},add(){}};this.textContent='';}
  append(...els){this.children.push(...els);}
  replaceChildren(...els){this.children=els;}
  insertRow(){let x=new Elt('tr');this.append(x);return x;}
  insertCell(){let x=new Elt('td');this.append(x);return x;}
  setAttribute(k,v){this.attrs[k]=v;}
  getAttribute(k){return this.attrs[k];}
}
const table={tHead:new Elt('thead'),tBodies:[new Elt('tbody')],dataset:{}},load=new Elt('button'),$=q=>q==='#home-matrix'?table:q==='#home-load-all'?load:null;
let META_ST='ready',META_PROMISE=null,metaRequests=0;
function ensureMeta(){if(!META_PROMISE){metaRequests++;META_ST='loading';META_PROMISE={};}}
const document={createElement:tag=>new Elt(tag),createTextNode:v=>v},domIcon=d=>new Elt('svg');
const t=k=>k,fmt=n=>String(n),familyShort=f=>f.id,srcLabel=k=>k,LANG='en',URLL={en:'https://example.test/atlas/'};
let st={dom:'interval',n:1,src:'gauss'},workspace='home',navs=0,scrolls=[];
const window={scrollTo:opts=>scrolls.push(opts)};
const navigate=fn=>{navs++;fn();},changeViewDomain=d=>{st.dom=d;st.rule=null;},
  selectViewSource=k=>{st.src=k;st.rule=null;},showWorkspace=k=>{workspace=k;};
eval(read('var HOME_DEGREES=', 'function showWorkspace(key){'));
rebuild();
assert.equal(homeBestRule('triangle',5).id,'lit-sym'); // ties prefer matching degree
assert.equal(homeBestRule('triangle',6).id,'more-exact'); // higher degree covers it
assert.equal(homeBestRule('interval',2).n,2);
assert.equal(homeBestRule('interval',2).deg,3);
assert.ok(!ruleCatalog.interval.some(item=>item.rule.id==='Boole'));
assert.equal(homeBestRule('disk',2),null);
assert.equal(homeBestRule('sphere',5),null);
assert.equal(homeBestRule('cube',5),null);
assert.equal(initialWorkspace(new URLSearchParams(),null),'home');
assert.equal(initialWorkspace(new URLSearchParams('geometry=2&weights=1'),null),'home');
assert.equal(initialWorkspace(new URLSearchParams('dom=triangle&n=5'),null),'rule');
assert.equal(initialWorkspace(new URLSearchParams('tab=overview'),null),'stats');
assert.equal(initialWorkspace(new URLSearchParams('tab=home'),{dataset:{workspace:'help'}}),'help');
renderHome();
assert.equal(table.tHead.children.length,2);
assert.equal(table.tHead.children[1].children.length,domains.length);
assert.equal(table.tBodies[0].children.length,19);
assert.ok(table.tBodies[0].children.every(r=>r.children.length===domains.length+1));
let a=table.tBodies[0].children[4].children[1+domains.indexOf('triangle')].children[0];
assert.equal(a.textContent,'8');
assert.equal(a.attrs['aria-label'],'triangle · rpDegree 5 · 8 nodes · mixed');
assert.equal(a.title,a.attrs['aria-label']);
let url=new URL(a.href);assert.equal(url.searchParams.get('rule'),'lit-sym');
assert.equal(url.searchParams.get('geometry'),'2');assert.equal(url.searchParams.get('weights'),'1');
assert.equal(url.searchParams.get('tab'),'rule');
let prevented=false;
a.onclick({button:0,preventDefault(){prevented=true;}});
assert.equal(prevented,true);assert.equal(navs,1);assert.equal(workspace,'rule');
assert.equal(st.dom,'triangle');assert.equal(st.n,5);assert.equal(st.rule,'lit-sym');
a.onclick({button:0,ctrlKey:true,preventDefault(){throw Error('must allow native navigation')}});
assert.equal(navs,1);
let header=table.tHead.children[1].children[domains.indexOf('tetra')].children[0];
assert.equal(header.tag,'a');
let headerURL=new URL(header.href);
assert.equal(headerURL.searchParams.get('tab'),'stats');
assert.ok(header.attrs['aria-label'].includes('domGoStats'));
assert.equal(headerURL.searchParams.get('dom'),'tetra');
assert.equal(headerURL.searchParams.get('geometry'),'2');
assert.equal(headerURL.searchParams.get('weights'),'1');
header.onclick({button:0,ctrlKey:true,preventDefault(){throw Error('must allow native navigation')}});
assert.equal(navs,1);
workspace='home';prevented=false;
header.onclick({button:0,preventDefault(){prevented=true;}});
assert.equal(prevented,true);assert.equal(navs,2);
assert.equal(workspace,'stats');assert.equal(st.dom,'tetra');
assert.deepEqual(scrolls,[{top:0,left:0,behavior:'instant'}]);
assert.ok(html.includes('--home-divider:color-mix(in srgb,var(--muted) 65%,var(--line))'));
quality={geometry:0,weights:0};rebuild();renderHome();
assert.equal(homeBestRule('triangle',5).id,'lit-out');
quality={geometry:1,weights:2};rebuild();renderHome();
assert.equal(homeBestRule('triangle',5).id,'equal');
assert.equal(homeBestRule('sphere',5),null);
quality={geometry:5,weights:1};rebuild();renderHome();
assert.equal(homeBestRule('sphere',5),null); // boundary filter not meaningful on a closed surface
assert.equal(homeBestRule('triangle',5),null);
assert.equal(table.tBodies[0].children[4].children[1+domains.indexOf('triangle')].textContent,'–');
assert.ok(html.includes(".ticon{opacity:.7;fill:none;stroke:currentColor;"));
assert.ok(html.includes("title.append(domIcon(dom),document.createTextNode"));
assert.ok(html.includes("#home-matrix .home-group-end,#home-matrix tbody th,#home-matrix thead th.home-degree{border-right:2px solid var(--home-divider)}"));
assert.ok(html.includes("#home-matrix thead th.home-domain-group{border-bottom:2px solid var(--home-divider)}"));
assert.ok(!html.includes('data-i="homeUse"'));
assert.ok(html.indexOf('id="home-filter-slot"')<html.indexOf('id="home-matrix"'));
assert.ok(html.includes("if(key==='home')$('#home-filter-slot').append(filterBar)"));
assert.ok(html.includes("else $('#data-domains').after(filterBar)"));
assert.ok(html.includes("#home-matrix td a{display:block;text-align:right;"));
assert.ok(html.includes("#home-matrix{border-collapse:separate;border-spacing:0;table-layout:fixed;width:100%;font-size:13px;white-space:nowrap}"));
assert.ok(html.includes("#home-matrix col{width:88px}"));
assert.ok(html.includes("#home-matrix .home-domain-name{display:flex;flex-direction:column;align-items:center;gap:3px;color:var(--ink);text-decoration:none;white-space:normal;overflow-wrap:break-word;hyphens:auto;line-height:1.2}"));
assert.ok(html.includes("#home-matrix td a,#home-matrix td.home-missing{padding:5px 8px;font:500 13px/18px var(--f-mono)}"));
assert.ok(html.includes('data-i="homeBestTitle"'));
assert.ok(html.indexOf('id="tab-home"')<html.indexOf('id="tab-rule"'));
assert.ok(html.includes("key==='help'||key==='data'||key==='home'"));
assert.ok(html.includes("['home','rule','stats','examples','data','comparison']"));
// The initial Home state stays compact and does not request full metadata.
quality={geometry:2,weights:1};rebuild();META_ST='idle';renderHome();
assert.equal(table.tBodies[0].children.length,19);
assert.equal(metaRequests,0);
assert.equal(load.hidden,false);
let earlyLink=table.tBodies[0].children[4].children[1+domains.indexOf('triangle')].children[0];
earlyLink.onclick({button:0,preventDefault(){throw Error('direct link must work before metadata arrives')}});
load.onclick();
assert.equal(metaRequests,1);
assert.equal(load.disabled,true);
assert.equal(table.tBodies[0].children.length,19);
// Failure leaves the button available for retry.
META_ST='err';META_PROMISE=null;renderHome();assert.equal(load.disabled,false);assert.equal(load.hidden,false);
load.onclick();assert.equal(metaRequests,2);
META_ST='ready';META_PROMISE=null;renderHome();
assert.equal(load.hidden,true);
const displayedGrades=()=>table.tBodies[0].children.map(r=>Number(r.children[0].textContent));
assert.ok(displayedGrades().includes(37));
assert.ok(displayedGrades().includes(45));
assert.ok(!displayedGrades().includes(38)); // no exact-degree source anywhere
assert.ok(!displayedGrades().includes(2)); // only a virtual disk product had degree two
assert.ok(!displayedGrades().includes(52)); // filtered out
assert.ok(table.tBodies[0].children.every(r=>r.children.slice(1).some(c=>c.children.length)));
assert.ok(displayedGrades().every((n,i,arr)=>!i||n>arr[i-1]));
for(const row of homeAllRows(domains.map(dom=>({dom})))) {
 for(const d of domains)assert.deepEqual(row.choices[d],homeBestRule(d,row.degree));
}
quality={geometry:0,weights:0};rebuild();renderHome();
assert.ok(displayedGrades().includes(52));
quality={geometry:5,weights:1};rebuild();renderHome();
assert.ok(!displayedGrades().includes(37));assert.ok(!displayedGrades().includes(45));
assert.ok(table.tBodies[0].children.every(r=>r.children.slice(1).some(c=>c.children.length)));
// Only exact higher-degree pairs qualify, including asymmetric stored rules.
for(const rule of families[1].rules.triangle){
  if(rule.deg===5){rule.filter.embedded=true;rule.filter.embeddedWeights=P;rule.embedding={degree:3,points:4,shared:3,extra:1,evaluations:8,status:'found',certified:true};}
}
for (const [family,idx,lower,shared] of [[families[0],0,5,5],[families[3],0,5,2]]){
  const r=family.rules.triangle[idx];r.filter.embedded=true;r.filter.embeddedWeights=P;
  r.embedding={degree:3,points:lower,shared,extra:lower-shared,evaluations:r.n+lower-shared,status:'found',certified:true};
}
quality={geometry:3,weights:1};rebuild();renderHome();
assert.equal(homeBestRule('triangle',5).id,'smaller-but-free');
assert.equal(homeBestRule('triangle',5).evaluations,8);
assert.equal(homeBestRule('triangle',5).n,7);
assert.equal(homeBestRule('triangle',3),null);
assert.equal(homeBestRule('triangle',4),null);
assert.equal(homeBestRule('triangle',5).lowerCount,4);
assert.equal(homeBestRule('interval',5).src,'f:boole');
assert.equal(homeBestRule('interval',5).lowerCount,3);
assert.equal(homeBestRule('interval',3),null);
assert.ok(!formulaFilterMatch('gauss','interval'));
assert.deepStrictEqual(table.tBodies[0].children.map(r=>r.children[0].textContent),['3/5']);
const embeddedLink=table.tBodies[0].children[0].children[1+domains.indexOf('triangle')].children[0];
assert.equal(embeddedLink.textContent,'8');
assert.equal(new URL(embeddedLink.href).searchParams.get('qualityVersion'),'3');
assert.equal(new URL(embeddedLink.href).searchParams.get('n'),'5');
assert.equal(new URL(embeddedLink.href).searchParams.get('geometry'),'3');
// Lazy initial data uses the same exact pair and lower count; it must not
// substitute the degree-five pair for an absent degree-four pair.
META_ST='idle';META_PROMISE=null;
ATLAS.homeRules=[[5,5,'f:boole','Boole','Boole',3,5,3,0],[7,5,'f:free','smaller-but-free','free',4,8,3,1]];
ATLAS.homeMatrix={'3,1':{interval:[-1,-1,-1,-1,0],triangle:[-1,-1,-1,-1,1]}};
assert.equal(homeBestRule('interval',5).lowerCount,3);
assert.equal(homeBestRule('interval',4),null);
assert.equal(homeBestRule('triangle',5).evaluations,8);
assert.equal(homeBestRule('triangle',5).n,7);
META_ST='ready';
assert.ok(html.includes("if(key!=='home'&&typeof ensureMeta==='function')ensureMeta();"));
assert.ok(!html.includes("urlWrite();\nif(typeof ensureMeta==='function')ensureMeta();"));

"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_disk_formula_count_matches_even_and_odd_deep_links(self):
        script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const DOM={disk:{dim:2}},grc={},MAX_PRODUCT_4D_POINTS=65536;
const gaussJacobi=(m,k)=>[Array(m).fill(0),Array(m).fill(2/m)];
eval(read('function gaussRule(', 'var irc='));
for(const n of [2,3,4,5,6,7,18,19]){
 const r=gaussRule('disk',n);
 assert.equal(r.n,(n+1)*Math.ceil((n+2)/4));
 assert.equal(r.deg,n);
}
assert.notStrictEqual(gaussRule('disk',2),gaussRule('disk',3));
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
