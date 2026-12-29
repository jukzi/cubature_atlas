"""Regression tests for 4D comparison palettes and symmetry descriptions."""

import os
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Compare4DTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_four_dimensional_comparison_palettes_and_symmetry(self):
        script = r"""
const assert=require('assert'),fs=require('fs'),html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
eval(html.split('\n').find(line=>line.startsWith('function dot3(')));
eval(read('var SY_SQ3=','var SY_FIG='));
eval(read('var SY_KEYS=','/* number of polynomials'));
eval(read('function comparisonSymmetry(','function comparisonNumbers('));
eval(html.split('\n').find(line=>line.startsWith('function symHref(')));
eval(html.split('\n').find(line=>line.startsWith('function symLabel(')));
eval(html.split('\n').find(line=>line.startsWith('function lerpc(')));
eval(html.split('\n').find(line=>line.startsWith('function parse(')));
eval(read('function rotate4(','function drawRuleCanvas('));
const DOM={},ruleCatalog={},st={dom:'tesseract',size:true},hov={i:-1},window={devicePixelRatio:1};
const zoomCtx=()=>1,lastCol=p=>p.at(-1),OVERLAY_COLORS=['#1b3a8c','#9b1c1c'],OV_SECOND=1e6,cssv=k=>({'--w0':'#b0c9df','--w1':'#183953','--ink':'#222','--soft':'#eee','--bad':'#f00'}[k]||'#888');
const inDomain=()=>true,fmt=String;
let LANG='en',translations;
const t=k=>translations[k],nodes={};
class El {
  constructor(tag){this.tag=tag;this.children=[];}
  append(...x){this.children.push(...x);}
  prepend(...x){this.children.unshift(...x);}
  replaceChildren(...x){this.children=x;}
}
const document={createElement:tag=>new El(tag)},$=key=>nodes[key]||(nodes[key]=new El(key));
var symRendered=null,workspace='sym';
eval(read('function renderSym(','/* ---------- Workspace "Ideas"'));
for(const [dom,order] of Object.entries({tesseract:384,pentatope:120,hyperball:384,sphere3:384})){
  DOM[dom]={dim:4,lab:{en:dom,de:dom,ru:dom,zh:dom},box:dom==='tesseract',vol:1};
  ruleCatalog[dom]=[{rule:{sym:['full',order,dom==='pentatope'?'S5':'B4'],deg:11}},{rule:{sym:['none',1,'C1'],deg:7}}];
  assert.deepStrictEqual(SY_KEYS[dom],['full','none']);
  assert.strictEqual(comparisonSymmetry(dom,'full','full'),true);
  assert.strictEqual(comparisonSymmetry(dom,'none','full'),false);
  assert.strictEqual(comparisonSymmetry(dom,'g96','full'),false);
  assert.strictEqual(symHref(dom,['full']), '#sym-'+dom+'-full');
  for(const lang of ['en','de','ru','zh']){
    LANG=lang;translations=JSON.parse(fs.readFileSync('i18n/'+lang+'.json','utf8'));
    st.dom=dom;renderSym(true);
    const card=$('#sym-cards').children.find(e=>e.id==='sym-'+dom+'-full');
    assert.ok(card,'missing full symmetry card: '+dom);
    assert.ok(card.children[0].children[0].textContent.includes(String(order)));
    assert.ok(card.children[1].children[0].innerHTML.includes(String(order)));
    assert.strictEqual($('#sym-toc').children[0].href,symHref(dom,['full']));
  }
}
st.dom='tesseract';LANG='en';
translations=JSON.parse(fs.readFileSync('i18n/en.json','utf8'));
DOM.tesseract.vol=16;
DOM.tesseract.verts=Array.from({length:16},(_,i)=>[0,1,2,3].map(k=>i&(1<<k)?1:-1));
DOM.tesseract.edges=DOM.tesseract.verts.flatMap((_,i)=>[1,2,4,8].filter(k=>i<(i^k)).map(k=>[i,i^k]));
const data=JSON.parse(fs.readFileSync('rules/literature/4d/tesseract/sym/frontin_2021/CA-C4-11-272-PI-FR.json','utf8'));
const r={pts:data.nodes},fills=[];
const ctx=new Proxy({fill(){fills.push(this.fillStyle);}}, {get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
const canvas=()=>({clientWidth:320,clientHeight:320});
drawProjection4(canvas(),ctx,r,0,{palette:['#b0c9df','#183953']});
const blue=fills.slice();fills.length=0;
drawProjection4(canvas(),ctx,r,0,{palette:['#edc0c0','#700000']});
const red=fills.slice();fills.length=0;
assert.strictEqual(blue.length,272);assert.strictEqual(red.length,272);
const rgb=s=>s.match(/\d+/g).map(Number);
assert.ok(blue.every(c=>{const [r,g,b]=rgb(c);return b>r;}));
assert.ok(red.every(c=>{const [r,g,b]=rgb(c);return r>b;}));
assert.ok(new Set(red).size>1,'weight palette must retain gradient');
const oc=canvas();drawProjection4(oc,ctx,r,0,{overlay:r});
assert.ok(fills.slice().every(c=>c===OVERLAY_COLORS[0]),'overlay still uses fixed blue circles');
assert.strictEqual(oc._pts.filter(q=>q.i>=OV_SECOND).length,272,'red crosses remain hit-testable');
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)
