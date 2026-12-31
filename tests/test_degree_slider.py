"""Regression for a native degree range dragging across sparse degrees."""
import os
import shutil
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class DegreeSliderTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_drag_does_not_snap_the_thumb_back_until_release(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const events=()=>({listeners:{},addEventListener(k,f){(this.listeners[k]??=[]).push(f);},
  emit(k,e={}){for(const f of this.listeners[k]||[])f(e);}});
const window=events();
const control=()=>Object.assign(events(),{value:9,attrs:{},setAttribute(k,v){this.attrs[k]=v;}});
eval(read('var degreeRangeState=new WeakMap();','var comparisonRules='));
const degrees=[1,5,9,15,21],st={n:9,sharedDegree:true};
const ruleAt=n=>degrees.includes(n),degLimit=()=>21;
eval(read('function degNext(', 'function degTarget('));
eval(read('function degSnap(', "bindDegreeRange($('#deg')"));
const a=control(),b=control();
let changes=[];
function select(n){st.n=n;changes.push(n);syncDegreeRange(a,n);syncDegreeRange(b,n);}
bindDegreeRange(a,9,degSnap,select);
bindDegreeRange(b,9,degSnap,select);
function drag(input,id){input.emit('pointerdown',{button:0,pointerId:id,isPrimary:true});}
function move(input,v){input.value=v;input.oninput();}
drag(a,1);
move(a,10); assert.equal(st.n,15); assert.equal(a.value,10); assert.equal(b.value,15);
assert.equal(a.attrs['aria-valuetext'],'15');
assert.deepStrictEqual(changes,[15]);
// Repeated input at a gap (including a render from an async point load)
// must not reverse the direction based on the selected, snapped degree.
for(let i=0;i<5;i++){syncDegreeRange(a,st.n);move(a,10);}
assert.equal(a.value,10); assert.deepStrictEqual(changes,[15]);
move(a,11);assert.equal(st.n,15);assert.equal(a.value,11);
move(a,10);assert.equal(st.n,9);assert.equal(a.value,10);
move(a,11);assert.equal(st.n,15);assert.equal(a.value,11);
window.emit('pointerup',{pointerId:2});assert.equal(a.value,11);
window.emit('pointerup',{pointerId:1});assert.equal(a.value,15);
assert.deepStrictEqual(changes,[15,9,15]);
// Keyboard and programmatic selection still snap immediately.
move(a,16);assert.equal(st.n,21);assert.equal(a.value,21);
move(a,20);assert.equal(st.n,15);assert.equal(a.value,15);
select(9);assert.equal(a.value,9);assert.equal(b.value,9);
// The example slider uses the same controller, release outside the range
// and cancellation restore its selected degree and synchronize Figure A.
drag(b,3);move(b,8);assert.equal(st.n,5);assert.equal(b.value,8);assert.equal(a.value,5);
window.emit('pointercancel',{pointerId:3});assert.equal(b.value,5);
drag(b,4);move(b,6);assert.equal(st.n,9);b.emit('change');assert.equal(b.value,9);
// Comparison's actual degreeSlider function is rebound by each render.
const left=control(),right=control();
for(const q of [left,right])q.parentElement={querySelector:()=>q.output||(q.output={}),querySelectorAll:()=>[]};
let pair=[{rule:{deg:9}},{rule:{deg:9}}],list=[];
const fmt=String,navigate=f=>f(),quality={geometry:2},pairDegree=String;
eval(read('function hasEmbeddedView(', 'function embeddedViewRule('));
eval(read('function embeddedDegreeHtml(', 'function embeddedNodeButton('));
function changeComparisonDegree(next,index){
  if(index===undefined){pair[0].rule.deg=next;pair[1].rule.deg=next;}
  else pair[index].rule.deg=next;
}
eval(read('  function degreeSlider(input,n,index){','  if(pair[0].rule.deg!==pair[1].rule.deg)'));
function renderComparison(){degreeSlider(left,pair[0].rule.deg,0);degreeSlider(right,pair[1].rule.deg,1);}
renderComparison();
drag(left,5);move(left,10);assert.equal(pair[0].rule.deg,15);assert.equal(pair[1].rule.deg,15);
assert.equal(left.value,10);assert.equal(right.value,15);
move(left,10);assert.equal(pair[0].rule.deg,15);
window.emit('pointerup',{pointerId:5});assert.equal(left.value,15);
st.sharedDegree=false;
drag(right,6);move(right,14);assert.equal(pair[1].rule.deg,9);assert.equal(pair[0].rule.deg,15);
assert.equal(right.value,14);window.emit('pointerup',{pointerId:6});assert.equal(right.value,9);
assert.equal(left.listeners.pointerdown.length,1); // rebinding never duplicates listeners
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
