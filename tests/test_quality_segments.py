"""Compact quality selectors and endpoint-collocated interval formulas."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas as atlas


class QualitySegments(unittest.TestCase):
    def test_interval_formula_capabilities(self):
        configs = atlas.formula_filter_properties(atlas.load_families())
        self.assertEqual(configs['lob']['geometry'], 5)
        self.assertEqual(configs['cc']['geometry'], 5)
        self.assertEqual(configs['gauss']['geometry'], 2)
        self.assertEqual(configs['nc']['geometry'], 2)
        if shutil.which('node'):
            script = r"""
const assert=require('assert'), fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const cut=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const ATLAS={families:[]};
const FORMULA_FILTERS=JSON.parse(process.argv[1]), QUALITY_WEIGHTS=[null,'positive','equal','theoretical'];
let quality={geometry:5,weights:1};
eval(cut('function qualityGeometryLimit(', 'function familyFilterSpec('));
eval(cut('function formulaFilterMatch(', 'function filterFamilyRules('));
assert(formulaFilterMatch('lob','interval'));
assert(formulaFilterMatch('cc','interval'));
assert(!formulaFilterMatch('gauss','interval'));
assert(!formulaFilterMatch('nc','interval'));
quality={geometry:2,weights:1};
assert(formulaFilterMatch('gauss','interval'));
"""
            subprocess.run(['node','-e',script,json.dumps(configs)],cwd=ROOT,check=True)

    @unittest.skipUnless(shutil.which('node'), 'node not installed')
    def test_named_literature_guarantees_and_round_domains(self):
        families = {f['id']:f for f in atlas.load_families()}
        p = families['patterson_1968']['filter']
        limits = families['boundary_collocated']['filter']['geometryLimitByDomain']
        self.assertEqual(p, {'geometry':2, 'weights':['positive']})
        self.assertEqual(set(limits), {'sphere','ball','sphere3'})
        self.assertTrue(atlas.valid_family_filter(families['boundary_collocated']['filter']))
        self.assertFalse(atlas.valid_family_filter({'geometry':3,'weights':['positive'],'geometryLimitByDomain':{'unknown':2}}))
        script = r"""
const assert=require('assert'),fs=require('fs'),html=fs.readFileSync('site_template/index.html','utf8');
const cut=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const config=JSON.parse(process.argv[1]),r=(id,g,w)=>({id,filter:{geometry:g,weights:w}});
const pat={id:'patterson',role:'literature',filter:config.p,rules:{interval:[r('one',2,['positive','equal','theoretical']),r('five',2,['positive'])]}};
const mix={id:'mixed',role:'literature',rules:{interval:[r('a',2,['positive','theoretical']),r('b',2,['positive'])]}};
const full={id:'full',role:'literature',rules:{interval:[r('only',2,['positive','theoretical'])]}};
const round={id:'sphere-lit',role:'literature',rules:{sphere:[r('s',4,['positive'])]}};
const lob={id:'lob',role:'gauss',formula:'lob',filter:{geometry:5,weights:['positive']},rules:{interval:[r('lob1',5,['positive'])]}};
const ATLAS={families:[pat,mix,full,round,lob,{filter:{geometryLimitByDomain:config.limits},rules:{}}]},location={search:''};
eval(cut('var QUALITY_LABELS=','var PTS_BASE='));
quality={geometry:2,weights:3};applyQualityData();
assert.equal(namedFamilyMatch(pat,'interval'),false);assert.equal(namedFamilyMatch(mix,'interval'),false);assert.equal(namedFamilyMatch(full,'interval'),true);
assert.deepStrictEqual(pat.rules.interval.map(x=>x.id),['one']);assert.deepStrictEqual(mix.rules.interval.map(x=>x.id),['a']);
const LANGS=['en'],T={en:{srcLitB:'Literature'}},ruleCatalog={interval:[{rule:pat.rules.interval[0],family:pat},{rule:full.rules.interval[0],family:full}]};
eval(cut('var LITERATURE_GROUP=', 'function storedSelection('));
assert.deepStrictEqual(displayedCatalog('interval').map(item=>item.family.id),['literature','full']);
assert.strictEqual(displayedCatalog('interval')[0].source,pat);
quality={geometry:5,weights:1};applyQualityData();
assert.deepStrictEqual(qualityForDomain(quality,'sphere'),{geometry:4,weights:1});
assert.equal(qualityGeometryLimit('interval'),5);assert.equal(qualityGeometryLimit('sphere3'),4);assert.equal(qualityGeometryLimit('hyperball'),5);
assert.equal(round.rules.sphere.length,1);assert.equal(namedFamilyMatch(round,'sphere'),true);
assert.equal(namedFamilyMatch(pat,'interval'),false);assert.equal(lob.rules.interval.length,1);
quality={geometry:2,weights:1};applyQualityData();assert.equal(namedFamilyMatch(pat,'interval'),true);assert.equal(pat.rules.interval.length,2);
"""
        subprocess.run(['node','-e',script,json.dumps({'p':p,'limits':limits})],cwd=ROOT,check=True)

    @unittest.skipUnless(shutil.which('node'), 'node not installed')
    def test_segment_text_selection_and_keyboard(self):
        script = r"""
const assert=require('assert'),fs=require('fs'),html=fs.readFileSync('site_template/index.html','utf8');
const cut=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const markup=cut('<div class="quality-filters"','</header>');
assert(!markup.includes('type="range"'));
for(const axis of ['geometry','weights']) {
  assert(markup.indexOf('id="quality-'+axis+'-label"')<markup.indexOf('id="quality-'+axis+'"'));
  assert(markup.includes('id="quality-'+axis+'" role="radiogroup" aria-labelledby="quality-'+axis+'-label"'));
}
eval(cut('var QUALITY_LABELS=', 'var QUALITY_WEIGHTS='));
const ATLAS={families:[{filter:{geometryLimitByDomain:{sphere:4,disk:4,ball:4,sphere3:4,hyperball:4}}}]};
eval(cut('function qualityGeometryLimit(', 'function qualityMatches('));
const quality={geometry:2,weights:1},st={dom:'triangle'};let workspace='rule',dataDomain=null,focus=null,called=[];
const groups={'#quality-geometry':{dataset:{},children:[],append(el){this.children.push(el)}},'#quality-weights':{dataset:{},children:[],append(el){this.children.push(el)}}};
const $=selector=>groups[selector],t=key=>key;
const document={createElement(type){return {attrs:{},setAttribute(k,v){this.attrs[k]=v},focus(){focus=this}}}};
function changeQuality(axis,level){called.push([axis,level]);quality[axis]=level;renderQualityControls()}
eval(cut('function renderQualityControls(){','function changeQuality('));
renderQualityControls(); const geo=groups['#quality-geometry'].children, wt=groups['#quality-weights'].children;
assert.deepStrictEqual(geo.map(b=>b.textContent),QUALITY_LABELS.geometry);
assert.deepStrictEqual(wt.map(b=>b.textContent),QUALITY_LABELS.weights);
assert.deepStrictEqual(geo.map(b=>b.attrs['aria-checked']),['false','false','true','false','false','false']);
assert.deepStrictEqual(wt.map(b=>b.tabIndex),[-1,0,-1,-1]);
geo[3].onclick();assert.deepStrictEqual(called.pop(),['geometry',3]);assert.equal(geo[3].attrs['aria-checked'],'true');
geo[5].onclick();assert.deepStrictEqual(called.pop(),['geometry',5]);assert.equal(geo[5].attrs['aria-checked'],'true');
const key=k=>({key:k,preventDefault(){}});
geo[5].onkeydown(key('ArrowRight'));assert.strictEqual(focus,geo[0]);assert.equal(quality.geometry,0);
wt[1].onkeydown(key('End'));assert.strictEqual(focus,wt[3]);assert.equal(quality.weights,3);
wt[3].onkeydown(key('Home'));assert.strictEqual(focus,wt[0]);assert.equal(quality.weights,0);
assert.equal(geo.length,6);assert.equal(wt.length,4);assert.strictEqual(geo[0].attrs.role,'radio');
quality.geometry=5;st.dom='sphere';renderQualityControls();
assert.equal(geo[5].hidden,true);assert.equal(geo[4].attrs['aria-checked'],'true');assert.equal(groups['#quality-geometry'].dataset.count,'5');
geo[4].onkeydown(key('ArrowRight'));assert.strictEqual(focus,geo[0]);
quality.geometry=5;st.dom='triangle';renderQualityControls();assert.equal(geo[5].hidden,false);assert.equal(geo[5].attrs['aria-checked'],'true');
workspace='data';dataDomain='hyperball';renderQualityControls();assert.equal(geo[5].hidden,true);assert.equal(geo[4].attrs['aria-checked'],'true');

"""
        subprocess.run(['node','-e',script],cwd=ROOT,check=True)

    @unittest.skipUnless(shutil.which('node'), 'node not installed')
    def test_quality_segments_variable_widths_colons_and_touch_targets(self):
        script = r"""
const assert=require('assert'),fs=require('fs'),html=fs.readFileSync('site_template/index.html','utf8');
assert(html.includes(".quality-axis-label::after{content:':'}"));
assert(html.includes("title.textContent=t('rpDomain')+':'"));
assert(html.includes('.quality-segments{display:inline-flex;flex-wrap:wrap;'));
assert(!html.includes('quality-size-ruler'));
assert(!html.includes('document.write('));
assert(html.includes('.quality-help{grid-column:2;grid-row:1;align-self:start}'));
assert(html.includes('th .hi{display:inline-block;padding:6px 6px 6px 4px;margin:-6px -6px -6px 0;'));
assert(html.includes('td .oq,.sbtn .oq{display:inline-block;padding:6px 5px 6px 4px;margin:-6px -5px -6px -1px;'));
"""
        subprocess.run(['node','-e',script],cwd=ROOT,check=True)


if __name__ == '__main__':
    unittest.main()
