"""Published lower companions use their own weights and lower-only nodes."""
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import build_atlas


class EmbeddedViewTests(unittest.TestCase):
    def test_lazy_chunk_companion_hash_and_data(self):
        rule = {'id': 'CA-C2-05-3-PI-EMB', 'domain': 'square', 'degree': 5,
                'nodes': [[0., 0.], [1., 0.], [-1., 0.]], 'weights': [2., 1., 1.],
                '_sha': 'unchanged-upper', 'embedding': {'status': 'found', 'points': 2,
                'weights': [[0, 3.]], 'extra_nodes': [[0., 1., 1.]],
                'certificate': {'status': 'proven'}}}
        families = [{'id': 'test', 'rules': [rule]}]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ATLAS_CACHE_DIR': tmp}):
            v1, packed = build_atlas.pts_files(families)['square~low']
            data = json.loads(gzip.decompress(packed))
            self.assertEqual(data['points'][rule['id']][0], [0., 0., 2.])
            self.assertEqual(data['embedded'][rule['id']], {'weights': [[0, 3.]], 'extra_nodes': [[0., 1., 1.]]})
            rule['embedding']['weights'][0][1] = 2.5
            v2, packed2 = build_atlas.pts_files(families)['square~low']
            self.assertNotEqual(v1, v2)
            self.assertEqual(json.loads(gzip.decompress(packed2))['points'], data['points'])
            self.assertEqual(json.loads(gzip.decompress(packed2))['embedded'][rule['id']]['weights'], [[0, 2.5]])

    @unittest.skipUnless(shutil.which('node'), 'node not installed')
    def test_selected_lower_is_real_immutable_rule(self):
        script = r"""
const assert=require('assert'),html=require('fs').readFileSync('site_template/index.html','utf8');
const quality={geometry:3},PTS_EMBED={};
const r={id:'R',deg:5,n:4,q:'PI',sym:['full'],kind:'nc',pts:[[0,0,1],[1,0,2],[0,1,3],[1,1,4]],embedding:{status:'found',certified:true,degree:3,points:3,quality:'NI'}};
PTS_EMBED.R={weights:[[0,5],[2,-1]],extra_nodes:[[.5,.5,6]]};
eval(html.slice(html.indexOf('var lowerViewCache='),html.indexOf('function upperViewRule(')));
const before=JSON.stringify(r),low=embeddedViewRule(r,true);
assert.deepStrictEqual(low.pts,[[0,0,5],[0,1,-1],[.5,.5,6]]);
assert.equal(low.deg,3);assert.equal(low.n,3);assert.equal(low.q,'NI');assert.equal(low.id,'R-lower');
assert.equal(low.kind,undefined);assert.equal(low.sym,undefined);
assert.strictEqual(embeddedViewRule(r,true),low);assert.strictEqual(embeddedViewRule(r,false),r);assert.equal(JSON.stringify(r),before);
quality.geometry=2;assert.strictEqual(embeddedViewRule(r,true),r);quality.geometry=3;
assert.strictEqual(embeddedViewRule({...r,embedding:{...r.embedding,certified:false}},true).pts,r.pts);
assert.equal(embeddedViewRule({...r,pts:null},true).pts,null);
assert.equal(embeddedViewRule({...r,id:'missing'},true).pts,null);
// Inline/full payload works without fetching a chunk.
assert.deepStrictEqual(embeddedViewRule({...r,id:'full',embedding:{...r.embedding,...PTS_EMBED.R}},true).pts,low.pts);
const t=k=>({embeddedViewHigh:'Higher rule',embeddedViewLow:'Lower rule',rpDegree:'Degree',nodes:'nodes'}[k]||k),fmt=String,escA=String,pairDegree=n=>String(n);
let focused=false,shown=r;
const button={focus(){focused=true}};
const box={querySelector(){return button}};
const document={activeElement:button};
const highHtml=embeddedNodeButton(r,false),lowHtml=embeddedNodeButton(r,true);
assert(highHtml.includes('aria-pressed="false"'));assert(lowHtml.includes('aria-pressed="true"'));
assert(highHtml.includes('inactive" data-number="3"'));assert(lowHtml.includes('inactive" data-number="4"'));
assert(highHtml.includes('Lower rule · Degree 3 · 3 nodes'));assert(lowHtml.includes('Higher rule · Degree 5 · 4 nodes'));
assert(embeddedDegreeHtml(r,5,false).includes('inactive" data-number="3"'));
assert(embeddedDegreeHtml(r,5,true).includes('inactive" data-number="5"'));
function choose(low){shown=embeddedViewRule(r,low)}
assert(embeddedToggleFocused(box));bindEmbeddedToggle(box,false,choose,true);assert(focused);button.onclick();assert.deepStrictEqual(shown,low);
bindEmbeddedToggle(box,true,choose,false);button.onclick();assert.strictEqual(shown,r);
quality.geometry=2;assert.equal(embeddedNodeButton(r,true),'4');assert.equal(embeddedDegreeHtml(r,5,true),'5');quality.geometry=3;
assert(html.includes('comparisonDisplayRules=comparisonRules.map((r,i)=>embeddedViewRule(r,st.compareLow?.[i]))'));
assert(html.includes('var rules=comparisonDisplayRules;'));
assert(html.includes('var weights=comparisonDisplayRules.map'));
assert(!html.includes('id="embedded-rule-switch"'));assert(!html.includes('id="embedded-example-switch"'));
"""
        subprocess.run(['node', '-e', script], cwd=ROOT, check=True)
