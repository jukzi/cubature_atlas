"""Domain lists in the static and interactive Atlas share one display order."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from domain_order import DOMAINS, GROUPS
from home_static import render_matrix
from rule_paths import INTRINSIC_DIMENSION


class DomainOrderTests(unittest.TestCase):
    def test_group_order_and_static_matrix(self):
        expected = ("tetra", "cube", "pyramid", "prism", "cone", "cylinder",
                    "shell", "ball", "sphere3", "space_gauss")
        self.assertEqual(dict(GROUPS)["3D"], expected)
        self.assertEqual(set(DOMAINS), set(INTRINSIC_DIMENSION))
        for dimension, domains in GROUPS:
            self.assertTrue(all(INTRINSIC_DIMENSION[domain] == dimension.lower()
                                for domain in domains))
        matrix = render_matrix({"families": []}, {"degree": "Degree"})
        self.assertIn('<colgroup><col span="%d"></colgroup>' % (len(DOMAINS)+1), matrix)
        self.assertEqual(re.findall(r'<th scope="col" data-dom="([^"]+)"', matrix),
                         list(DOMAINS))

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_interactive_tab_bar_and_domain_cards(self):
        script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
eval(read('var GROUPS=', 'var SERCOL='));
const expected=JSON.parse(process.argv[1]);
assert.deepEqual(GROUPS,expected);
const order=expected.flatMap(g=>g[1]);
const DOM=Object.fromEntries(order.map(d=>[d,{lab:{en:d},range:d}]));
const LANG='en',t=k=>k,domIcon=()=>new Elt('svg'),domFigure=()=>new Elt('svg'),fsButton=()=>{};
class Elt {
  constructor(tag){this.tag=tag;this.children=[];this.dataset={};}
  append(...els){this.children.push(...els);}
  replaceChildren(...els){this.children=els;}
}
const document={createElement:tag=>new Elt(tag),createTextNode:v=>v};
const nodes=Object.fromEntries(['#domains-title','#domains-intro','#domains-cards'].map(k=>[k,new Elt('div')]));
const $=q=>nodes[q],workspace='domains';
let domainsRendered=null;
eval(read('function buildDomainBar(', 'function buildTabs('));
eval(read('function renderDomains(', '/* Homepage:'));
const bar=new Elt('nav');
const buttons=buildDomainBar(bar,()=>{});
assert.deepEqual(buttons.map(b=>b.dataset.dom),order);
assert.deepEqual(bar.children.map(w=>w.children[0].children.map(b=>b.dataset.dom)),expected.map(g=>g[1]));
renderDomains(true);
const grids=nodes['#domains-cards'].children.filter(el=>el.className==='dmgrid');
assert.deepEqual(grids.map(g=>g.children.map(card=>card.id.slice(4))),expected.map(g=>g[1]));
assert.ok(html.includes("buildDomainBar($('#data-domains')"));
"""
        subprocess.run(["node", "-e", script, json.dumps(GROUPS)], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
