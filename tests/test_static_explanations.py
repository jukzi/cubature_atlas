"""Documentation and domain descriptions are usable before scripts load."""
import json
from pathlib import Path
import re
import sys
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas as atlas
from domain_order import DOMAINS


class StaticExplanationsTests(unittest.TestCase):
    def setUp(self):
        self.texts, self.docs, self.stale = atlas.check_i18n(False)
        self.template = (ROOT / 'site_template' / 'index.html').read_text(encoding='utf8')

    def generate(self, lang, preview=False):
        lang_texts = {**self.texts['en'], **self.texts[lang]}
        source = {
            'lang': lang, 'i18n': {lang: lang_texts},
            'doc': {lang: self.docs[lang]}, 'docStale': {lang: True},
            'families': [{'id': 'example', 'role': 'own', 'name': {'en': 'Example family'},
                          'description': {'en': 'Example & description'}, 'references': [42],
                          'rules': {'triangle': [{'id': 'example', 'deg': 1, 'n': 1, 'q': 'PI'}]},
                          'allFolders': {'triangle': ['rules/example/triangle']},
                          'folders': {'triangle': 'rules/example/triangle'}}],
            'refs': [{'n': 42, 'y': '2026', 't': 'Example & reference', 'u': 'https://example.com/ref'}],
            'links': {'data': '../data/index.html', 'zip': '../downloads/index.html'},
            'preview': preview,
        }
        stripped = {**source, 'families': [], 'refs': []}
        return atlas.page_html(self.template, stripped, lang, self.texts, home_source=source), source

    def test_static_help_and_domains_in_all_languages(self):
        for lang in atlas.LANGS:
            with self.subTest(lang=lang):
                page, source = self.generate(lang)
                section = re.search(r'<section id="doku".*?</section>', page, re.S).group()
                self.assertIn(self.docs[lang], section)
                self.assertIn('id="fam-example"', section)
                self.assertIn('Example &amp; description', section)
                self.assertIn('id="r42"', section)
                self.assertIn('href="#r42"', section)
                self.assertEqual(section.count('<code>rules/example/triangle/</code>'), 1)
                self.assertIn('href="../data/index.html"', section)
                self.assertIn('href="../downloads/index.html"', section)
                self.assertIn('href="#doku"', page)
                self.assertIn('#doku[hidden]{display:block!important}', page)
                domains = re.search(r'<section id="gebiete".*?</section>', page, re.S).group()
                for domain in DOMAINS:
                    self.assertIn('id="dom-' + domain + '"', domains)
                    self.assertIn(source['i18n'][lang]['domInfo_' + domain], domains)
                self.assertIn('#gebiete[hidden]{display:block!important}', domains)
                self.assertNotIn('"docStale":', page)
                self.assertNotIn('"domInfo_triangle":', page)
                self.assertIn('doc', source)
                self.assertIn('domInfo_triangle', source['i18n'][lang])

    def test_preview_omits_download_links(self):
        page, _ = self.generate('de', preview=True)
        section = re.search(r'<section id="doku".*?</section>', page, re.S).group()
        self.assertNotIn('href="../data/index.html"', section)
        self.assertNotIn('href="../downloads/index.html"', section)
        self.assertIn('id="r42"', section)


    @unittest.skipUnless(shutil.which('node'), 'Node.js not installed')
    def test_domain_renderer_reuses_static_descriptions_after_tab_switch(self):
        # Exercise the production function with a DOM-like stub; the old
        # description translation is deliberately absent from the JS data.
        script = r"""
const assert=require('assert');
class Element {
 constructor(tag){this.tagName=tag;this.children=[];this.innerHTML='';this.dataset={};}
 append(...children){for(const c of children){if(typeof c==='object')c.parentElement=this;this.children.push(c);}}
 replaceChildren(...children){this.children=[];this.append(...children);}
 querySelectorAll(q){assert.equal(q,'.dmcard[id] > p');return this.children.flatMap(g=>g.children).filter(e=>e.className==='dmcard').flatMap(c=>c.children.filter(p=>p.tagName==='p'));}
}
const document={createElement:t=>new Element(t),createTextNode:t=>t};
const box=new Element('div'), grid=new Element('div'), card=new Element('article'), p=new Element('p');
card.id='dom-triangle';card.className='dmcard';p.innerHTML='Static <em>description</em>';card.append(p);grid.append(card);box.append(grid);
const title=new Element('h2'), intro=new Element('div');const nodes={'#domains-cards':box,'#domains-title':title,'#domains-intro':intro};
const $=q=>nodes[q], LANG='en', DOM={triangle:{lab:{en:'Triangle'},range:'x,y'}};
const GROUPS=[['2D',['triangle']]], domIcon=()=>new Element('svg'), domFigure=()=>new Element('canvas'), fsButton=()=>{};
const t=k=>{assert.notEqual(k,'domInfo_triangle');return k;};
let workspace='domains',domainsRendered=null;
const src=process.argv[1];eval(src);
renderDomains(true);assert.equal(box.children[1].children[0].children[3].innerHTML,p.innerHTML);
workspace='home';renderDomains();workspace='domains';renderDomains();
assert.equal(box.children[1].children[0].children[3].innerHTML,p.innerHTML);
"""
        start = self.template.index('function renderDomains(')
        end = self.template.index('/* Homepage:', start)
        subprocess.run(['node', '-e', script, self.template[start:end]], check=True)


if __name__ == '__main__':
    unittest.main()
