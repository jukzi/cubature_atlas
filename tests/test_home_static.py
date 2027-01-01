"""Initial-HTML SEO tests: default matrix, real links and localized metadata."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas as atlas
import home_static as static


class HomeStaticTests(unittest.TestCase):
    def setUp(self):
        def rule(rid, deg, n, geometry):
            return {"id": rid, "deg": deg, "n": n, "q": "PI",
                    "filter": {"geometry": geometry, "weights": ["positive"]}}

        self.data = {
            "families": [
                {"id": "lit", "role": "literature", "rules": {
                    "triangle": [rule("CA-T2-05-7-PI-CH", 5, 7, 2),
                                 rule("CA-T2-05-6-PI-UNSYM", 5, 6, 1)],
                    "tetra": [rule("CA-T3-12-123-PI-XG", 12, 123, 2)],
                }},
                {"id": "own", "role": "own", "filter": {"geometry": 2, "weights": ["positive"]},
                 "rules": {"triangle": [rule("bad-guarantee", 5, 6, 2),
                                        rule("breaks-guarantee", 7, 9, 1)]}},
            ],
            "stored": {"gauss": {"interval": [1, 3, 5, 7, 9, 11]}},
            "formulaFilters": {"gauss": {"geometry": 2, "productGeometry": {"default": 1, "square": 2},
                                         "weights": ["positive"]}},
        }
        self.texts = {l: json.loads((ROOT / "i18n" / (l+".json")).read_text()) for l in atlas.LANGS}
        self.template = (ROOT / "site_template" / "index.html").read_text()

    def test_best_table_matches_default_filters_and_formula(self):
        table = static.best_table(self.data)
        self.assertEqual(table["triangle", 5]["id"], "CA-T2-05-7-PI-CH")
        self.assertEqual(table["triangle", 3]["deg"], 5)
        self.assertEqual(table["tetra", 12]["n"], 123)
        self.assertNotIn(("tetra", 13), table)
        self.assertNotIn(("square", 4), table)  # virtual Gauss product excluded
        self.assertEqual(table["interval", 2]["deg"], 3)
        self.assertEqual(table["interval", 2]["n"], 2)

    def test_embedded_filter_exact_grade_and_secondary_count(self):
        def pair(rid, degree, count, lower, certified=True, extra=0):
            return {"id":rid,"deg":degree,"n":count,"q":"PI",
                    "filter":{"geometry":1,"weights":["positive"],"embedded":certified,
                              "embeddedWeights":["positive"] if certified else []},
                    "embedding":{"status":"found","degree":degree-2,"points":lower,"certified":certified,"shared":lower-extra,"extra":extra,"evaluations":count+extra}}
        data={"families":[{"id":"own","role":"own","filter":{"geometry":1,"weights":["positive"]},
               "rules":{"triangle":[pair("more-low",5,12,8),pair("less-low",5,12,6),
                                     pair("not-certified",5,11,4,False),pair("higher",7,20,7),
                                     pair("partial",5,9,5,extra=2),pair("expensive-partial",5,8,7,extra=6)]}}]}
        result=static.best_table(data,geometry=3)
        self.assertNotIn(("triangle",4),result)
        self.assertEqual(result["triangle",5]["id"],"partial")
        self.assertEqual(result["triangle",5]["n"],9)
        self.assertEqual(result["triangle",5]["evaluations"],11)
        self.assertEqual(result["triangle",7]["id"],"higher")
        self.assertEqual(static.best_table(data,geometry=3,weights="equal"),{})
        matrix=static.home_matrix_payload(data,"en")
        ix=matrix["homeMatrix"]["3,1"]["triangle"][4]
        self.assertEqual(matrix["homeRules"][ix][0],9)
        self.assertEqual(matrix["homeRules"][ix][5:], [5,11,3,2])

    def test_raw_home_is_visible_translated_and_linked(self):
        for lang in atlas.LANGS:
            with self.subTest(lang=lang):
                page = atlas.page_html(self.template, self.data, lang, self.texts)
                home = re.search(r'<section id="atlas-home"[^>]*>.*?</section>(?=\s*<section id="gebiete")', page, re.S).group()
                self.assertNotIn('hidden', home.split('>', 1)[0])
                self.assertIn(self.texts[lang]["homeIntro"], home)
                self.assertNotIn('cubature_literatur', home)
                footer = re.search(r'<footer>.*?</footer>', page, re.S).group()
                self.assertIn('<a href="https://jukzi.github.io/cubature_literatur/" data-i="footerBibliographyLink">'
                              + static.esc(self.texts[lang]["footerBibliographyLink"]) + "</a>", footer)
                self.assertIn(static.esc(self.texts[lang]["foot"]), footer)
                self.assertEqual(page.count('href="https://jukzi.github.io/cubature_literatur/"'), 1)
                self.assertIn(self.texts[lang]["homeNoScript"], home)
                self.assertIn(self.texts[lang]["qualityGuideTitle"], home)
                self.assertIn(self.texts[lang]["qualitySymmetricDetail"], home)
                for key in ("embeddedHigherFigure", "embeddedLowerFigure"):
                    self.assertIn('data-i="'+key+'">'+static.esc(self.texts[lang][key])+'</text>', home)
                    self.assertNotIn("·", self.texts[lang][key])
                self.assertEqual(page.count('id="quality-guide"'), 1)
                self.assertIn('href="rules/index.html"', home)
                self.assertIn('class="home-domain-name" href="./?tab=stats&amp;dom=tetra&amp;geometry=2&amp;weights=1', home)
                self.assertEqual(len(re.findall(r'<th scope="row">\d+</th>', home)), 19)
                self.assertIn('data-domain="tetra" data-degree="12" data-rule="CA-T3-12-123-PI-XG"', home)
                label = self.texts[lang]["dom_tetra"]
                title = f'{label} · {self.texts[lang]["rpDegree"]} 12 · 123 {self.texts[lang]["nodes"]} · lit'
                self.assertIn('title="' + title + '"', home)
                self.assertIn('tab=rule&amp;dom=tetra&amp;n=12&amp;src=lit&amp;geometry=2&amp;weights=1', home)
                self.assertIn('property="og:title"', page)
                self.assertIn('property="og:description"', page)
                self.assertIn('property="og:image" content="https://jukzi.github.io/cubature_atlas/social-preview.png"', page)
                self.assertIn('property="og:url" content="'+atlas.BASE_URL+atlas.LANG_DIRS[lang]+'"', page)
                self.assertIn('name="twitter:card" content="summary_large_image"', page)
                self.assertIn('msvalidate.01', page)

    def test_static_menu_before_javascript(self):
        for lang in atlas.LANGS:
            with self.subTest(lang=lang):
                page = atlas.page_html(self.template, self.data, lang, self.texts)
                header = page.split('<header class="app-header">', 1)[1].split('</header>', 1)[0]
                nav = re.search(r'<nav[^>]*id="workspaces"[^>]*>.*?</nav>', header, re.S).group()
                self.assertIn('aria-label="'+self.texts[lang]["workspaceLabel"]+'"', nav)
                keys = re.findall(r'<button[^>]*data-i="(workspace[^"]+)"[^>]*>(.*?)</button>', nav)
                self.assertEqual(len(keys), 9)
                self.assertEqual([label for key,label in keys], [static.esc(self.texts[lang][key]) for key,label in keys])
                self.assertEqual(nav.count('aria-selected="true"'), 1)
                self.assertRegex(nav, r'id="tab-home"[^>]*aria-selected="true" tabindex="0"')
                self.assertRegex(nav, r'id="tab-rule"[^>]*aria-selected="false" tabindex="-1"')
                self.assertRegex(header, r'id="tabbar"[^>]* hidden>')
                self.assertRegex(header, r'id="quality-filters"[^>]* hidden>')

    def test_external_assets_preserve_cascade_and_script_for_all_languages(self):
        import hashlib
        import tempfile
        from urllib.parse import urlsplit
        template = self.template.replace("/*__NEWTON_COTES__*/null", "{}")
        extracted, assets = atlas.shared_page_assets(template)
        self.assertEqual(set(assets), {"atlas.js", "atlas.css"})
        css = "\n".join(re.findall(r"<style>(.*?)</style>", template, re.S))
        self.assertEqual(assets["atlas.css"].decode(), css.replace("__FONT_DIR__", "../fonts/"))
        original_app = next(m[1] for m in re.finditer(r"<script>(.*?)</script>", template, re.S)
                            if "/*__ATLAS__*/null" in m[1])
        self.assertEqual(assets["atlas.js"].decode(), original_app.replace(
            "var ATLAS=/*__ATLAS__*/null;",
            "var ATLAS=window.__atlasPageData;delete window.__atlasPageData;"))
        self.assertNotIn("/*__ATLAS__*/null", assets["atlas.js"].decode())
        for lang in atlas.LANGS:
            data = self.data | {"lang": lang, "preview": True}
            before = atlas.page_html(template, data, lang, self.texts)
            page = atlas.page_html(extracted, data, lang, self.texts)
            def home(html):
                return re.search(r'<section id="atlas-home"[^>]*>.*?</section>(?=\s*<section id="gebiete")', html, re.S).group()
            self.assertEqual(home(before), home(page))
            head = page.split("</head>", 1)[0]
            self.assertIn("localStorage.getItem('atlasTheme')", head)
            urls = re.findall(r'(?:href|src)="([^"]+assets/atlas\.(?:js|css)\?v=[0-9a-f]+|assets/atlas\.(?:js|css)\?v=[0-9a-f]+)"', page)
            self.assertEqual(len(urls), 2)
            for url in urls:
                parts = urlsplit(url)
                filename = Path(parts.path).name
                self.assertEqual(parts.path, ("" if lang == "en" else "../") + "assets/" + filename)
                self.assertEqual(parts.query, "v=" + hashlib.sha256(assets[filename]).hexdigest()[:32])
            self.assertLess(page.index("window.__atlasPageData="), page.index("assets/atlas.js"))
            inline = re.search(r'window\.__atlasPageData=(.*?);</script>', page, re.S)
            self.assertEqual(json.loads(inline[1]), data)
        if shutil.which("node"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "atlas.js"
                path.write_bytes(assets["atlas.js"])
                subprocess.run(["node", "--check", str(path)], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node.js not installed")
    def test_initial_matrix_matches_interactive_selection(self):
        # Exercise the actual browser selector, not a second JS implementation.
        data = {"template": self.template, "data": self.data,
                "best": {f"{d}:{n}": r for (d, n), r in static.best_table(self.data).items()}}
        script = r"""
const fs=require('fs'),assert=require('assert');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
const html=input.template;
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
eval(read('var GROUPS=', 'var SERCOL='));
const domains=GROUPS.flatMap(g=>g[1]), ATLAS=input.data;
const FORMULA=['gauss','lob','cc','nc'], FORMULA_FILTERS={...ATLAS.formulaFilters},ALL_FAMILY_RULES=new Map(ATLAS.families.map(f=>[f,f.rules]));
const QUALITY_WEIGHTS=[null,'positive','equal','theoretical'],quality={geometry:2,weights:1},ruleCatalog={};
eval(read('function qualityGeometryLimit(', 'function readQuality('));
for (const f of ATLAS.families) {
 if(f.formula)FORMULA_FILTERS[f.formula]=familyFilterSpec(f);
 for(const d of Object.keys(ALL_FAMILY_RULES.get(f)))
  for(const rule of filterFamilyRules(f,d,ALL_FAMILY_RULES.get(f)[d],quality))
    (ruleCatalog[d] ||= []).push({rule,family:f});
}
const famHas=(k,dom)=>{let f=ATLAS.families.find(x=>'f:'+x.id===k);return f&&Object.keys(f.rules).every(x=>x==='interval')&&namedFamilyMatch(f,dom)};
const symN=n=>n<2?2:n%2?n:n+1;
eval(read('function formulaDeg(', 'function hasStored('));
const inRepo=(k,d,n)=>formulaFilterMatch(k,d)&&(ATLAS.stored[k]?.[k==='gauss'?'interval':d]||[]).includes(formulaDeg(k,n));
eval(read('function gaussCount4(', 'function gaussRule('));
const CEIL=Math.ceil,DOM={};
const block=read('var DOM={','/* One selection for the literature count');
for (const d of domains) {
 let start=block.indexOf(' '+d+':{'),p=block.indexOf('gauss:seq(',start),q=block.indexOf('}',p);
 let fn=eval('('+block.slice(p+'gauss:seq('.length,q+1)+')');
 DOM[d]={gauss:Array.from({length:20},(_,i)=>fn(i+1))};
}
eval(read('var HOME_DEGREES=', 'function homeRuleHref('));
const py=input.best;
let mismatches=[];
for(let n=1;n<=19;n++)for(const d of domains){
 let b=homeBestRule(d,n),a=py[d+':'+n];
 if((!a)!==(!b)||a&&['n','deg','id','src'].some(k=>a[k]!==b[k]))mismatches.push([d,n,a,b&&{id:b.id,n:b.n,deg:b.deg,src:b.src}]);
}
console.log('comparisons',domains.length*19,'mismatches',mismatches.length,JSON.stringify(mismatches.slice(0,10)));
assert.equal(mismatches.length,0);
"""
        result = subprocess.run(["node", "-e", script], input=json.dumps(data),
                                text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_social_image_is_shareable_png(self):
        path = ROOT / "site_template" / "static" / "social-preview.png"
        png = path.read_bytes()
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(int.from_bytes(png[16:20], "big"), 1200)
        self.assertEqual(int.from_bytes(png[20:24], "big"), 630)

    @unittest.skipUnless(shutil.which("node"), "Node.js not installed")
    def test_home_matrix_payload_matches_all_quality_filters(self):
        # Positive partial pair with a different high-rule count and total cost.
        records=self.data["families"][0]["rules"]["triangle"]
        for r,lower,shared in [(records[0],4,4),(records[1],5,2)]:
            extra=lower-shared
            r["filter"].update(embedded=True,embeddedWeights=["positive"])
            r["embedding"]={"status":"found","degree":3,"points":lower,"shared":shared,"extra":extra,"evaluations":r["n"]+extra,"certified":True}
        home_data = static.home_matrix_payload(self.data, "en")
        payload = {"template": self.template, "data": self.data, "home": home_data}
        script = r"""
const fs=require('fs'),assert=require('assert');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
const html=input.template;
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
eval(read('var GROUPS=', 'var SERCOL='));
const domains=GROUPS.flatMap(g=>g[1]);
const FORMULA=['gauss','lob','cc','nc'], QUALITY_WEIGHTS=[null,'positive','equal','theoretical'];
const symN=n=>n<2?2:n%2?n:n+1;
eval(read('function formulaDeg(', 'function hasStored('));
eval(read('function gaussCount4(', 'function gaussRule('));
const CEIL=Math.ceil,DOM={};
const block=read('var DOM={','/* One selection for the literature count');
for (const d of domains) {
 let start=block.indexOf(' '+d+':{'),p=block.indexOf('gauss:seq(',start),q=block.indexOf('}',p);
 let fn=eval('('+block.slice(p+'gauss:seq('.length,q+1)+')');
 DOM[d]={gauss:Array.from({length:20},(_,i)=>fn(i+1))};
}
for (let g=0; g<=5; g++) {
  for (let w=0; w<=3; w++) {
    const ATLAS=JSON.parse(JSON.stringify(input.data));
    const FORMULA_FILTERS={...ATLAS.formulaFilters}, ALL_FAMILY_RULES=new Map(ATLAS.families.map(f=>[f,f.rules]));
    let quality={geometry:g,weights:w}, ruleCatalog={}, META_ST='ready';
    eval(read('function qualityGeometryLimit(', 'function readQuality('));
    for (const f of ATLAS.families) {
      if(f.formula)FORMULA_FILTERS[f.formula]=familyFilterSpec(f);
      for(const d of Object.keys(ALL_FAMILY_RULES.get(f)))
        for(const rule of filterFamilyRules(f,d,ALL_FAMILY_RULES.get(f)[d],quality))
          (ruleCatalog[d] ||= []).push({rule,family:f});
    }
    const famHas=(k,dom)=>{let f=ATLAS.families.find(x=>'f:'+x.id===k);return f&&Object.keys(f.rules).every(x=>x==='interval')&&namedFamilyMatch(f,dom)};
    const inRepo=(k,d,n)=>formulaFilterMatch(k,d)&&(ATLAS.stored[k]?.[k==='gauss'?'interval':d]||[]).includes(formulaDeg(k,n));
    eval(read('var HOME_DEGREES=', 'function homeRuleHref('));
    const fullResults={};
    for(let n=1;n<=19;n++)for(const d of domains)fullResults[d+':'+n]=homeBestRule(d,n);
    // Now simulate pre-hydration state using inline homeMatrix + homeRules.
    ATLAS.families=[]; Object.assign(ATLAS, input.home); ruleCatalog={}; META_ST='loading';
    for(let n=1;n<=19;n++)for(const d of domains){
      const a=fullResults[d+':'+n], b=homeBestRule(d,n);
      assert.equal(Boolean(a), Boolean(b), `${g},${w},${d},${n}`);
      if(a)for(const k of (g===3?['n','deg','id','src','lowerCount','evaluations','shared','extra']:['n','deg','id','src']))assert.equal(a[k],b[k],`${g},${w},${d},${n}:${k}`);
    }
  }
}
"""
        result = subprocess.run(["node", "-e", script], input=json.dumps(payload),
                                text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_theme_color_meta_tags_and_sync(self):
        for lang in atlas.LANGS:
            with self.subTest(lang=lang):
                page = atlas.page_html(self.template, self.data, lang, self.texts)
                head = page.split("</head>", 1)[0]
                self.assertIn('<meta name="theme-color" content="#FAF9F6" media="(prefers-color-scheme: light)">', head)
                self.assertIn('<meta name="theme-color" content="#171715" media="(prefers-color-scheme: dark)">', head)
        self.assertIn('<meta name="theme-color" content="#FAF9F6">', atlas.index_page([], "en", self.texts["en"]))
        self.assertIn('<meta name="theme-color" content="#FAF9F6">', atlas.render_404([]))
        if shutil.which("node"):
            script = r"""
const assert=require('assert'),fs=require('fs');
const html=fs.readFileSync(0,'utf8');
const start=html.indexOf('function syncThemeColor('),end=html.indexOf('function updTheme(',start);
const metas=[{content:'#FAF9F6'},{content:'#171715'}];
const document={documentElement:{dataset:{}},querySelectorAll:q=>q==='meta[name="theme-color"]'?metas:[]};
eval(html.slice(start,end));
document.documentElement.dataset.theme='dark';
syncThemeColor();
assert.deepEqual(metas.map(m=>m.content),['#171715','#171715']);
document.documentElement.dataset.theme='light';
syncThemeColor();
assert.deepEqual(metas.map(m=>m.content),['#FAF9F6','#FAF9F6']);
delete document.documentElement.dataset.theme;
syncThemeColor();
assert.deepEqual(metas.map(m=>m.content),['#FAF9F6','#171715']);
"""
            result = subprocess.run(["node", "-e", script], input=self.template,
                                    text=True, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
