"""Language navigation must use real static pages and reset the localized document."""
import json
from html.parser import HTMLParser
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas
import rule_paths


class LanguageLinks(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.links = {}
        self.lang = None
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "html":
            self.lang = attrs.get("lang")
        if tag == "a" and attrs.get("id", "").startswith("l-"):
            self.links[attrs["id"][2:]] = attrs


class LanguageLinkTests(unittest.TestCase):
    def build(self, root, preview):
        """Use the real site builder with a tiny empty rule collection and actual UI translations."""
        def fixture(path, text):
            file = root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf8")

        for file in ("site_template/index.html", "tools/boundary_check.py"):
            fixture(file, (ROOT / file).read_text(encoding="utf8"))
        fixture("content/references.json", "[]")
        fixture("reference_data/literature_counts.json", '{"domains":{}}')
        texts = {lang: json.loads((ROOT / "i18n" / (lang + ".json")).read_text(encoding="utf8"))
                 for lang in build_atlas.LANGS}
        for lang in build_atlas.TRANSLATED:
            for k, v in texts["en"].items():
                texts[lang].setdefault(k, v)
        docs = {lang: "<p>" + lang + "</p>" for lang in build_atlas.LANGS}
        site = root / "site"
        rules = root / "rules"
        # The alias router also resolves relocated paths through rule_paths'
        # repository root. Point it at this empty *canonical* fixture, not the
        # live, growing Atlas tree (the language test needs no actual rules).
        (rules / "literature" / "1d" / "interval").mkdir(parents=True)
        with (patch.multiple(build_atlas, ROOT=str(root), RULES=str(rules), SITE=str(site),
                            _BLOBS_USED=set()), patch.object(rule_paths, "REPO_RULES", rules),
                patch.dict(os.environ, {"ATLAS_CACHE_DIR": str(root / "cache")})):
            self.assertEqual(build_atlas.build_site([], texts, docs, {}, preview=preview), 8)
        return site

    def test_static_language_links_resolve_to_generated_pages_without_javascript(self):
        for preview, prefix in ((False, "/cubature_atlas/"), (True, "/cubature_atlas/pr-preview/pr-412/")):
            with self.subTest(preview=preview), tempfile.TemporaryDirectory() as tmp:
                site = self.build(Path(tmp), preview)
                for lang, langdir in build_atlas.LANG_DIRS.items():
                    page = site / langdir / "index.html"
                    page_text = page.read_text(encoding="utf8")
                    tag = '<meta name="msvalidate.01" content="2EA467556359450A9027549C49FDC57F" />'
                    self.assertEqual(page_text.count(tag), 1)
                    self.assertIn(tag, page_text.split("</head>", 1)[0])
                    parser = LanguageLinks(page_text)
                    self.assertEqual(parser.lang, "zh-Hans" if lang == "zh" else lang)
                    self.assertEqual(set(parser.links), set(build_atlas.LANGS))
                    url = "https://example.test" + prefix + langdir
                    for target, attrs in parser.links.items():
                        self.assertEqual(attrs["hreflang"], target)
                        self.assertEqual(attrs["lang"], "zh-Hans" if target == "zh" else target)
                        self.assertEqual(attrs.get("aria-current"), "page" if target == lang else None)
                        self.assertNotIn("onclick", attrs)
                        destination = urlsplit(urljoin(url, attrs["href"]))
                        self.assertEqual(destination.path, prefix + build_atlas.LANG_DIRS[target])
                        self.assertTrue((site / destination.path[len(prefix):] / "index.html").is_file())
                        self.assertNotIn("noindex", (site / destination.path[len(prefix):] / "index.html").read_text(encoding="utf8")[:500])

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_language_link_reload_keeps_workspace_and_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = self.build(Path(tmp), True)
            # Exercise the actual built JS, using a fresh mocked document per native navigation.
            script = r"""
const fs=require('fs'), assert=require('assert'), path=require('path');
const site=process.argv[1], langs=['en','de','ru','zh'];
const pages=Object.fromEntries(langs.map(l=>[l,fs.readFileSync(path.join(site,l==='en'?'':l,'index.html'),'utf8')]));
// The generated page is immutable during this test. Extract the payload and
// source slices once per language, but parse a fresh ATLAS and evaluate the
// actual code for every simulated reload so no document state is shared.
const atlasJSON=Object.fromEntries(langs.map(l=>[l,pages[l].match(/var ATLAS=(.*?);\nvar MAXN=/s)[1]]));
const textsByLang=Object.fromEntries(langs.map(l=>[l,JSON.parse(atlasJSON[l]).i18n[l]]));
const fragments=Object.fromEntries(langs.map(l=>[l,new Map()]));
const rootOf=(base,l)=>base+(l==='en'?'':l+'/');
const rule='CA-C3-21-99-PI-X', pair=['minimal_fully_symmetric@21','lit@25'];
function load(lang,uri){
  const html=pages[lang], read=(a,b)=>{
    const key=a+'\0'+b, cache=fragments[lang];
    if(!cache.has(key)){
      const start=html.indexOf(a),end=html.indexOf(b,start);
      assert.ok(start>=0&&end>start,'missing source fragment '+a);
      cache.set(key,html.slice(start,end));
    }
    return cache.get(key);
  };
  const ATLAS=JSON.parse(atlasJSON[lang]);
  assert.equal(ATLAS.lang,lang);
  const LANG=ATLAS.lang, LANGS=langs, t=k=>ATLAS.i18n[LANG][k];
  const st={dom:'interval',n:2,src:'gauss',preferredSrc:null,rule:null,hide:{},mode:'abs',fn:'cos',
    size:true,edge:true,sym:false,guides:false,dance:false,persp:false,pack:false,auto:true,equi:true};
  var workspace='rule', dataDomain=null, domainsRendered=null, comparisonPhase4=0;
  const exV={auto:false},DRILL={on:false},D1SRC=['nc','cc','lob'];
  const isF=x=>typeof x==='string'&&x.startsWith('f:'), famOf=x=>x==='f:selected'?{}:null;
  const storedSelection=()=>st.rule===rule?{rule:{deg:21}}:null, MX=()=>100;
  const MAXN=ATLAS.maxn, CEIL=Math.ceil, LCOLS=d=>ATLAS.litcounts[d]||[];
  // Evaluate the real counting bounds, 4D geometry definitions and group list,
  // rather than duplicating a potentially stale subset of the domain catalog.
  eval(read('function binom(', '/* ---------- Gauß-Legendre'));
  eval(read('function diskCircle()', 'function diskLambert('));
  eval(read('function gaussCount4(', 'function gaussRule('));
  eval(read('var ABZ2=', '/* One selection for the literature count'));
  eval(read('var GROUPS=', 'var SERCOL='));
  // The actual builder fixture has no rules. Other workspaces mock availability
  // and selection; use the actual default-source and function selection logic.
  const PIRAW={},LIT=Object.fromEntries(Object.keys(DOM).map(d=>[d,[]])),FAMX=[];
  const famHas=()=>false, ruleAt=()=>false, hasStored=()=>false;
  eval(read('function sourceAvailable(', 'function selectViewSource('));
  eval(read('function FNL(', 'function uOf('));

  const domIcon=()=>({}), domFigure=()=>({}), fsButton=()=>{};
  const elems={},events={},docEvents={};
  function el(tag){
    return {tag,children:[],listeners:{},dataset:{},
      append(...a){for(const c of a){if(c&&typeof c==='object')c.parentNode=this;this.children.push(c)}},
      replaceChildren(){this.children=[]},
      querySelectorAll(tag){return this.children.filter(c=>c.tag===tag)},
      remove(){this.parentNode.children=this.parentNode.children.filter(c=>c!==this)},
      addEventListener(event,fn){this.listeners[event]=fn},setAttribute(){},getAttribute(k){return this[k]}};
  }
  const $=id=>elems[id]||(elems[id]=el());
  const location=new URL(uri);
  let quality={geometry:Number(location.searchParams.get('geometry')??2),weights:Number(location.searchParams.get('weights')??1)};
  const document={baseURI:new URL('.',uri).href,querySelectorAll:()=>[],getElementById:()=>null,
    createElement:tag=>el(tag),createTextNode:x=>String(x),addEventListener:(k,fn)=>docEvents[k]=fn};
  const history={replaceState(s,_,u){this.last=structuredClone(s);location.href=u},pushState(s,_,u){this.last=structuredClone(s);location.href=u}};
  const window={addEventListener:(k,fn)=>events[k]=fn};
  const applyLang=()=>{},refresh=()=>{}, requestAnimationFrame=()=>{},loop=()=>{},setInterval=()=>{};
  var ideasRendered=null,ID_FIG=[];
  const idRun=()=>{};
  const idFigDiskRuns=()=>({nodes:[el('figure')],figs:[{}]}),idFigSphereCoordinates=()=>{},idFigSphereFull=()=>{};
  const idFigInterval=()=>{},idFigTriOctant=()=>{},idFigTriTurn=()=>{},idFigTriRemove=()=>{},idFigTriFills=()=>{},idFigSqRemove=()=>{};
  const showWorkspace=k=>{workspace=k;if(k==='domains')renderDomains();if(k==='ideas'&&st.dom==='disk')renderIdeas()};
  eval(read('function renderDomains(', 'function showWorkspace('));
  eval(read('var ID_SECTIONS=', "window.addEventListener('resize',function(){if(workspace==='ideas'"));
  const rebuildQualityModel=()=>{},renderQualityControls=()=>{};
  const ALL_FAMILY_RULES=new Map(ATLAS.families.map(f=>[f,f.rules]));
  eval(read('function compatibleRuleId(', 'function readQuality('));
  eval(read('var URLROOT=', 'function rebuildQualityModel('));
  eval(read('urlRead();\napplyLang();', '})();\n\n</script>'));
  return {st,links:Object.fromEntries(langs.map(l=>[l,$('#l-'+l)])),get workspace(){return workspace},
    get dataDomain(){return dataDomain},get comparisonPhase4(){return comparisonPhase4},exV,DRILL,location,document,history,
    elems,events,docEvents, navigate, urlState, urlWrite};
}
// Different source languages generate identical destination URLs. Each
// read-only reload still exercises the real code once per destination;
// do not recreate the same immutable observation for every source language.
// The mutable history/link tests continue to use fresh load() instances.
const observedReloads=new Map();
function readOnlyReload(lang,uri){
  const key=lang+'\0'+uri;
  if(!observedReloads.has(key))observedReloads.set(key,load(lang,uri));
  return observedReloads.get(key);
}
const router=fs.readFileSync(path.join(site,'404.html'),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
for(const prefix of ['/cubature_atlas/','/cubature_atlas/pr-preview/pr-412/']){
  const base='https://example.test'+prefix;
  for(const from of langs){
    const fromRoot=rootOf(base,from);
    const q='?dom=cube&src=f%3Aselected&n=21&preferredSrc=f%3Aselected&rule='+rule+'&mode=rel&fn=sin&hide=found,lit&auto=0&persp=1&pack=1&drill=1&exauto=1&geometry=1&weights=3';
    // Starting from a pretty link still runs the existing router to the real page.
    let forwarded=null;
    new Function('location',router)({pathname:new URL(fromRoot+'cube/npi/21/').pathname,
      search:'?tab=domains',hash:'',replace(u){forwarded=new URL(u,base).href}});
    assert.equal(new URL(forwarded).pathname,new URL(fromRoot).pathname);
    const deep=load(from,forwarded);
    assert.equal(deep.workspace,'domains');assert.equal(deep.st.dom,'cube');
    for(const to of langs){
      assert.equal(new URL(deep.links[to].href).pathname,new URL(rootOf(base,to)).pathname);
      assert.equal(new URL(deep.links[to].href).searchParams.get('tab'),'domains');
    }
    const original=load(from,fromRoot+q+'&tab=domains#dom-cube');
    assert.equal(original.workspace,'domains');
    // History must retain the real static page, not synthesize a missing pretty path.
    assert.equal(original.location.pathname,new URL(fromRoot).pathname);
    assert.ok(fs.existsSync(path.join(site,original.location.pathname.slice(prefix.length),'index.html')));
    assert.equal(original.location.searchParams.get('dom'),'cube');
    assert.equal(original.location.searchParams.get('n'),'21');
    assert.equal(original.location.searchParams.get('src'),'f:selected');
    assert.equal(original.location.hash,'#dom-cube');
    assert.equal(deep.location.pathname,new URL(fromRoot).pathname);
    const directReload=readOnlyReload(from,original.location.href);
    assert.equal(directReload.st.rule,rule);
    assert.equal(directReload.st.n,21);
    assert.equal(directReload.workspace,'domains');
    for(const to of langs){
      const target=original.links[to], dest=new URL(target.href);
      assert.equal(dest.pathname,new URL(rootOf(base,to)).pathname);
      assert.ok(fs.existsSync(path.join(site,dest.pathname.slice(prefix.length),'index.html')));
      assert.equal(dest.hash,'#dom-cube');
      assert.equal(dest.searchParams.get('tab'),'domains');
      assert.equal(dest.searchParams.get('src'),'f:selected');
      assert.equal(dest.searchParams.get('geometry'),'1');assert.equal(dest.searchParams.get('weights'),'3');
      const reloaded=readOnlyReload(to,dest.href);
      assert.equal(reloaded.workspace,'domains');
      assert.equal(reloaded.st.dom,'cube');assert.equal(reloaded.st.n,21);
      assert.equal(reloaded.st.src,'f:selected');assert.equal(reloaded.st.rule,rule);
      assert.equal(reloaded.st.preferredSrc,'f:selected');assert.equal(reloaded.st.mode,'rel');
      assert.equal(reloaded.st.fn,'sin');assert.deepStrictEqual(reloaded.st.hide,{found:true,lit:true});
      assert.equal(reloaded.st.auto,false);assert.equal(reloaded.st.persp,true);assert.equal(reloaded.st.pack,true);
      assert.equal(reloaded.exV.auto,true);assert.equal(reloaded.DRILL.on,true);
      const texts=textsByLang[to];
      assert.equal(reloaded.elems['#domains-title'].textContent,texts.domainsH);
      assert.equal(reloaded.elems['#domains-intro'].innerHTML,texts.domainsIntro);
      const cards=reloaded.elems['#domains-cards'].children.flatMap(e=>e.children).filter(x=>x.id);
      const prism=cards.find(x=>x.id==='dom-prism'), cube=cards.find(x=>x.id==='dom-cube');
      assert.ok(prism);assert.ok(cube);
      assert.equal(prism.children[0].children[1],texts.dom_prism);
      assert.equal(cube.children[3].innerHTML,texts.domInfo_cube);
      assert.equal(cube.children[4].children[0].textContent,texts.domGoRule);
      const tesseract=cards.find(x=>x.id==='dom-tesseract'),pentatope=cards.find(x=>x.id==='dom-pentatope');
      assert.ok(tesseract&&pentatope);
      for(const [dom,names] of [['hyperball',{en:'Hyperball',de:'Hyperball',ru:'Гипершар',zh:'超球体'}],['sphere3',{en:'Hypersphere',de:'Hypersphäre',ru:'Гиперсфера',zh:'超球面'}]]){
        const card=cards.find(x=>x.id==='dom-'+dom);assert.ok(card);assert.equal(card.children[0].children[1],names[to]);
        assert.equal(card.children[3].innerHTML,texts['domInfo_'+dom]);
      }
      assert.equal(tesseract.children[3].innerHTML,texts.domInfo_tesseract);
      assert.equal(pentatope.children[3].innerHTML,texts.domInfo_pentatope);
      assert.ok(reloaded.elems['#domains-cards'].children.some(e=>e.textContent===texts.domDim4D));
      // The language links have no preventDefault path, work for modifier and auxiliary clicks,
      // and use the latest state even before the URL timer runs.
      original.st.n=22;original.st.rule=null;
      let prevented=false;
      target.listeners.click({ctrlKey:true,preventDefault(){prevented=true}});
      assert.equal(prevented,false);
      assert.equal(new URL(target.href).searchParams.get('n'),'22');
      original.st.n=21;original.st.rule=rule;
      target.listeners.auxclick({button:1,preventDefault(){prevented=true}});
      assert.equal(prevented,false);
      assert.equal(new URL(target.href).searchParams.get('rule'),rule);
      original.docEvents.click({target:{closest:()=>target},button:0,preventDefault(){prevented=true}});
      assert.equal(prevented,false);
      assert.equal(new URL(target.href).pathname,new URL(rootOf(base,to)).pathname);
    }
    for(const [tab,extra] of [
      ['rule',''],['data','&dataDom=sphere'],['comparison','&compare='+pair.map(encodeURIComponent).join('&compare=')+'&sharedDegree=0'],
      ['examples',''],['help',''],['stats',''],['sym',''],['ideas','']
    ]){
      const state=load(from,fromRoot+q+'&tab='+tab+extra);
      for(const to of langs){
        const address=new URL(state.links[to].href);
        assert.equal(address.pathname,new URL(rootOf(base,to)).pathname);
        const reloaded=readOnlyReload(to,address.href);
        assert.equal(reloaded.workspace,tab);
        assert.equal(reloaded.st.rule,rule);
        if(tab==='comparison'){assert.deepStrictEqual(reloaded.st.pair,pair);assert.equal(reloaded.st.sharedDegree,false)}
        if(tab==='data')assert.equal(reloaded.dataDomain,'sphere');
      }
    }
    // 4D pretty links also resolve into the language root and preserve domain,
    // rule family, degree, example function and the selected workspace on reload.
    for(const dom of ['tesseract','pentatope']){
      let forwarded4=null;
      new Function('location',router)({pathname:new URL(fromRoot+dom+'/npi/7/').pathname,
        search:'?tab=examples&fn=poly4&auto4=1&angle4=90',hash:'',replace(u){forwarded4=new URL(u,base).href}});
      const state4=load(from,forwarded4);
      assert.equal(state4.st.dom,dom);assert.equal(state4.st.n,7);
      assert.equal(state4.st.src,'found');assert.equal(state4.st.fn,'poly4');assert.equal(state4.st.phase4,Math.PI/2);assert.equal(state4.st.auto4,undefined);
      for(const to of langs){
        const address=new URL(state4.links[to].href);
        assert.equal(address.pathname,new URL(rootOf(base,to)).pathname);
        const reloaded=readOnlyReload(to,address.href);
        assert.equal(reloaded.workspace,'examples');
        assert.equal(reloaded.st.dom,dom);assert.equal(reloaded.st.n,7);
        assert.equal(reloaded.st.src,'found');assert.equal(reloaded.st.fn,'poly4');assert.equal(reloaded.st.phase4,Math.PI/2);assert.equal(reloaded.st.auto4,undefined);
      }
    }
    // Manual 4D comparison rotation survives language navigation independently of A/C.
    const manual=load(from,fromRoot+'?dom=tesseract&tab=comparison&angle4=30&cmpAngle4=-120');
    assert.ok(Math.abs(manual.st.phase4-Math.PI/6)<1e-12);
    assert.ok(Math.abs(manual.comparisonPhase4+2*Math.PI/3)<1e-12);
    for(const to of langs){
      const reloaded=readOnlyReload(to,manual.links[to].href);
      assert.ok(Math.abs(reloaded.st.phase4-Math.PI/6)<1e-12);
      assert.ok(Math.abs(reloaded.comparisonPhase4+2*Math.PI/3)<1e-12);
    }
    const legacy4=load(from,fromRoot+'?dom=tesseract&tab=examples&auto4=1');
    assert.strictEqual(legacy4.st.phase4,0);
    assert.strictEqual(legacy4.st.auto4,undefined);
    // Native language navigation preserves Disk construction anchors and
    // renders all three start strategies in the destination language.
    for(const anchor of ['#idea-disk3','#idea-disk4']){
      const diskIdeas=load(from,fromRoot+'?dom=disk&tab=ideas'+anchor);
      assert.equal(diskIdeas.workspace,'ideas');assert.equal(diskIdeas.st.dom,'disk');
      for(const to of langs){
        const address=new URL(diskIdeas.links[to].href);
        assert.equal(address.hash,anchor);
        assert.equal(address.searchParams.get('tab'),'ideas');
        const reloaded=readOnlyReload(to,address.href);
        assert.equal(reloaded.workspace,'ideas');assert.equal(reloaded.st.dom,'disk');
        const texts=textsByLang[to];
        const groups=reloaded.elems['#ideas-toc'].children[0].children;
        assert.equal(groups[1].children[0].textContent,texts.ideaMain2);
        assert.deepStrictEqual(groups[1].children[1].children.map(a=>a.href),['#idea-disk2','#idea-disk3']);
        assert.equal(groups.length,3);
        assert.equal(groups[2].children[0].textContent,texts.ideaMain4);
        assert.deepStrictEqual(groups[2].children[1].children.map(a=>a.href),['#idea-disk4']);
        assert.equal(texts.idea_disk4_h,texts.idea_tri6_h);
        const cards=reloaded.elems['#ideas-cards'].children;
        for(const [i,key] of ['disk2','disk3','disk4'].entries()){
          assert.equal(cards[i+1].id,'idea-'+key);
          assert.equal(cards[i+1].children[1].innerHTML,texts['idea_'+key]);
        }
      }
    }
    const changing=load(from,fromRoot+q+'&tab=domains');
    const earlier=changing.history.last;
    changing.navigate(()=>{changing.st.n=24;changing.st.rule=null;});
    assert.equal(new URL(changing.links.en.href).searchParams.get('n'),'24');
    assert.equal(changing.location.pathname,new URL(fromRoot).pathname);
    assert.equal(changing.location.searchParams.get('n'),'24');
    assert.equal(load(from,changing.location.href).st.n,24);
    changing.events.popstate({state:earlier});
    assert.equal(new URL(changing.links.en.href).searchParams.get('n'),'21');
    assert.equal(new URL(changing.links.en.href).searchParams.get('rule'),rule);
    const defaults=load(from,fromRoot+'?tab=domains');
    assert.equal(defaults.st.preferredSrc,null);
    assert.equal(load('en',defaults.links.en.href).st.preferredSrc,null);
  }
}
"""
            subprocess.run(["node", "-e", script, str(site)], check=True)


if __name__ == "__main__":
    unittest.main()
