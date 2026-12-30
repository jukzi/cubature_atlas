"""Data-driven quality filters, including the actual rule payload predicates."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas as atlas


class QualityFilters(unittest.TestCase):
    def test_rule_properties(self):
        def props(domain, quality, symmetry, points, weights, bc=False):
            return atlas.rule_filter_properties(dict(domain=domain, _q=quality, symmetry=symmetry,
                                                     nodes=points, weights=weights, _bc=bc))
        self.assertEqual(props("square", "PO", "full", [[1.1, 0]], [4])["geometry"], 0)
        self.assertEqual(props("square", "NI", "full", [[0, 0]], [-1])["weights"], [])
        self.assertEqual(props("square", "PI", "full", [[0, 0]], [4]),
                         {"geometry": 2, "weights": ["positive", "equal", "theoretical"]})
        self.assertEqual(props("square", "PI", "full", [[1, 1], [-1, -1]], [2, 2], True)["geometry"], 5)
        self.assertEqual(props("disk", "PI", "d2", [[.5, 0], [-.5, 0]], [1, 1])["geometry"], 2)
        self.assertEqual(props("disk", "PI", "c2", [[.5, 0], [-.5, 0]], [1, 1])["geometry"], 1)
        self.assertEqual(props("sphere", "PI", "full", [[0, 0, 1], [0, 0, -1]], [2, 2])["weights"],
                         ["positive", "equal", "theoretical"])
        theory = props("interval", "PI", "full", [[0], [.6]], [1, .8])
        self.assertEqual(props("interval", "PI", "full", [[-1], [1]], [1, 1])["geometry"], 5)
        self.assertEqual(props("interval", "NI", "full", [[-1], [1]], [-1, -1])["geometry"], 2)
        self.assertIn("theoretical", theory["weights"])
        self.assertNotIn("equal", theory["weights"])

    def test_old_and_new_lazy_rule_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "CA-D2-01-1-PI-test.json"
            full = dict(id=p.stem, family="test", degree=1, points=1, domain="disk",
                        dimension=2, quality="PI", symmetry="full", nodes=[[0, 0, 3.141592653589793]])
            p.write_text(json.dumps(full))
            metadata = {k: v for k, v in full.items() if k not in ("nodes", "weights")}
            old = atlas.LazyRule(dict(metadata, _path=str(p)))
            path = Path(tmp) / "rules-meta.json"
            with patch.object(atlas, "rule_meta_path", return_value=str(path)):
                atlas.save_rule_meta_cache({"old": metadata}, {0: "old"}, [(old, [])], [])
                saved = json.loads(path.read_text())["old"]
            self.assertNotIn("nodes", old)
            self.assertNotIn("weights", old)
            self.assertEqual(saved["_filter_base_v3"]["geometry"], 2)
            cached = atlas.LazyRule(dict(saved, _path=str(p)))
            p.unlink()  # a warm filter must not need to reopen the rule data
            self.assertEqual(atlas.rule_filter_properties(cached),
                             {"geometry": 2, "weights": ["positive", "equal", "theoretical"]})
            cached["_bc"] = True
            self.assertEqual(atlas.rule_filter_properties(cached)["geometry"], 5)

    def test_embedded_is_independent_and_requires_shared_proof(self):
        from verify_embedding import certify
        from rule_io import unpack_rule
        raw = {"id":"CA-C1-03-3-PI-test","domain":"interval","degree":3,"points":3,
               "quality":"PI","dimension":1,"symmetry":"full",
               "nodes":[[-1,1/3],[0,4/3],[1,1/3]],
               "embedding":{"degree":1,"points":1,"status":"found","quality":"PI","weights":[[1,2.0]]}}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"rule.json"
            path.write_text(json.dumps(raw))
            r=unpack_rule(raw) | {"_path":str(path)}
            self.assertFalse(atlas.rule_filter_properties(r).get("embedded"))
            cert=certify(path,joint=True)
            self.assertEqual(cert["status"],"proven")
            raw["embedding"]["certificate"]=cert
            path.write_text(json.dumps(raw))
            r=unpack_rule(raw) | {"_path":str(path)}
            spec=atlas.rule_filter_properties(r)
            self.assertTrue(spec["embedded"])
            self.assertEqual(spec["geometry"],5)
            self.assertEqual(spec["embeddedWeights"],["positive"])
            raw["embedding"]["weights"][0][1]=1.9
            path.write_text(json.dumps(raw))
            self.assertFalse(atlas.rule_filter_properties(unpack_rule(raw) | {"_path":str(path)}).get("embedded"))

    def test_site_metadata_reuses_certificate_once_and_is_not_persistent(self):
        from verify_embedding import certify, valid_certificate
        from rule_io import unpack_rule
        raw = {"id":"CA-C1-03-3-PI-test","domain":"interval","degree":3,"points":3,
               "family":"test","quality":"PI","dimension":1,"symmetry":"full",
               "nodes":[[-1,1/3],[0,4/3],[1,1/3]],
               "embedding":{"degree":1,"points":1,"status":"found","quality":"PI","weights":[[1,2.0]]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rule.json"
            path.write_text(json.dumps(raw))
            raw["embedding"]["certificate"] = certify(path, joint=True)
            path.write_text(json.dumps(raw))
            r = unpack_rule(raw) | {"_path": str(path), "_bc": True}
            family = {"id":"newton_cotes","rules":[r]}
            expected_summary = atlas.embedding_summary(r)
            expected_filter = atlas.rule_filter_properties(r, family)
            self.assertTrue(expected_summary["certified"])
            self.assertTrue(expected_filter["embedded"])
            with patch("verify_embedding.valid_certificate", wraps=valid_certificate) as verify:
                metadata = atlas._SiteRuleMetadata()
                for lang in atlas.LANGS:
                    summary = metadata.embedding(r)
                    properties = metadata.filters(r, family)
                    self.assertEqual(summary, expected_summary)
                    self.assertEqual(properties, expected_filter)
                    self.assertEqual(atlas.stored_formula_embedding([family], _metadata=metadata)["nc"]["3"],
                                     expected_summary)
                    summary["certified"] = False
                    properties["weights"].clear()
                    properties["embeddedWeights"].clear()
                verify.assert_called_once()
                # New site invocation, and direct callers, recheck raw decimal
                # binding rather than trusting the prior build's certificate.
                raw["embedding"]["weights"][0][1] = 1.9
                path.write_text(json.dumps(raw))
                fresh = atlas._SiteRuleMetadata()
                self.assertFalse(fresh.embedding(r)["certified"])
                self.assertFalse(fresh.filters(r, family)["embedded"])
                self.assertFalse(atlas.embedding_summary(r)["certified"])
                self.assertFalse(atlas.rule_filter_properties(r, family)["embedded"])
                self.assertEqual(verify.call_count, 4)

            # Exercise the actual payload and directory renderers for every
            # language, including the full-point payload's extra embedding
            # fields (those must not leak into a later light payload).
            raw["embedding"]["weights"][0][1] = 2.0
            path.write_text(json.dumps(raw))
            r.update(_q="PI", _rec=None)
            family.update(role="literature", tag="test", name={"en":"Test"},
                          short={"en":"Test"}, description={"en":"Test"})
            texts = {lang: atlas.load_json(str(ROOT/"i18n"/(lang+".json")))
                     for lang in atlas.LANGS}
            metadata = atlas._SiteRuleMetadata()
            with patch.object(atlas, "stored_legendre", return_value={}), \
                    patch("efficiency_reference.build_tables", return_value={}):
                for lang in atlas.LANGS:
                    for include_pts in (True, False):
                        args = ([family], texts, {}, {}, lang)
                        expected = atlas.payload(*args, include_pts=include_pts)
                        actual = atlas.payload(*args, include_pts=include_pts, _metadata=metadata)
                        self.assertEqual(expected, actual)
                    self.assertEqual(atlas.index_page([family], lang, texts[lang]),
                                     atlas.index_page([family], lang, texts[lang], _metadata=metadata))

    def test_interpolation_is_declared_not_inferred_from_metrics(self):
        r=dict(domain="square", _q="PI", symmetry="none", nodes=[[0,0]], weights=[4],
               interpolation={"degree":0,"condition":1.0})
        self.assertTrue(atlas.valid_interpolation(r["interpolation"]))
        self.assertFalse(atlas.valid_interpolation({"degree": 2}))
        self.assertFalse(atlas.valid_interpolation({"degree":2,"condition":float("inf")}))
        self.assertEqual(atlas.rule_filter_properties(r)["geometry"],1)
        self.assertEqual(atlas.rule_filter_properties(r,{"filter":{"geometry":4}})["geometry"],4)
        r["_path"]="rules/literature/2d/square/interpolation/example_2026/r.json"
        self.assertEqual(atlas.rule_filter_properties(r)["geometry"],4)
        self.assertEqual(atlas.stored_formula_interpolation([
            {"id":"gauss_legendre","rules":[{"degree":1,"domain":"interval","interpolation":r["interpolation"]}]}
        ])["gauss"],{"1":r["interpolation"]})

    def test_interpolation_tree_and_destination(self):
        import rule_paths
        with tempfile.TemporaryDirectory() as tmp:
            rules=Path(tmp)/"rules"
            (rules/"literature/1d/interval").mkdir(parents=True)
            folder=rules/"literature/3d/tetra/interpolation/example_2026"
            folder.mkdir(parents=True)
            (folder/"family.json").write_text(json.dumps({"id":"example_2026"}))
            rule=dict(id="CA-T3-02-4-PI-EX",family="example_2026",domain="tetra")
            self.assertIn(("example_2026","tetra",folder),list(rule_paths.literature_folders(rules)))
            self.assertEqual(rule_paths.path_identity(str((folder/(rule["id"]+".json")).relative_to(rules.parent))),
                             ("example_2026","tetra",rule["id"]+".json"))
            self.assertEqual(rule_paths.rule_destination(rules,rule),folder)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_comparison_interpolation_metrics(self):
        html=(ROOT/"site_template/index.html").read_text()
        start=html.index("function comparisonNumbers(")
        end=html.index("function comparisonDelta(",start)
        script=html[start:end]+("""
const assert=require('assert');
const DOM={interval:{vol:2}},lastCol=p=>p.at(-1),edgeDist=(dom,p)=>1-Math.abs(p[0]);
const a=comparisonNumbers('interval',{n:2,interpolation:{degree:1,condition:1.75}});
assert.strictEqual(a.interpolationDegree,1);
assert.strictEqual(a.interpolationCondition,1.75);
const b=comparisonNumbers('interval',{n:2,pts:[[-.5,1],[.5,1]],interpolation:{degree:1,condition:1.75}});
assert.strictEqual(b.interpolationCondition,1.75);
assert.strictEqual(comparisonNumbers('interval',{n:2}).interpolationDegree,undefined);
""")
        subprocess.run(["node","-e",script],cwd=ROOT,check=True)
        self.assertIn("numeric('cmpInterpolationDegree','interpolationDegree','',false,1)",html)
        self.assertIn("numeric('cmpInterpolationCondition','interpolationCondition','',false,-1)",html)

    def test_formula_metadata_and_family_validation(self):
        fams = atlas.load_families()
        configs = atlas.formula_filter_properties(fams)
        self.assertEqual(configs["gauss"]["geometry"], 2)
        self.assertEqual(configs["gauss"]["productGeometry"]["default"], 1)
        self.assertEqual(configs["gauss"]["productGeometry"]["cube"], 2)
        self.assertEqual(configs["nc"]["weights"], [])
        self.assertFalse(atlas.valid_family_filter({"geometry": 6, "weights": []}))
        self.assertFalse(atlas.valid_family_filter({"geometry": 2, "weights": ["equal"]}))
        self.assertTrue(all(atlas.valid_family_filter(f["filter"]) for f in fams if "filter" in f))

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_frontend_predicates_and_model(self):
        script = r"""
const assert=require('assert'), fs=require('fs'), html=fs.readFileSync('site_template/index.html','utf8');
const read=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const a=(geometry,weights)=>({geometry,weights});
const r=(id,deg,n,geom,weights,q='PI')=>({id,deg,n,q,sym:['full',8,'D4'],filter:a(geom,weights),pts:[[0,0,1]]});
const inside=r('inside',1,1,1,['positive']),sym=r('sym',3,4,2,['positive']),
      boundary=r('boundary',3,8,5,['positive']),neg=r('neg',2,3,1,[],'NI'),
      eq=r('eq',5,9,2,['positive','equal']),theory=r('theory',5,10,2,['positive','theoretical']),
      outside=r('out',3,2,0,['positive'],'PO');
const own=(id,filter,rs,role='own')=>({id,tag:id,short:{en:id},role,filter,rules:{square:rs}});
const ATLAS={maxn:12,refs:[],formulaFilters:{gauss:{geometry:2,weights:['positive'],productGeometry:{default:1,square:2}}},families:[own('pi',a(1,['positive']),[inside],'pi'),
  own('po',a(0,['positive']),[outside],'po'),own('sym',a(2,['positive']),[sym]),
  own('boundary',a(5,['positive']),[boundary]),own('eq',a(1,['positive','equal']),[eq]),
  own('theory',a(1,['positive','theoretical']),[theory]),
  own('lit',null,[inside,sym,boundary,neg,eq,theory,outside],'literature')]};
const location={search:''}; let MAXN=ATLAS.maxn,PIRAW={},PORAW={},DATA={},CERT={},LIT={},OUT={},OUTR={},OUTC={},FAMX=[],ATLAS_SRCN={},ATLAS_SRCREF={},VIEWC={};
eval(read('var QUALITY_LABELS=', 'var PTS_BASE='));
assert.deepStrictEqual(quality,{geometry:2,weights:1});
assert(formulaFilterMatch('gauss','square'));assert(!formulaFilterMatch('gauss','triangle'));
assert.deepStrictEqual(ATLAS.families[0].rules,{});
assert.deepStrictEqual(ATLAS.families.at(-1).rules.square.map(r=>r.id),['sym','boundary','eq','theory']);
assert(!ATLAS.families[4].rules.square,'equal family does not promise symmetry');
assert(qualityMatches(boundary.filter,quality));
assert(!qualityMatches(neg.filter,quality));
quality={geometry:0,weights:0};applyQualityData();
assert.strictEqual(ATLAS.families.at(-1).rules.square.length,7);
assert.strictEqual(ATLAS.families[1].rules.square.length,1);
quality={geometry:1,weights:1};applyQualityData();
assert(!ATLAS.families[1].rules.square);
assert(ATLAS.families[4].rules.square);
assert.deepStrictEqual(ATLAS.families.at(-1).rules.square.map(r=>r.id),['inside','sym','boundary','eq','theory']);
quality={geometry:1,weights:2};applyQualityData();
assert.deepStrictEqual(ATLAS.families.at(-1).rules.square.map(r=>r.id),['eq']);
quality={geometry:1,weights:3};applyQualityData();
assert.deepStrictEqual(ATLAS.families.at(-1).rules.square.map(r=>r.id),['theory']);
quality={geometry:5,weights:1};applyQualityData();
assert.deepStrictEqual(ATLAS.families.at(-1).rules.square.map(r=>r.id),['boundary']);
assert(ATLAS.families[3].rules.square);
assert.strictEqual(ALL_FAMILY_RULES.get(ATLAS.families.at(-1)).square.length,7);
assert.deepStrictEqual(readQuality(new URLSearchParams('geometry=3&weights=1')),{geometry:5,weights:1});
assert.deepStrictEqual(readQuality(new URLSearchParams('geometry=3&weights=1&qualityVersion=2')),{geometry:4,weights:1});
assert.deepStrictEqual(readQuality(new URLSearchParams('geometry=4&weights=1&qualityVersion=2')),{geometry:5,weights:1});
assert.deepStrictEqual(readQuality(new URLSearchParams('geometry=3&weights=1&qualityVersion=3')),{geometry:3,weights:1});
// Embedded is an independent property rather than a symmetry requirement.
inside.filter.embedded=true;inside.filter.embeddedWeights=['positive'];
quality={geometry:3,weights:1};applyQualityData();
assert.deepStrictEqual(ATLAS.families[0].rules.square.map(r=>r.id),['inside']);
assert.deepStrictEqual(ATLAS.families.at(-1).rules.square.map(r=>r.id),['inside']);
assert(!formulaFilterMatch('gauss','square'));
assert(!qualityMatches(inside.filter,{geometry:3,weights:2}));
assert(!qualityMatches(boundary.filter,quality));
assert.deepStrictEqual(readQuality(new URLSearchParams('geometry=0&weights=3')),{geometry:0,weights:3});
quality={geometry:0,weights:0};applyQualityData();
assert.deepStrictEqual(readQuality(new URLSearchParams('dom=square&rule=out')),{geometry:0,weights:1});
assert.deepStrictEqual(readQuality(new URLSearchParams('dom=square&rule=neg')),{geometry:1,weights:0});
assert.deepStrictEqual(readQuality(new URLSearchParams('dom=triangle&src=gauss')),{geometry:1,weights:1});
"""
        subprocess.run(["node", "-e", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
