"""The filter guide documents real example rules, with the same labels as the toolbar."""
import hashlib
import json
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


class QualityGuide(unittest.TestCase):
    def test_examples_are_actual_rule_diagrams(self):
        page=(ROOT/'site_template'/'index.html').read_text(encoding='utf8')
        toolbar=page.split('id="quality-filters"',1)[1].split('</header>',1)[0]
        self.assertLess(toolbar.index('id="quality-geometry"'),toolbar.index('href="#quality-guide"'))
        self.assertLess(toolbar.index('href="#quality-guide"'),toolbar.index('id="quality-weights"'))
        help_page=page.split('id="doku"',1)[1].split('</main>',1)[0]
        self.assertIn('data-workspace="help"',page)
        home=page.split('id="atlas-home"',1)[1].split('id="gebiete"',1)[0]
        self.assertNotIn('id="quality-guide"',help_page)
        self.assertEqual(page.count('id="quality-guide"'),1)
        self.assertLess(home.index('id="home-matrix-caption"'),home.index('id="quality-guide"'))
        guide=home.split('id="quality-guide"',1)[1].split('</section>',1)[0]
        self.assertIn("var panel=target.closest('[data-workspace]');",page)
        self.assertIn("if(panel)showWorkspace(panel.dataset.workspace);",page)
        figures=[ET.fromstring(s) for s in re.findall(r'<svg class="qg-figure".*?</svg>',guide,re.S)]
        self.assertEqual(len(figures),10)
        def nodes(fig):return [n for n in fig.findall('circle') if 'qg-node' in n.get('class','').split()]
        def elements(fig,cls):return [n for n in fig.iter() if cls in n.get('class','').split()]
        ids=['CA-T2-06-10-PO-MPC','CA-T2-06-11-PI-MPC','CA-T2-04-6-PI-MSYM','CA-C1-05-5-PI-NC','CA-C1-07-4-PI-GL','CA-T2-03-10-PI-SBP','CA-T2-03-4-NI-DU','CA-C2-05-7-PI-MPC','CA-T2-03-6-PI-EQW','CA-T2-03-6-PI-TW']
        self.assertEqual([f.get('data-rule') for f in figures],ids)
        self.assertEqual([len(nodes(f)) for f in figures],[10,11,6,8,4,10,4,7,6,6])
        self.assertEqual(len(elements(figures[0],'qg-out-ring')),3)
        self.assertEqual(len(elements(figures[2],'qg-mirror')),3)
        self.assertEqual(len(elements(figures[5],'qg-edge-ring')),9)
        self.assertEqual([n.get('class') for n in nodes(figures[6])].count('qg-node qg-neg'),1)
        self.assertEqual(len({n.get('r') for n in nodes(figures[8])}),1)
        self.assertGreater(len({n.get('r') for n in nodes(figures[9])}),1)
        self.assertEqual(len(elements(figures[9],'qg-density')),4)
        # Boole and Simpson share a proper subset of the high-rule nodes.
        high=nodes(figures[3])[:5]
        low=nodes(figures[3])[5:]
        self.assertEqual({n.get('cx') for n in low},{n.get('cx') for n in high[::2]})
        self.assertIn('p = 3/5 · N = 3/5',guide)
        # The cubic is evaluated at the real four-point Gauss-Legendre nodes.
        interp=figures[4]
        samples=elements(interp,'qg-sample')
        self.assertEqual(len(samples),4)
        self.assertEqual(len(elements(interp,'qg-interpolation-guide')),4)
        for node,sample in zip(nodes(interp),samples):
            self.assertEqual(node.get('cx'),sample.get('cx'))
            self.assertEqual(node.get('cy'),'140')
            x=(float(sample.get('cx'))-120)/96
            self.assertAlmostEqual(float(sample.get('cy')),140-90*(x**3-.65*x+.75),places=2)
        self.assertEqual(elements(interp,'qg-interpolant')[0].get('d'),'M24 104 C88 -37 152 182 216 41')
        self.assertIn('p = 7 · N = 4 · k = 3',guide)
        for id in ids:
            self.assertRegex(guide,rf'href="https://github\.com/jukzi/cubature_atlas/blob/[0-9a-f]{{40}}/rules/[^\"]+/{id}\.json"')

    def test_degree_and_node_notation(self):
        page=(ROOT/'site_template'/'index.html').read_text(encoding='utf8')
        self.assertIn("HSYM={n:'p'",page)
        self.assertIn("N_G = Z = L = ⌈(p+1)/2⌉",page)
        self.assertIn("π/(p+2)",page)
        self.assertIn("nn='p = '",page)
        # Old URL and payload fields are deliberately unchanged.
        self.assertIn("q.get('n')",page)
        self.assertIn("'n='+st.n",page)
        for lang in ('en','de','ru','zh'):
            tr=json.loads((ROOT/'i18n'/f'{lang}.json').read_text(encoding='utf8'))
            self.assertTrue(tr['degree'].endswith(' p'))
            self.assertIn('p=5',tr['embeddedHigherFigure'])
            self.assertIn('p=3',tr['embeddedLowerFigure'])
            self.assertIn('p = {n}',tr['edgeDistTip'])
            self.assertIn('12 n<sub>side</sub>',tr['idea_sphere3'])

    def test_short_labels_and_translated_hover_guide(self):
        en=json.loads((ROOT/'i18n'/'en.json').read_text(encoding='utf8'))
        self.assertEqual((en['qualityOuter'],en['qualityInner'],en['qualityNegative']),('Any','Inside','All'))
        keys=['quality'+name+'Detail' for name in ('Outer','Inner','Symmetric','Embedded','Interpolation','Boundary','Negative','Positive','Equal','Theoretical')]
        keys+=['qualityGuideTitle','qualityGuideIntro','qualityGuideFamily','qualityGuideLegend','qualityGuidePos','qualityGuideNeg','qualityGuideOut','qualityGuideSize']
        for lang in ('de','ru','zh'):
            tr=json.loads((ROOT/'i18n'/f'{lang}.json').read_text(encoding='utf8'))
            expected={'de':('Beliebig','Alle'),'ru':('Любые','Все'),'zh':('不限','全部')}[lang]
            self.assertEqual((tr['qualityOuter'],tr['qualityNegative']),expected)
            for k in keys+['qualityOuter','qualityNegative']:
                self.assertTrue(tr[k],(lang,k))
                self.assertEqual(tr['_source'][k],hashlib.sha256(json.dumps(en[k],ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16])
        page=(ROOT/'site_template'/'index.html').read_text(encoding='utf8')
        self.assertIn("b.title=t(label+'Detail')",page)
        self.assertIn("b.setAttribute('aria-description',b.title)",page)


if __name__ == '__main__':
    unittest.main()
