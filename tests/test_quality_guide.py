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
        self.assertLess(toolbar.index('href="#quality-guide"'),toolbar.index('id="quality-geometry"'))
        help_page=page.split('id="doku"',1)[1].split('</main>',1)[0]
        self.assertIn('data-workspace="help"',page)
        self.assertIn('id="quality-guide"',help_page)
        guide=help_page.split('id="quality-guide"',1)[1].split('</section>',1)[0]
        figures=[ET.fromstring(s) for s in re.findall(r'<svg class="qg-figure".*?</svg>',guide,re.S)]
        self.assertEqual(len(figures),8)
        def nodes(fig):return [n for n in fig.findall('circle') if 'qg-node' in n.get('class','').split()]
        def elements(fig,cls):return [n for n in fig.iter() if cls in n.get('class','').split()]
        ids=['CA-T2-06-10-PO-MPC','CA-T2-06-11-PI-MPC','CA-T2-04-6-PI-MSYM','CA-T2-03-10-PI-SBP','CA-T2-03-4-NI-DU','CA-C2-05-7-PI-MPC','CA-T2-03-6-PI-EQW','CA-T2-03-6-PI-TW']
        self.assertEqual([f.get('data-rule') for f in figures],ids)
        self.assertEqual([len(nodes(f)) for f in figures],[10,11,6,10,4,7,6,6])
        self.assertEqual(len(elements(figures[0],'qg-out-ring')),3)
        self.assertEqual(len(elements(figures[2],'qg-mirror')),3)
        self.assertEqual(len(elements(figures[3],'qg-edge-ring')),9)
        self.assertEqual([n.get('class') for n in nodes(figures[4])].count('qg-node qg-neg'),1)
        self.assertEqual(len({n.get('r') for n in nodes(figures[6])}),1)
        self.assertGreater(len({n.get('r') for n in nodes(figures[7])}),1)
        self.assertEqual(len(elements(figures[7],'qg-density')),4)
        for id in ids:
            self.assertRegex(guide,rf'href="https://github\.com/jukzi/cubature_atlas/blob/[0-9a-f]{{40}}/rules/[^\"]+/{id}\.json"')

    def test_short_labels_and_translated_hover_guide(self):
        en=json.loads((ROOT/'i18n'/'en.json').read_text(encoding='utf8'))
        self.assertEqual((en['qualityOuter'],en['qualityInner'],en['qualityNegative']),('Outside','Inside','Negative'))
        keys=['quality'+name+'Detail' for name in ('Outer','Inner','Symmetric','Interpolation','Boundary','Negative','Positive','Equal','Theoretical')]
        keys+=['qualityGuideTitle','qualityGuideIntro','qualityGuideFamily','qualityGuideLegend','qualityGuidePos','qualityGuideNeg','qualityGuideOut','qualityGuideSize']
        for lang in ('de','ru','zh'):
            tr=json.loads((ROOT/'i18n'/f'{lang}.json').read_text(encoding='utf8'))
            for k in keys:
                self.assertTrue(tr[k],(lang,k))
                self.assertEqual(tr['_source'][k],hashlib.sha256(json.dumps(en[k],ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16])
        page=(ROOT/'site_template'/'index.html').read_text(encoding='utf8')
        self.assertIn("b.title=t(label+'Detail')",page)
        self.assertIn("b.setAttribute('aria-description',b.title)",page)


if __name__ == '__main__':
    unittest.main()
