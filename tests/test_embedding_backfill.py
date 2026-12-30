"""Consolidate/apply portable metadata without changing exact rule/proof data."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import embedding_backfill as backfill
from rule_io import content_sha
from embedding import replace_embedding

RULE = 'rules/atlas/asym/PI/interval/CA-C1-03-3-PI-MPC.json'
RAW = '''{
 "id": "CA-C1-03-3-PI-MPC", "family": "minimal_pointcount_for_degree_n_PI",
 "domain": "interval", "dimension": 1, "degree": 3, "points": 3,
 "quality": "PI", "origin": "found", "status": "proven",
 "nodes": [[-1.000000000000000,0.33333333333333333],[0.0,1.33333333333333333],[1.0,0.33333333333333333]],
 "other": {"literal": 3.000000000000000001}
}
'''
LOWER = dict(status='found',degree=1,points=1,weights=[[1,2.0]],quality='PI')


class BackfillTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root/RULE
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(RAW.encode())
        self.proof = dict(id='CA-C1-03-3-PI-MPC',sha=content_sha(RAW),ok_stored=True,ok_exist=True)
        self.proof_bytes = json.dumps(self.proof).encode()
        self.path.with_suffix('.proof').write_bytes(self.proof_bytes)
        self.report = self.root/'inputs.jsonl'
        self.known = self.root/'known.jsonl.gz'

    def tearDown(self):
        self.temp.cleanup()

    def row(self,info,**extra):
        return dict(path=RULE,core_sha=content_sha(RAW),domain='interval',embedding=info,**extra)

    def pack(self,rows):
        self.report.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf8')
        return backfill.pack(self.root,[self.report],self.known)

    def git(self,*args):
        return subprocess.check_output(['git',*args],cwd=self.root,stderr=subprocess.STDOUT)

    def test_exact_bytes_and_idempotent_apply(self):
        self.pack([self.row(dict(status='unavailable',degree=1,reason='transient local log')),
                   self.row(LOWER,seconds=400)])
        item, = backfill.read_rows(self.known)
        self.assertEqual(item['embedding'],LOWER)
        self.assertEqual(item['upper_proof_file_sha256'],backfill.sha(self.proof_bytes))
        self.assertNotIn('seconds',item)
        self.git('init','-q')
        self.git('add','rules')
        self.git('-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','Fixture')
        self.assertEqual(backfill.apply(self.root,self.known,'interval')['changed'],1)
        updated = self.path.read_text(encoding='utf8')
        self.assertTrue(backfill.unchanged(RAW,updated))
        self.assertIn('3.000000000000000001',updated)
        self.assertEqual(self.path.with_suffix('.proof').read_bytes(),self.proof_bytes)
        self.assertEqual(backfill.verify_diff(self.root),1)
        self.assertEqual(backfill.apply(self.root,self.known,'interval')['existing'],1)
        # Decimal spelling is part of the proof and metadata-only promise.
        self.path.write_text(updated.replace('3.000000000000000001','3.0'))
        with self.assertRaises(ValueError):
            backfill.verify_diff(self.root)

    def test_stale_core_or_proof_skipped(self):
        self.pack([self.row(LOWER)])
        self.path.with_suffix('.proof').write_bytes(self.proof_bytes+b'\n')
        self.assertEqual(backfill.apply(self.root,self.known,'interval')['stale'],1)
        self.assertEqual(self.path.read_bytes(),RAW.encode())
        # A subsequently packed known report must not silently rebind an
        # old proof to new bytes without fresh measurements.
        other = self.root/'other.jsonl.gz'
        counts = backfill.pack(self.root,[self.known],other)
        self.assertEqual(counts['stale_proof'],1)
        self.assertEqual(list(backfill.read_rows(other)),[])
        self.path.with_suffix('.proof').write_bytes(self.proof_bytes)
        self.path.write_text(RAW.replace('-1.000000000000000','-0.99999'))
        self.assertEqual(backfill.apply(self.root,self.known,'interval')['stale'],1)

    def test_pack_prefers_bound_certificate_and_gzip_deterministic(self):
        alleged = dict(LOWER,certificate={'status':'proven','proved':True,'sha':'fixture-not-a-claim'})
        rows = [self.row(LOWER),self.row(alleged)]
        with patch.object(backfill,'bound_certificate',return_value=True):
            self.pack(rows)
            item, = backfill.read_rows(self.known)
            self.assertIn('certificate',item['embedding'])
            contents = self.known.read_bytes()
            self.pack(rows)
            self.assertEqual(contents,self.known.read_bytes())
        with patch.object(backfill,'bound_certificate',return_value=False):
            counts = self.pack(rows)
            self.assertEqual(counts['stale_certificate'],1)
            item, = backfill.read_rows(self.known)
            self.assertNotIn('certificate',item['embedding'])

    def test_wrong_companion_is_not_applied(self):
        self.pack([self.row(dict(LOWER,weights=[[1,1.0]]))])
        self.assertEqual(backfill.apply(self.root,self.known,'interval')['invalid_or_missing'],1)
        self.assertEqual(self.path.read_bytes(),RAW.encode())

    def test_unsafe_path_and_other_byte_changes(self):
        with self.assertRaises(ValueError):
            backfill.safe_path(self.root,'rules/../outside/CA-X.json')
        update = replace_embedding(RAW,LOWER)
        self.assertFalse(backfill.unchanged(RAW,update.replace('"status": "proven"','"status": "found"')))
        self.assertFalse(backfill.unchanged(RAW,update.replace('1.000000000000000','1.0')))
        # Replacement of an existing embedding may not reformat its neighbours.
        second = replace_embedding(update,dict(status='unavailable',degree=1))
        self.assertTrue(backfill.unchanged(update,second))


if __name__=='__main__':
    unittest.main()
