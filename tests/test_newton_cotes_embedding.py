"""Exact fixed-grid companions, including high cancellation and JSON replay."""
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from add_embedding import main
from embedding import compute, replace_embedding, replace_embedding_certificate, validate
from newton_cotes import records
from newton_cotes_embedding import best_lower, witness
from rule_io import content_sha, dumps_rule, unpack_rule
from verify_embedding import certify, valid_certificate


def high_raw(m):
    return dumps_rule(next(records([m])))


class NewtonCotesEmbeddedTests(unittest.TestCase):
    def test_exact_finite_difference_and_minimum_support(self):
        for m,positive in ((2,True),(4,True),(6,True),(10,False),(40,False)):
            with self.subTest(m=m):
                x,w,c = witness(m)
                alpha,lower = best_lower(m,positive)
                ratios=tuple(v/s for v,s in zip(w,c))
                counts=Counter(ratios)
                feasible=list(counts)
                if positive:
                    lo=max(r for r,s in zip(ratios,c) if s<0)
                    hi=min(r for r,s in zip(ratios,c) if s>0)
                    feasible=[r for r in feasible if lo<=r<=hi]
                    self.assertTrue(all(v>0 for _,v in lower))
                self.assertEqual(len(lower),m+1-max(counts[r] for r in feasible))
                self.assertNotEqual(alpha,0)
                # Independently integrate every lower moment exactly.
                for k in range(m):
                    exact=0 if k%2 else Fraction(2,k+1)
                    self.assertEqual(sum(v*x[i]**k for i,v in lower),exact)
                self.assertNotEqual(sum(v*x[i]**m for i,v in lower),Fraction(2,m+1))

    def test_high_decimal_proof_and_build_validation(self):
        raw=high_raw(40)
        high=json.loads(raw)
        # Dense linear algebra is not needed, even under tiny work budgets.
        info=compute(high,budget=1,max_work=1)
        self.assertEqual(info['points'],39)
        self.assertEqual(info['degree'],39)
        self.assertTrue(all(isinstance(v,Decimal) for _,v in info['weights']))
        updated=replace_embedding(raw,info)
        self.assertEqual(content_sha(raw),content_sha(updated))
        self.assertEqual(json.loads(updated,parse_float=Decimal)['embedding'],info)
        self.assertEqual([],validate(json.loads(updated,parse_float=Decimal)))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'CA-C1-41-41-NI-NC.json'
            path.write_text(updated)
            # Build normally receives unpacked float metadata with a path.
            # The exact validator reloads the untouched decimal tokens.
            self.assertEqual([],validate(dict(unpack_rule(json.loads(updated)),_path=str(path))))
            c=certify(path,joint=True)
            self.assertTrue(c['proved'],c)
            self.assertEqual(c['mode'],'joint-newton-cotes-rational')
            self.assertLess(c['stored_res_bound'],1e-11)
            self.assertLess(c['dist'],1e-48)
            certified=replace_embedding_certificate(updated,c)
            path.write_text(certified)
            self.assertTrue(valid_certificate(json.loads(certified),path=path))
            self.assertEqual(json.loads(certified,parse_float=Decimal)['embedding']['weights'],info['weights'])
            changed=json.loads(certified,parse_float=Decimal)
            changed['embedding']['weights'][0][1] += Decimal('0.0001')
            bad=replace_embedding(certified,changed['embedding'])
            path.write_text(bad)
            self.assertFalse(valid_certificate(json.loads(bad),path=path))
            self.assertTrue(validate(changed))
            self.assertFalse(certify(path,joint=True)['proved'])

    def test_report_replay_preserves_high_precision_numbers(self):
        raw=high_raw(40)
        high=json.loads(raw)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/'rules'/f"{high['id']}.json"
            path.parent.mkdir()
            path.write_text(raw)
            proof=dict(id=high['id'],sha=content_sha(raw),ok_stored=True,ok_exist=True)
            path.with_suffix('.proof').write_text(json.dumps(proof))
            report=root/'nc.jsonl'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(path),'--root',tmp,'--dry-run','--certify','--report',str(report)]),0)
            self.assertEqual(path.read_text(),raw)
            record=json.loads(report.read_text(),parse_float=Decimal)
            self.assertEqual(record['certificate_status'],'proven')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--root',tmp,'--apply-report',str(report),'--certify']),0)
            updated=path.read_text()
            self.assertEqual(content_sha(raw),content_sha(updated))
            self.assertEqual(record['embedding']['weights'],json.loads(updated,parse_float=Decimal)['embedding']['weights'])
            self.assertTrue(valid_certificate(json.loads(updated),path=path))
            self.assertEqual(json.loads(path.with_suffix('.proof').read_text()),proof)


if __name__ == '__main__':
    unittest.main()
