"""Fixed-coordinate companion search and independent numerical validation."""
import contextlib
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.special import roots_legendre

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from embedding import _orthonormal_residual, compute, replace_embedding, replace_embedding_certificate, validate
from add_embedding import main
from rule_io import content_sha, unpack_rule


def rule(domain, degree, rows, quality='PI'):
    return dict(id='CA-C1-03-3-PI-TEST', domain=domain, degree=degree,
                dimension=len(rows[0])-1, points=len(rows), nodes=rows, quality=quality)


def simpson():
    return rule('interval',3,[[-1,1/3],[0,4/3],[1,1/3]])


def product(n):
    x,w=roots_legendre(n)
    return [[float(a),float(b),float(u*v)] for (a,u),(b,v) in itertools.product(zip(x,w),repeat=2)]


class EmbeddedTests(unittest.TestCase):
    def test_positive_tableau_reduces_tensor_product(self):
        from embedding import _arrays, _matrix, _qr, _targets, _candidate, tableau_support
        high = rule('square',5,product(3))
        q,x,w = _arrays(high)
        a = _matrix('square',3,x,2**20,None)
        b = _targets(a,w/4)
        r,piv,m = _qr(a)
        ids = tableau_support(r,piv,w/4)
        self.assertIsNotNone(ids)
        self.assertLess(len(ids),len(w))
        result = _candidate(q,a,b,x,ids,True)
        self.assertIsNotNone(result)
        self.assertEqual(validate(dict(high,embedding=result)),[])
        self.assertIsNone(tableau_support(r,piv,-w))

    def test_simpson_midpoint_is_smallest(self):
        high=simpson()
        found=compute(high)
        self.assertEqual(found['status'],'found')
        self.assertEqual(found['degree'],1)
        self.assertEqual(found['points'],1)
        self.assertEqual(found['weights'][0][0],1)
        self.assertAlmostEqual(found['weights'][0][1],2)
        self.assertEqual([],validate(dict(high,embedding=found)))
        self.assertEqual([],validate(dict(unpack_rule(high),embedding=found)))
        self.assertNotIn('embedding', high)

    def test_signed_upper_can_have_positive_companion(self):
        x=[[1/4,1/4,1/4,-4/5/6]]
        for i in range(4):
            b=[1/2 if i==j else 1/6 for j in range(4)]
            x.append(b[:3]+[9/20/6])
        high=rule('tetra',3,x,'NI')
        found=compute(high)
        self.assertEqual(found['points'],1)
        self.assertEqual(found['quality'],'PI')
        self.assertEqual([],validate(dict(high,embedding=found)))

    def test_antipodal_pair_in_square_product(self):
        high=rule('square',3,product(2))
        found=compute(high)
        self.assertEqual(found['points'],2)
        self.assertEqual([],validate(dict(high,embedding=found)))
        self.assertEqual(found,compute(high))

    def test_full_rank_cardinal_polynomials(self):
        x,w=roots_legendre(4)
        high=rule('interval',7,[[float(a),float(b)] for a,b in zip(x,w)])
        found=compute(high)
        self.assertEqual(found['status'],'no_reduction')
        self.assertEqual(found['points'],4)
        self.assertIn('cardinal',found['reason'])
        self.assertEqual([],validate(dict(high,embedding=found)))

    def test_numerically_independent_nonproduct_nodes(self):
        # Degree-five seven-node Dunavant triangle. All seven columns are
        # independent already on the cubic lower moment space.
        rows=[[1/3,1/3,.1125]]
        for a,b,w in ((.05971587178977,.470142064105115,.066197076394253),
                      (.797426985353087,.1012865073234565,.062969590272414)):
            rows += [[a,b,w],[b,a,w],[b,b,w]]
        found=compute(rule('triangle',5,rows))
        self.assertEqual(found['status'],'no_reduction')
        self.assertIn('full column rank',found['reason'])

    def test_square_interpolation_rank_requires_exact_dimension(self):
        from embedding import _interpolation_full_rank
        hi = rule('square', 9, [[0,0,1.]]*6)
        hi['interpolation'] = {'degree':2,'condition':2.}
        self.assertTrue(_interpolation_full_rank(hi,7,6))
        self.assertFalse(_interpolation_full_rank(hi,1,6))
        self.assertFalse(_interpolation_full_rank(hi,7,7))
        hi['interpolation']['condition'] = 1e15
        self.assertFalse(_interpolation_full_rank(hi,7,6))
        arbitrary=np.array([[.1,.05],[.3,.2],[.4,.7],[.6,.1],[.25,.4],[.8,-.25]])
        hi=rule('square',5,np.c_[arbitrary,np.full(6,2/3)].tolist())
        hi['interpolation']={'degree':2,'condition':20.}
        # A proposed rule's copied/stale interpolation metadata must not
        # stand in for a new rank calculation. Only proved stock opts in.
        self.assertEqual(compute(hi,budget=1)['status'],'unavailable')
        self.assertEqual(compute(hi,budget=1,trusted_interpolation=True)['status'],'no_reduction')

    def test_reflection_block_rank_matches_dense_rank(self):
        from embedding import _reduced_full_rank
        from add_interpolation import preferred_reduction, evaluation_matrix
        # A cross, including axis and center stabilizers, so block rows
        # with vanishing characters cannot be counted as independent.
        x = np.array([[0,0], [1,0], [-1,0], [0,1], [0,-1.]])
        for domain in ('square','disk'):
            r = preferred_reduction(domain,x)
            for degree in (1,2,3,4):
                rank = np.linalg.matrix_rank(evaluation_matrix(domain,degree,x))
                self.assertEqual(rank == len(x),
                    _reduced_full_rank(domain,degree,x,1<<28,None,r))
        x = np.array([[.2,.3],[.3,.2],[.4,.1],[.1,.4],[.2,.2]])
        r = preferred_reduction('triangle',x)
        for degree in (1,2,3,4):
            rank = np.linalg.matrix_rank(evaluation_matrix('triangle',degree,x))
            self.assertEqual(rank == len(x),
                _reduced_full_rank('triangle',degree,x,1<<28,None,r))

    def test_streamed_reflection_qr(self):
        from embedding import _reduced_full_rank
        from add_interpolation import preferred_reduction
        t=np.linspace(-1,1,11)
        # Construct exact signed coordinates rather than tolerance symmetry.
        t=np.r_[-np.arange(5,0,-1)/5,0.,np.arange(1,6)/5]
        x=np.array(list(itertools.product(t,t)))
        r=preferred_reduction('square',x)
        self.assertEqual(len(r[0][2]),4)
        self.assertTrue(_reduced_full_rank('square',20,x,380_000,None,r))

    def test_wrong_degree_duplicates_wrong_quality_and_weights(self):
        high=simpson()
        meta=dict(degree=1,points=1,status='found',weights=[[1,2.0]],quality='PI')
        self.assertEqual([],validate(dict(high,embedding=meta)))
        for patch in (dict(degree=2),dict(points=2),dict(weights=[[1,-2.0]]),dict(weights=[[1,0]]),
                      dict(weights=[[True,2]]),dict(weights=[[3,2]]),dict(quality='PO'),
                      dict(points=2,weights=[[1,1.],[1,1.]]),dict(weights=[[0,2.0]]),
                      dict(weights=[[1,1.0]]),dict(status='no_reduction'),dict(status='unknown')):
            self.assertTrue(validate(dict(high,embedding=dict(meta,**patch))),patch)
        # Mixed-sign literature pairs are allowed; only the dedicated
        # Atlas PI family excludes a signed lower companion.
        neg=dict(degree=1,points=2,status='found',weights=[[2,-2]],extra_nodes=[[.5,4]],quality='NI')
        self.assertEqual([],validate(dict(simpson(),embedding=neg)))
        self.assertIn('Atlas embedded PI family',validate(dict(simpson(),family='embedded',embedding=neg))[0])

    def test_reject_companion_with_smaller_degree_gap(self):
        rows=product(3)
        high=rule('square',4,rows)
        lower=dict(status='found',degree=2,points=5,quality='PI',
                   weights=[[0,5/9],[2,5/9],[4,16/9],[6,5/9],[8,5/9]])
        self.assertIn('next degree',validate(dict(high,embedding=lower))[0])

    def test_partial_embedding_requires_strictly_smaller_lower_count(self):
        high=simpson()
        # One shared positive abscissa and one low-only node at -1/2.
        alpha=2/3
        meta=dict(status='found',degree=1,points=2,quality='PI',weights=[[2,alpha]],
                  extra_nodes=[[-.5,2-alpha]])
        self.assertEqual([],validate(dict(high,embedding=meta)))
        for patch in (dict(points=1),dict(weights=[]),dict(extra_nodes=[[-1,2-alpha]]),
                      dict(extra_nodes=[[-.5,0]]),dict(extra_nodes=[[-.5,2-alpha,5]]),
                      dict(extra_nodes=[[-.5,2-alpha],[-.5,.1]],points=3)):
            self.assertTrue(validate(dict(high,embedding=dict(meta,**patch))),patch)
        same=dict(status='found',degree=1,points=3,quality='PI',weights=[[0,.5],[1,1.],[2,.5]])
        self.assertTrue(validate(dict(high,embedding=same)))

    def test_resource_and_not_applicable_status_do_not_claim_count(self):
        high=rule('square',3,product(2))
        result=compute(high,budget=1)
        self.assertEqual(result['status'],'unavailable')
        self.assertNotIn('points',result)
        self.assertEqual([],validate(dict(high,embedding=result)))
        self.assertTrue(validate(dict(high,embedding=dict(result,points=4))))
        high['degree']=1
        self.assertEqual(compute(high),{'status':'not_applicable'})
        self.assertEqual([],validate(dict(high,embedding=compute(high))))

    def test_metadata_preserves_decimal_tokens_and_replaces_exactly(self):
        raw=json.dumps(simpson(),indent=1).replace('1.3333333333333333','1.3333333333333333333333333333333333333')
        core=content_sha(raw)
        result=compute(json.loads(raw))
        edited=replace_embedding(raw,result)
        self.assertEqual(content_sha(edited),core)
        self.assertIn('1.3333333333333333333333333333333333333',edited)
        self.assertEqual(json.loads(edited)['embedding'],result)
        self.assertEqual(edited,replace_embedding(edited,result))
        self.assertTrue(validate(dict(json.loads(edited),embedding=dict(result,degree=2))))

    def test_certificate_update_preserves_exact_lower_weight_tokens(self):
        raw=json.dumps(simpson(),indent=1)
        meta=dict(status='found',degree=1,points=1,quality='PI',weights=[[1,2.0]])
        raw=replace_embedding(raw,meta).replace('[1,2.0]','[1,2.000000000000000000000000000000000000]')
        tagged=replace_embedding_certificate(raw,{'ok':True,'hash':'example'})
        self.assertIn('[1,2.000000000000000000000000000000000000]',tagged)
        self.assertEqual(content_sha(raw),content_sha(tagged))
        self.assertEqual(json.loads(tagged)['embedding']['certificate']['ok'],True)
        updated=replace_embedding_certificate(tagged,{'ok':True,'hash':'new'})
        self.assertEqual(updated,tagged.replace('example','new'))
        with self.assertRaises(ValueError):
            replace_embedding_certificate(json.dumps(simpson()),{})

    def test_backfill_entry_point_dry_run_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'rules'/'CA-C1-03-3-PI-TEST.json'
            path.parent.mkdir()
            high=simpson()
            raw=json.dumps(high,indent=1)
            path.write_text(raw)
            proof=dict(id=high['id'],sha=content_sha(raw),ok_stored=True,ok_exist=True)
            path.with_suffix('.proof').write_text(json.dumps(proof))
            report=Path(tmp)/'embed.jsonl'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(path),'--root',tmp,'--dry-run','--report',str(report)]),0)
            self.assertEqual(path.read_text(),raw)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--root',tmp,'--apply-report',str(report)]),0)
            updated=path.read_text()
            self.assertEqual(content_sha(raw),content_sha(updated))
            self.assertEqual(json.loads(updated)['embedding']['points'],1)
            self.assertEqual(json.loads(path.with_suffix('.proof').read_text()),proof)
            # Refuse to annotate a modified upper rule using stale proof or report.
            path.write_text(raw.replace('0.3333333333333333','0.33333333333333'))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertNotEqual(main(['--root',tmp,'--apply-report',str(report)]),0)
            self.assertNotIn('embedding',json.loads(path.read_text()))


class OrthonormalNextDegreeTests(unittest.TestCase):
    def test_gauss_product_triangle_residual_is_scaled(self):
        # Collapsed 10x10 Gauss-Jacobi product: exact through degree 19, not 20.
        # Absolute monomial moments of this size are below 1e-11, the
        # orthonormal measure must still see the failure at degree 20.
        from scipy.special import roots_jacobi
        t,wt = roots_legendre(10); s,ws = roots_jacobi(10,1,0)
        pts = []; w = []
        for a,u in zip((t+1)/2,wt/2):
            for b,v in zip((s+1)/2,ws/4):
                pts.append([a*(1-b),b]); w.append(u*v)
        x = np.array(pts); w = np.array(w)
        self.assertLess(_orthonormal_residual('triangle',19,x,w),1e-12)
        self.assertGreater(_orthonormal_residual('triangle',20,x,w),1e-6)


if __name__ == '__main__':
    unittest.main()
