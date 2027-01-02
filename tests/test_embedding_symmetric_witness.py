"""Small invariant joint-proof regression cases, no dense global fit."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
import json
import tempfile
from flint import ctx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from embedding_published_proof import orbit_points, joint_signed_permutation
from embedding_symmetric_witness import certify
import verify_embedding as emb


PYRAMID = [
    ((-1,-1),(),'.2767995528734764','.14745438135765104'),
    ((-1,-1),(),'.7641303133721669','.02475772702245394'),
    ((-1,-1),(),'.5759319410718917','.18058926834338365'),
    ((-1,-1),(),'.007129678031462615','.09840177737697355'),
    ((-1,0),('.8135647684906834',),'.12499999999999956','.17586108585195298'),
    ((0,0),('.43534904949860564',),'.45308937136661775','.04467145895626485'),
    ((-1,-1),(),'.050747391402249334',None),
    ((-1,-1),(),'.32792529054448627',None),
    ((-1,-1),(),'.29334183224262433',None),
    ((0,0),('.41690504140061657',),'.2328447738226283',None),
    ((0,0),('.675068570806526',),'.05256435492616416',None),
]
SPHERE = [
    ((-1,-1,-1,0),('1',),'.11925387364156215','.1288616924096931'),
    ((-1,-1,0,0),('.7071067811865476',),'.12410979776505755','.16449340668482257'),
    ((-1,0,0,0),('.5773502691896258',),'.1369943177772761','.13160333543814665'),
    ((0,0,0,0),('.5',),'.092812124222802','.08738414075143298'),
    ((0,0,0,1),('.2994055027643241','.8550257509241034'),'.13291951656870654','.14298469556909071'),
    ((-1,-1,0,1),('.5381918854174302','.8428223386164083'),'.029810030205207425',None),
]
# All entries are point weights, not orbit masses.
def fixture(domain):
    X,W,ix,wl=[],[],[],[]
    orbit_data=SPHERE if domain=='sphere3' else PYRAMID
    for t,v,h,l in orbit_data:
        pts=sorted({p for p,_,_ in orbit_points(t,list(map(F,v)))})
        if domain=='pyramid':
            pts=[(*p,F(h)) for p in pts];h='.05797101449275362'
        for p in pts:
            if l is not None:ix.append(len(X));wl.append(F(l))
            X.append(p);W.append(F(h))
    return X,W,ix,wl

# Numerical orbit fixtures. Upper-exclusive/shared/lower-exclusive weights
# are kept separate; no zero weight enters either formula.
SQUARE_PARTIAL = [
    ((0,0),('.9396552580968377',),'.030905005160167517','.042731231865775744'),
    ((-1,0),('.24359233331854901',),'.14980461996708394',None),
    ((-1,0),('.77892602460435767',),'.24018194435602597',None),
    ((0,0),('.45302261632341345',),'.27485530513722939',None),
    ((0,0),('.7607608107306566',),'.1422750415521721',None),
    ((0,1),('.43043167009398875','.96220563732042796'),'.080989041913660548',None),
    ((-1,0),('.488926856974369',),None,'.45416396068674908'),
    ((0,0),('.69088055048634389',),None,'.21420036092686165'),
    ((0,1),('.34487202536440353','.91862044105672225'),None,'.14445222326030679'),
]
SPHERE_PARTIAL = [
    ((-1,-1,0),('1',),'.055718381511060254','.15957296018233871'),
    ((0,0,1),('.43948383947129449','.78339511722191557'),'.19567865687865774',None),
    ((0,1,1),('.12930267526799991','.70117074174859084'),'.12537551702976024',None),
    ((-1,0,1),('.33370053800545618','.9426791346661223'),'.18861500631211592',None),
    ((-1,0,0),('.70710678118654757',),None,'.28368526254637988'),
    ((0,0,0),('.57735026918962573',),None,'.26507188014663868'),
    ((0,0,1),('.30151134457776363','.90453403373329089'),None,'.25350561089731127'),
]


def partial_rule(domain, degree, data):
    upper, shared, extra = [], [], []
    for template, values, h, l in data:
        points = sorted(p for p, _, _ in orbit_points(template, list(map(F, values))))
        for p in points:
            p = list(map(float, p))
            if h is not None:
                if l is not None:
                    shared.append([len(upper), float(l)])
                upper.append(p+[float(h)])
            elif l is not None:
                extra.append(p+[float(l)])
    return dict(id='test',domain=domain,family='symmetric_embedded',degree=degree,
                dimension=len(upper[0])-1,points=len(upper),quality='PI',origin='found',
                nodes=upper,embedding=dict(degree=degree-2,points=len(shared)+len(extra),
                    status='found',quality='PI',weights=shared,extra_nodes=extra))


class SymmetricEmbeddingWitnessTests(unittest.TestCase):
    def test_pyramid_d4(self):
        with ctx.workprec(128):
            result=certify('pyramid',5,*fixture('pyramid'),'PI','PI')
        self.assertEqual(result['mode'],'joint-d4-pyramid-krawczyk')
        self.assertLess(result['dist'],1e-10)

    def test_sphere_b4(self):
        with ctx.workprec(128):
            result=certify('sphere3',11,*fixture('sphere3'),'PI','PI')
        self.assertEqual(result['mode'],'joint-b4-sphere-krawczyk')
        self.assertLess(result['dist'],1e-10)

    def test_cached_certificate_round_trip_and_domain_binding(self):
        for domain,degree,expected,other in (
                ('pyramid',5,'joint-d4-pyramid-krawczyk','joint-b4-sphere-krawczyk'),
                ('sphere3',11,'joint-b4-sphere-krawczyk','joint-d4-pyramid-krawczyk')):
            with self.subTest(domain=domain), tempfile.TemporaryDirectory() as d:
                x,w,ix,wl=fixture(domain)
                path=Path(d)/'rule.json'
                rule=dict(id='test',domain=domain,family='symmetric_embedded',degree=degree,
                          dimension=len(x[0]),points=len(x),quality='PI',origin='found',
                          nodes=[[*(float(a) for a in v),float(wi)] for v,wi in zip(x,w)],
                          embedding=dict(degree=degree-2,points=len(ix),status='found',quality='PI',
                                         weights=[[i,float(wi)] for i,wi in zip(ix,wl)]))
                path.write_text(json.dumps(rule))
                result=emb.certify(path,joint=True)
                self.assertEqual(result.get('mode'),expected,result)
                rule['embedding']['certificate']=result
                path.write_text(json.dumps(rule))
                self.assertTrue(emb.valid_certificate(rule,path))
                rule['embedding']['certificate']['mode']=other
                path.write_text(json.dumps(rule))
                self.assertFalse(emb.valid_certificate(rule,path))
                rule['embedding']['certificate']['mode']=expected
                rule['embedding']['weights'][0][1] += .001
                path.write_text(json.dumps(rule))
                self.assertFalse(emb.valid_certificate(rule,path))

    def test_partial_square_and_b3_sphere_certificates(self):
        for domain, degree, data, expected, size in (
            ('square',11,SQUARE_PARTIAL,'joint-partial-signed-permutation-krawczyk',21),
            ('sphere',13,SPHERE_PARTIAL,'joint-partial-b3-sphere-krawczyk',19),
        ):
            with self.subTest(domain=domain), tempfile.TemporaryDirectory() as d:
                path = Path(d)/'rule.json'
                rule = partial_rule(domain, degree, data)
                path.write_text(json.dumps(rule))
                result = emb.certify(path, joint=True)
                self.assertEqual(result.get('mode'), expected, result)
                self.assertEqual((result['equations'], result['unknowns']), (size, size))
                self.assertLess(result['dist'], 1e-11)
                rule['embedding']['certificate'] = result
                path.write_text(json.dumps(rule))
                self.assertTrue(emb.valid_certificate(rule, path))
                _, raw = emb.read_input(path)
                args = list(emb.validate_input(raw))
                prove = joint_signed_permutation if domain == 'square' else certify
                with ctx.workprec(128):
                    wrong = args.copy()
                    wrong[-1] = 'PO'
                    self.assertIsNone(prove(*wrong))
                    wrong = args.copy()
                    wrong[2] = list(args[2])
                    wrong[2][-1] = tuple(v+F(1,1000) for v in wrong[2][-1])
                    self.assertIsNone(prove(*wrong))
                rule['embedding']['extra_nodes'][-1][-1] += .001
                path.write_text(json.dumps(rule))
                self.assertFalse(emb.valid_certificate(rule, path))

    def test_reject_incomplete_lower_orbit(self):
        X,W,ix,w=fixture('sphere3')
        with ctx.workprec(128):
            self.assertIsNone(certify('sphere3',11,X,W,ix[1:],w[1:],'PI','PI'))

if __name__=='__main__':unittest.main()
