"""Small invariant joint-proof regression cases, no dense global fit."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
import json
import tempfile
from flint import ctx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from embedding_published_proof import orbit_points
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

    def test_reject_incomplete_lower_orbit(self):
        X,W,ix,w=fixture('sphere3')
        with ctx.workprec(128):
            self.assertIsNone(certify('sphere3',11,X,W,ix[1:],w[1:],'PI','PI'))

if __name__=='__main__':unittest.main()
