"""Exact-source and full signed-permutation shared-node proof regressions."""
import json
import math
import sys
import tempfile
import unittest
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from flint import ctx
import verify_embedding as emb
import embedding_published_proof as pub


class PublishedEmbeddingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'rule.json'

    def source_rule(self, H,L,family,domain,n,q,qlow):
        nodes=list(H)
        rule=dict(id='test',family=family,domain=domain,degree=n,points=len(H),
                  dimension=len(nodes[0]),quality=q,origin='literature',
                  nodes=[[*(float(x) for x in p),float(H[p])] for p in nodes],
                  embedding=dict(degree=n-2,points=len(L),weights=[
                      [i,float(L[p])] for i,p in enumerate(nodes) if p in L],
                      status='found',quality=qlow))
        return rule

    def write(self, rule):
        self.path.write_text(json.dumps(rule),encoding='utf8')

    def test_exact_published_large_rational_denominators(self):
        H,L=pub.gm78_exact(4,7)
        self.assertEqual((len(H),len(L)),(56,21))
        rule=self.source_rule(H,L,'grundmann_moller_1978','pentatope',7,'NI','NI')
        self.write(rule)
        p=emb.certify(self.path,joint=True)
        self.assertEqual(p.get('mode'),'joint-published-rational-witness',p)
        self.assertLess(p['dist'],1e-12)
        rule['embedding']['certificate']=p
        self.write(rule)
        self.assertTrue(emb.valid_certificate(rule,self.path))
        rule['embedding']['weights'][0][1] += .001
        self.write(rule)
        self.assertFalse(emb.valid_certificate(rule,self.path))
        self.assertFalse(emb.certify(self.path,joint=True)['proved'])

    def test_exact_published_quadratic_identity(self):
        H,L=pub.check_q15_ch88()
        self.assertEqual((len(H),len(L)),(16,7))
        rule=self.source_rule(H,L,'cools_haegemans_1988','triangle',7,'NI','PI')
        self.write(rule)
        p=emb.certify(self.path,joint=True)
        self.assertEqual(p.get('mode'),'joint-published-quadratic-witness',p)
        self.assertLess(p['dist'],1e-12)
        rule['embedding']['weights'][0][0]=next(i for i in range(len(H))
                      if i not in {i for i,_ in rule['embedding']['weights']})
        self.write(rule)
        self.assertFalse(emb.certify(self.path,joint=True)['proved'])

    def test_joint_signed_permutation_cube(self):
        # Genz–Malik 1980, DOI 10.1016/0771-050X(80)90039-X.
        d=3
        r2,r3,r5=math.sqrt(9/70),math.sqrt(9/10),math.sqrt(9/19)
        vol=2**d
        wh=[F(12824-9120*d+400*d*d,19683),F(980,6561),F(1820-400*d,19683),
            F(200,19683),F(6859,19683*vol)]
        wl=[F(729-950*d+50*d*d,729),F(245,486),F(265-100*d,1458),F(25,729)]
        zero=(0.,)*d
        H={zero:vol*wh[0]}; L={zero:vol*wl[0]}
        for k,r in enumerate((r2,r3),1):
            for i,s in product(range(d),(-1,1)):
                p=list(zero);p[i]=s*r;H[tuple(p)]=vol*wh[k];L[tuple(p)]=vol*wl[k]
        for i,j in combinations(range(d),2):
            for s,t in product((-1,1),repeat=2):
                p=list(zero);p[i]=s*r3;p[j]=t*r3;H[tuple(p)]=vol*wh[3];L[tuple(p)]=vol*wl[3]
        for signs in product((-1,1),repeat=d):
            H[tuple(s*r5 for s in signs)]=vol*wh[4]
        self.assertEqual((len(H),len(L)),(33,25))
        rule=self.source_rule(H,L,'genz_malik_1980','cube',7,'NI','NI')
        self.write(rule)
        p=emb.certify(self.path,joint=True)
        self.assertEqual(p.get('mode'),'joint-signed-permutation-krawczyk',p)
        self.assertLess(p['dist'],1e-12)
        self.assertEqual(p['high_orbits'],5)
        self.assertEqual(p['low_orbits'],4)
        # Exact joint symmetry proof requires complete lower orbits.
        _,raw=emb.read_input(self.path)
        dom,n,X,W,ix,w,q,qlow=emb.validate_input(raw)
        ix[0]=next(i for i in range(len(H)) if i not in ix)
        with ctx.workprec(128):
            self.assertIsNone(pub.joint_signed_permutation(dom,n,X,W,ix,w,q,qlow))


    def test_partial_ball_signed_permutation(self):
        # Higher degree five, lower degree three. Only the centre is shared.
        d=3
        volume=4*math.pi/3
        zero=(0.,)*d
        H={zero:volume*44/315}
        for i,s in product(range(d),(-1,1)):
            p=[0.]*d
            p[i]=s*math.sqrt(3/5)
            H[tuple(p)]=volume*5/63
        for signs in product((-1,1),repeat=d):
            H[tuple(s*math.sqrt(3/11) for s in signs)]=volume*121/2520
        r=.9
        weight=volume/(10*r*r)
        L={zero:volume-6*weight}
        extra=[]
        for i,s in product(range(d),(-1,1)):
            p=[0.]*d
            p[i]=s*r
            L[tuple(p)]=weight
            extra.append(p+[weight])
        rule=self.source_rule(H,L,'embedded','ball',5,'PI','PI')
        rule['embedding']['extra_nodes']=extra
        self.write(rule)
        p=emb.certify(self.path,joint=True)
        self.assertEqual(p.get('mode'),'joint-partial-signed-permutation-krawczyk',p)
        self.assertLess(p['dist'],1e-12)
        rule['embedding']['certificate']=p
        self.write(rule)
        self.assertTrue(emb.valid_certificate(rule,self.path))
        _,raw=emb.read_input(self.path)
        dom,n,X,W,ix,w,q,qlow=emb.validate_input(raw)
        # One unpaired lower orbit coordinate cannot use the orbit proof.
        X[-1]=tuple(v+F(1,1000) if v else v for v in X[-1])
        with ctx.workprec(128):
            self.assertIsNone(pub.joint_signed_permutation(dom,n,X,W,ix,w,q,qlow))
        rule['embedding']['extra_nodes'][0][-1]+=.001
        self.write(rule)
        self.assertFalse(emb.valid_certificate(rule,self.path))
        self.assertFalse(emb.certify(self.path,joint=True)['proved'])


if __name__=='__main__':
    unittest.main()
