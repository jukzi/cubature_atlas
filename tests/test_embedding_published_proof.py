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

    def test_partial_boxes_and_hyperball(self):
        # The upper rule puts 4/5 of the volume on a diagonal orbit.
        # Its second moment fixes the coordinate radius. The lower rule
        # shares only the origin and uses a separate axial orbit.
        for domain, d in (('cube', 3), ('tesseract', 4), ('hyperball', 4)):
            with self.subTest(domain=domain):
                ball = domain == 'hyperball'
                volume = math.pi**2 / 2 if ball else 2**d
                radius = math.sqrt(5 / (24 if ball else 12))
                zero = (0.,) * d
                high = {zero: volume / 5}
                for point in product((-radius, radius), repeat=d):
                    high[point] = 4 * volume / (5 * 2**d)
                low = {zero: volume / 2}
                for axis in range(d):
                    for x in (-.5, .5):
                        point = zero[:axis] + (x,) + zero[axis + 1:]
                        low[point] = volume / (4 * d)
                rule = self.source_rule(high, low, 'symmetric_embedded', domain, 3, 'PI', 'PI')
                rule['origin'] = 'found'
                extra = [[*p, v] for p, v in low.items() if p != zero]
                rule['embedding']['extra_nodes'] = extra
                self.write(rule)
                cert = emb.certify(self.path, joint=True)
                self.assertEqual(cert.get('mode'), 'joint-partial-signed-permutation-krawczyk', cert)
                rule['embedding']['certificate'] = cert
                self.write(rule)
                self.assertTrue(emb.valid_certificate(rule, self.path))
                # Moving one lower node breaks both symmetry and linear exactness.
                extra[0][0] += .01
                self.write(rule)
                self.assertFalse(emb.valid_certificate(rule, self.path))
                self.assertFalse(emb.certify(self.path, joint=True)['proved'])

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


    def test_joint_signed_permutation_gaussian(self):
        # Independently weighted nested, fully symmetric Gaussian orbit
        # layouts. The exact equations are Gaussian moments, not box moments.
        layouts = [
            (3, 'space_gauss', 7, 32, 20, [
                (1, 2.471667606986005, .013304489622346123, .023498550710503437),
                (1, .9246409333973, .7148561950467913, .704662133958634),
                (3, 1.0379548493020425, .0695783397422268, .14992048610211056),
                (2, 1.3660254037844386, .053561430906589186, None)]),
            (4, 'hyperspace_gauss', 7, 56, 32, [
                (1, 1.053593039029386, .8528873319344147, .8079996156350026),
                (1, 3.1758611636555307, .003672509822278962, .014467417789110948),
                (4, .9306048591020996, .11871289078675124, .2056167583560284),
                (2, 1.5381890013208515, .04657164226865812, None)]),
        ]
        for d, domain, n, high, low, orbits in layouts:
            with self.subTest(domain=domain, degree=n):
                H, L = {}, {}
                for k, radius, upper, lower in orbits:
                    for axes in combinations(range(d), k):
                        for signs in product((-1,1), repeat=k):
                            p = [0.] * d
                            for axis, sign in zip(axes, signs):
                                p[axis] = sign * radius
                            H[tuple(p)] = upper
                            if lower is not None:
                                L[tuple(p)] = lower
                self.assertEqual((len(H), len(L)), (high, low))
                rule = self.source_rule(H,L,'symmetric_embedded',domain,n,'PI','PI')
                self.write(rule)
                p = emb.certify(self.path,joint=True)
                self.assertEqual(p.get('mode'),'joint-signed-permutation-krawczyk',p)
                self.assertLess(p['dist'],1e-12)
                self.assertEqual((p['equations'],p['unknowns']), (11,11))
                rule['embedding']['certificate'] = p
                self.write(rule)
                self.assertTrue(emb.valid_certificate(rule,self.path))
                _,raw = emb.read_input(self.path)
                dom,n,X,W,ix,w,q,qlow = emb.validate_input(raw)
                # Reassign exactly one shared lower node, breaking its orbit.
                ix[0] = next(i for i in range(len(H)) if i not in ix)
                with ctx.workprec(128):
                    self.assertIsNone(pub.joint_signed_permutation(dom,n,X,W,ix,w,q,qlow))
                rule['embedding']['weights'][0][1] += .001
                self.write(rule)
                self.assertFalse(emb.valid_certificate(rule,self.path))
                self.assertFalse(emb.certify(self.path,joint=True)['proved'])


    def test_joint_partial_signed_permutation_gaussian(self):
        # Two high axial shells plus origin, one distinct lower-only axial
        # shell plus shared origin. Both measures integrate their complete
        # p=3/p=1 spaces with positive Gaussian weights.
        for d,dom in ((2,'plane_gauss'),(3,'space_gauss'),(4,'hyperspace_gauss')):
            with self.subTest(domain=dom):
                V=math.pi**(d/2)
                zero=(0.,)*d
                wa,wb=V/40,9*V/160
                wl=V/16
                H={zero:V-2*d*(wa+wb)}
                L={zero:V-2*d*wl}
                for axis in range(d):
                    for sign in (-1,1):
                        for radius,mass in ((1.,wa),(2.,wb)):
                            point=tuple(sign*radius if j==axis else 0. for j in range(d))
                            H[point]=mass
                        point=tuple(sign*1.5 if j==axis else 0. for j in range(d))
                        L[point]=wl
                rule=self.source_rule(H,L,'embedded',dom,3,'PI','PI')
                rule['origin']='found'
                rule['embedding']['extra_nodes']=[[*p,v] for p,v in L.items() if p not in H]
                self.write(rule)
                p=emb.certify(self.path,joint=True)
                self.assertEqual(p.get('mode'),'joint-partial-signed-permutation-krawczyk',p)
                self.assertLess(p['dist'],1e-12)
                rule['embedding']['certificate']=p
                self.write(rule)
                self.assertTrue(emb.valid_certificate(rule,self.path))
                _,raw=emb.read_input(self.path)
                dom,n,X,W,ix,w,q,qlow=emb.validate_input(raw)
                with ctx.workprec(128):
                    # An unmatched lower-only node cannot claim a complete
                    # orbit; zero padding is not a high formula weight.
                    bad=list(X)
                    bad[-1]=(F(7,4),)+bad[-1][1:]
                    self.assertIsNone(pub.joint_signed_permutation(dom,n,bad,W,ix,w,q,qlow))
                rule['embedding']['extra_nodes'][0][-1]+=.001
                self.write(rule)
                self.assertFalse(emb.valid_certificate(rule,self.path))
                self.assertFalse(emb.certify(self.path,joint=True)['proved'])

    def test_joint_signed_permutation_hyperball(self):
        # Degree-five equal-weight rule: two axial shells and one cube shell.
        # E[x²]=1/6, E[x⁴]=1/16 and E[x²y²]=1/48 for the unit 4-ball.
        d = 4
        volume = math.pi**2/2
        corner2 = 1/math.sqrt(24)
        radial_sum = 8/3 - 8*corner2
        radial_diff = math.sqrt(4/3 - radial_sum**2)
        t1 = (radial_sum + radial_diff)/2
        t2 = (radial_sum - radial_diff)/2
        mass1 = (2/3 - t2)/(t1-t2)
        H = {}
        L = {}
        for t, mass in ((t1, mass1), (t2, 1-mass1)):
            for axis, sign in product(range(d), (-1, 1)):
                point = [0.]*d
                point[axis] = sign*math.sqrt(t)
                H[tuple(point)] = volume/32
                L[tuple(point)] = volume*mass/8
        for signs in product((-1, 1), repeat=d):
            H[tuple(sign*math.sqrt(corner2) for sign in signs)] = volume/32
        self.assertEqual((len(H), len(L)), (32, 16))
        rule = self.source_rule(H, L, 'symmetric_embedded', 'hyperball', 5, 'PI', 'PI')
        self.write(rule)
        proof = emb.certify(self.path, joint=True)
        self.assertEqual(proof.get('mode'), 'joint-signed-permutation-krawczyk', proof)
        self.assertLess(proof['dist'], 1e-12)
        self.assertEqual((proof['high_orbits'], proof['low_orbits']), (3, 2))
        rule['embedding']['certificate'] = proof
        self.write(rule)
        self.assertTrue(emb.valid_certificate(rule, self.path))
        _, raw = emb.read_input(self.path)
        dom,n,X,W,ix,w,q,qlow = emb.validate_input(raw)
        # Incomplete orbit membership must never be treated as B4 symmetry.
        ix[0] = next(i for i in range(len(H)) if i not in ix)
        with ctx.workprec(128):
            self.assertIsNone(pub.joint_signed_permutation(dom,n,X,W,ix,w,q,qlow))
        rule['embedding']['weights'][0][1] += .001
        self.write(rule)
        self.assertFalse(emb.valid_certificate(rule, self.path))
        self.assertFalse(emb.certify(self.path, joint=True)['proved'])


    def test_shell_signed_permutation_nested_and_partial(self):
        # Three axial orbits integrate degree three: match unit mass and
        # exact E[r**2]. A distinct radius in the lower rule is permitted
        # only if its complete orbit is included.
        volume=7*math.pi/6
        radii=[F(3,5),F(4,5),F(9,10)]
        m0=F(1,5)
        radial2=F(3,5)*(1-F(1,2)**5)/(1-F(1,2)**3)
        m1=(radial2-m0*radii[0]**2-(1-m0)*radii[2]**2)/(radii[1]**2-radii[2]**2)
        masses=[m0,m1,1-m0-m1]
        self.assertTrue(all(v>0 for v in masses))
        def axis(r):
            return [tuple(float(s*r) if i==j else 0. for i in range(3))
                    for j,s in product(range(3),(-1,1))]
        H={x:volume*float(m)/6 for r,m in zip(radii,masses) for x in axis(r)}
        for partial in (False,True):
            L={x:volume/(12 if partial else 6) for x in axis(radii[0])}
            if partial:
                L.update({x:volume/12 for x in axis(F(7,10))})
            rule=self.source_rule(H,L,'symmetric_embedded','shell',3,'PI','PI')
            if partial:
                rule['embedding']['extra_nodes']=[[*x,L[x]] for x in L if x not in H]
            self.write(rule)
            p=emb.certify(self.path,joint=True)
            expected='joint-partial-signed-permutation-krawczyk' if partial else 'joint-signed-permutation-krawczyk'
            self.assertEqual(p.get('mode'),expected,p)
            self.assertLess(p['dist'],1e-12)
            rule['embedding']['certificate']=p
            self.write(rule)
            self.assertTrue(emb.valid_certificate(rule,self.path))
            _,raw=emb.read_input(self.path)
            dom,n,X,W,ix,w,q,qlow=emb.validate_input(raw)
            # Breaking one node's orbit, or moving an entire low-only orbit
            # into the cavity, must not take the symmetric proof route.
            with ctx.workprec(128):
                bad=list(X)
                bad[-1]=tuple(v+F(1,1000) if v else v for v in bad[-1])
                self.assertIsNone(pub.joint_signed_permutation(dom,n,bad,W,ix,w,q,qlow))
                if partial:
                    bad=list(X)
                    bad[-6:]=[tuple(v/2 for v in x) for x in bad[-6:]]
                    self.assertIsNone(pub.joint_signed_permutation(dom,n,bad,W,ix,w,q,qlow))
            rule['embedding']['weights'][0][1]+=.001
            self.write(rule)
            self.assertFalse(emb.valid_certificate(rule,self.path))
            self.assertFalse(emb.certify(self.path,joint=True)['proved'])


if __name__=='__main__':
    unittest.main()
