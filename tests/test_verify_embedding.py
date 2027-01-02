"""The embedded certificate must prove a common exact node set, not just two rules."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from fractions import Fraction

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import verify_embedding as emb
import verify_rigorous as vr
from rule_io import unpack_rule


class EmbeddedProofTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'rule.json'

    def write(self, rule):
        self.path.write_text(json.dumps(rule),encoding='utf8')

    def rule(self, rational=True, support=1, family='embedded'):
        if rational:
            x,w0,w1 = 1,1/3,4/3
        else:
            x,w0,w1 = math.sqrt(.5),2/3,2/3
        lower = [[1,2]] if support == 1 else [[0,1],[2,1]]
        return {'id':'test','family':family,'domain':'interval','degree':3,
                'points':3,'dimension':1,'quality':'PI','origin':'found',
                'nodes':[[-x,w0],[0,w1],[x,w0]],
                'embedding':{'degree':1,'points':support,'weights':lower,
                             'status':'found','quality':'PI'}}

    def save_certificate(self, rule, p):
        rule['embedding']['certificate'] = p
        self.write(rule)
        self.assertTrue(emb.valid_certificate(unpack_rule(rule),self.path),p)

    def test_symmetric_marginal_degree_gap(self):
        # The 20-point Gaussian rule misses degree 40, although the raw
        # monomial error is below tolerance. 21 points integrate it exactly.
        from scipy.special import roots_legendre, roots_chebyu
        with emb.ctx.workprec(128):
            tol = emb.ball(emb.RES_TOL)
            for dom in ('square', 'cube', 'tesseract', 'sphere', 'sphere3', 'disk'):
                uniform = dom not in ('disk', 'sphere3')
                roots = roots_legendre if uniform else roots_chebyu
                volume = emb.target(dom, (0,)*emb.DIM[dom])
                for n in (20, 21):
                    with self.subTest(domain=dom, nodes=n):
                        x, w = roots(n)
                        # Only test the marginal, replicated on each axis.
                        points = [[emb.ball(float(t))]*emb.DIM[dom] for t in x]
                        weights = [emb.ball(float(v))*volume for v in w/w.sum()]
                        moment = sum(a*p[0]**40 for a, p in zip(weights, points))
                        expected = emb.target(dom, (40,) + (0,)*(emb.DIM[dom]-1))
                        self.assertTrue(abs((moment-expected)/volume) < tol)
                        self.assertEqual(emb.symmetric_marginal_defect(
                            dom, 40, points, weights, tol), n == 20)

    def test_high_degree_triangle_normalized_defect(self):
        # A tensor Radau-Duffy formula of degree 18 has a raw degree-19
        # monomial defect below 1e-11 yet a rigorous normalized Jacobi defect.
        import numpy as np
        from scipy.special import roots_jacobi, eval_jacobi

        def radau(n, alpha):
            x = np.r_[0., (roots_jacobi(n-1, alpha, 1)[0]+1)/2]
            basis = np.array([eval_jacobi(j, alpha, 0, 2*x-1) for j in range(n)])
            w = np.linalg.solve(basis, np.r_[1/(alpha+1), np.zeros(n-1)])
            return x, w

        for n, distinct in ((10, True), (11, False)):
            x, w = radau(n, 1)
            y, v = radau(n, 0)
            X, Y = np.meshgrid(x, y, indexing="ij")
            points = np.column_stack((X.ravel(), ((1-X)*Y).ravel()))
            weights = np.outer(w,v).ravel()
            with emb.ctx.workprec(128):
                self.assertEqual(emb.exact_lower_degree(
                    "triangle", 18, [[emb.ball(float(t)) for t in p] for p in points],
                    [emb.ball(float(t)) for t in weights], emb.ball(emb.RES_TOL)), distinct)

    def test_high_degree_tetra_normalized_marginal(self):
        # The x marginal of a uniform tetrahedron is 3*(1-x)^2.
        # A ten-point Radau rule is exact through p18 but the p19
        # monomial error is too small to distinguish at the Atlas tolerance.
        import numpy as np
        from scipy.special import roots_jacobi, eval_jacobi
        for n, distinct in ((10, True), (11, False)):
            x = np.r_[0., (roots_jacobi(n-1, 2, 1)[0]+1)/2]
            basis = np.array([eval_jacobi(j, 2, 0, 2*x-1) for j in range(n)])
            w = np.linalg.solve(basis, np.r_[1/6, np.zeros(n-1)])
            with emb.ctx.workprec(128):
                # Replicate the marginal on every axis; only the helper is
                # tested, not a purported full multivariate cubature rule.
                points = [[emb.ball(float(t))]*3 for t in x]
                weights = [emb.ball(float(t)) for t in w]
                self.assertEqual(emb.simplex_marginal_defect(
                    "tetra", 19, points, weights, emb.ball(emb.RES_TOL)), distinct)

    def test_joint_simplex_centroid(self):
        # A symmetric degree-3 tetrahedron with three complete orbits:
        # centroid, 4 permutations of (.7,.1,.1,.1), and 6 permutations
        # of (.45,.45,.05,.05). Match the mass, x^2 and x^3 invariants.
        import numpy as np
        from itertools import permutations
        def orbit(values):
            return np.array(sorted(set(permutations(values))))[:, :3]
        O = [np.array([[.25]*3]), orbit((.7,.1,.1,.1)),
             orbit((.45,.45,.05,.05))]
        A = np.array([[len(x) for x in O],
                      [sum(x[:,0]**2) for x in O],
                      [sum(x[:,0]**3) for x in O]])
        W = np.linalg.solve(A, [1/6,1/60,1/120])
        r = {'id':'test','family':'symmetric_embedded','domain':'tetra',
             'dimension':3,'degree':3,'points':11,'quality':'PI',
             'origin':'found','nodes':[list(p)+[float(w)] for x,w in zip(O,W) for p in x],
             'embedding':{'degree':1,'points':5,'quality':'PI','status':'found',
                          'weights':[[0,1/30]],
                          'extra_nodes':[list(x)+[1/30] for x in orbit((.55,.15,.15,.15))]}}
        self.write(r)
        proof = vr.check_rule(str(self.path))
        proof['ok_stored'],proof['ok_exist'] = vr.verdict(proof)
        self.assertEqual(vr.verdict(proof),(True,True))
        self.path.with_suffix('.proof').write_text(json.dumps(proof),encoding='utf8')
        from unittest.mock import patch
        with patch.object(emb,'rational_witness',return_value=None):
            result = emb.certify(self.path)
        self.assertEqual(result.get('mode'),'joint-simplex-centroid',result)
        self.save_certificate(r,result)
        # Rebinding the lower to a non-fixed shared node must never validate.
        _,rule = emb.read_input(self.path)
        dom,n,X,W,ix,w,q,qlow = emb.validate_input(rule)
        self.assertIsNone(emb.joint_simplex_centroid(dom,n,X,W,[1]+ix[1:],w,qlow,proof))
        # A second shared node needs a full joint proof, not this theorem.
        self.assertIsNone(emb.joint_simplex_centroid(dom,n,X,W,[0,1]+ix[2:],w,qlow,proof))

    def test_joint_torus_frozen_points(self):
        # Angular 4x8 product with surface measure (2+cos(v)) du dv.
        # Exact through degree 3; opposite outer axis nodes form a
        # separate degree-1 rule and are not adjustable angle variables.
        nodes=[]
        for j in range(8):
            v=j*math.pi/4
            for i in range(4):
                u=i*math.pi/2
                a=2+math.cos(v)
                nodes.append([a*math.cos(u),a*math.sin(u),math.sin(v),a*math.pi**2/8])
        r={'id':'test','family':'symmetric_embedded','domain':'torus','dimension':3,
           'degree':3,'points':32,'quality':'PI','origin':'found','nodes':nodes,
           'embedding':{'degree':1,'points':2,'quality':'PI','status':'found',
                        'weights':[[0,4*math.pi**2],[2,4*math.pi**2]]}}
        self.write(r)
        result=emb.certify(self.path,joint=True)
        self.assertEqual(result.get('mode'),'joint-torus-frozen-points',result)
        self.save_certificate(r,result)
        _,rule=emb.read_input(self.path)
        dom,n,X,W,ix,w,q,qlow=emb.validate_input(rule)
        self.assertIsNone(emb.joint_torus_frozen(dom,n,X,W,[0,1],w,q,qlow))
        self.assertIsNone(emb.joint_torus_frozen(dom,n,X,W,ix,[w[0],w[1]*2],q,qlow))
        # A non-axis frozen candidate cannot use the exact rational shortcut.
        for i in (0,2):
            X[i]=(X[i][0],Fraction(1,100),X[i][2])
        self.assertIsNone(emb.joint_torus_frozen(dom,n,X,W,ix,w,q,qlow))

    def test_f4_shared_exact_24_cell(self):
        from verify_sphere3 import signed_patterns
        from embedding_published_proof import f4_sphere3_witness
        layers = {k:set(signed_patterns(tuple([Fraction(1,k)]*k+[Fraction(0)]*(4-k))))
                  for k in (1,2,4)}
        high = sorted(set.union(*layers.values()))
        nodes = [[s*math.sqrt(sq) for s,sq in p] for p in high]
        mass = 2*math.pi**2
        for subset in (layers[1] | layers[4], layers[2]):
            low = [i for i,p in enumerate(high) if p in subset]
            r = {'id':'test','family':'embedded','domain':'sphere3','degree':7,
                 'points':48,'dimension':4,'quality':'PI','origin':'found',
                 'nodes':[p+[mass/48] for p in nodes],
                 'embedding':{'degree':5,'points':24,'quality':'PI','status':'found',
                              'weights':[[i,mass/24] for i in low]}}
            self.write(r)
            p = emb.certify(self.path)
            self.assertEqual(p.get('mode'),'joint-f4-sphere3-exact',p)
            self.assertLess(p['dist'],1e-12)
            self.save_certificate(r,p)
            _,data = emb.read_input(self.path)
            dom,n,X,W,ix,w,q,qlow = emb.validate_input(data)
            bad = sorted(set(ix[1:]) | {next(i for i in range(48) if i not in ix)})
            self.assertIsNone(f4_sphere3_witness(dom,n,X,W,bad,w,q,qlow))
            incorrect = list(w)
            incorrect[0] += Fraction(1,100000)
            self.assertIsNone(f4_sphere3_witness(dom,n,X,W,ix,incorrect,q,qlow))
            altered = [list(p) for p in X]
            altered[0][0] += Fraction(1,100000)
            self.assertIsNone(f4_sphere3_witness(dom,n,altered,W,ix,w,q,qlow))

    def test_exact_surface_orbit_witnesses(self):
        from itertools import permutations, product
        from embedding_surface_witness import witness

        def orbit(v):
            return {tuple(s*x for s,x in zip(sign,p))
                    for p in set(permutations(v))
                    for sign in product((-1,1), repeat=len(v))}

        # Independent Cartesian test inputs, rounded to decimal. The proof
        # reconstructs all exact signed squares and both normalized moments.
        a = orbit((1.,0.,0.,0.))
        c = orbit((.5,)*4)
        cases = [("sphere3",5,2*math.pi**2,
                  {p:1/24 for p in a|c}, {p:1/8 for p in a})]
        a = orbit((1.,0.,0.))
        b = orbit((math.sqrt(1/3),)*3)
        c = orbit((0.,math.sqrt(.5),math.sqrt(.5)))
        d = orbit((math.sqrt(1/11),math.sqrt(1/11),math.sqrt(9/11)))
        e = orbit((0.,math.sqrt(.5-math.sqrt(3)/6),math.sqrt(.5+math.sqrt(3)/6)))
        high = {p:w for group,w in ((a,4/315),(b,27/1280),
                                    (c,64/2835),(d,14641/725760)) for p in group}
        low = {p:w for group,w in ((a,1/105),(b,9/280),(e,1/35)) for p in group}
        cases.append(("sphere",11,4*math.pi,high,low))

        for dom,n,area,H,L in cases:
            nodes = sorted(H)
            shared = [[i,area*L[p]] for i,p in enumerate(nodes) if p in L]
            extras = [list(p)+[area*L[p]] for p in sorted(L.keys()-H.keys())]
            r = {'id':'test','family':'symmetric_embedded','domain':dom,
                 'degree':n,'points':len(H),'dimension':len(nodes[0]),'quality':'PI',
                 'origin':'found','nodes':[list(p)+[area*H[p]] for p in nodes],
                 'embedding':{'degree':n-2,'points':len(L),'status':'found',
                              'quality':'PI','weights':shared}}
            if extras:
                r['embedding']['extra_nodes'] = extras
            self.write(r)
            proof = emb.certify(self.path)
            self.assertEqual(proof.get('mode'), 'joint-surface-orbit-algebraic', proof)
            self.assertLess(proof['dist'], 1e-12)
            self.save_certificate(r,proof)
            _,data = emb.read_input(self.path)
            dom,n,X,W,ix,w,q,qlow = emb.validate_input(data)
            wrong = list(w)
            wrong[0] += Fraction(1,100000)
            self.assertIsNone(witness(dom,n,X,W,ix,wrong,q,qlow))
            altered = [list(row) for row in X]
            altered[0][0] += Fraction(1,100000)
            self.assertIsNone(witness(dom,n,altered,W,ix,w,q,qlow))
            wrong_shared = sorted(set(ix[1:]) | {next(i for i in range(len(W)) if i not in ix)})
            self.assertIsNone(witness(dom,n,X,W,wrong_shared,w,q,qlow))

    def test_interval_legendre_weight_extension(self):
        # The lower formula on four distinct rational nodes integrates
        # through degree three, but its fourth moment is different.
        X = [[Fraction(-1)], [Fraction(-1,2)], [Fraction(1,2)],
             [Fraction(1)], [Fraction(0)]]
        weights = [Fraction(1,9), Fraction(8,9), Fraction(8,9), Fraction(1,9)]
        proof = {"exist":{"dist":1e-16}}
        p = emb.interval_weights("interval",5,X,list(range(4)),weights,"PI",proof)
        self.assertEqual(p["mode"],"upper-box-lower-weights")
        self.assertLess(p["dist"],1e-10)
        # Exactness beyond the required lower degree still disqualifies.
        self.assertIsNone(emb.interval_weights("interval",4,X,list(range(4)),weights,"PI",proof))

    def test_exact_common_rational_witness_and_binding(self):
        rule = self.rule()
        self.write(rule)
        p = emb.certify(self.path)
        self.assertEqual(p['mode'],'joint-rational-witness')
        self.assertTrue(p['proved'])
        self.assertLess(p['dist'],1e-12)
        self.save_certificate(rule,p)
        rule['embedding']['weights'][0][1] = 2.00001
        self.write(rule)
        self.assertFalse(emb.valid_certificate(unpack_rule(rule),self.path))
        self.assertFalse(emb.certify(self.path)['proved'])

    def test_joint_nonrational_with_too_few_lower_weights(self):
        rule = self.rule(rational=False)
        self.assertLess(rule['embedding']['points'],emb.dimension('interval',1))
        self.write(rule)
        p = emb.certify(self.path)
        self.assertIn(p.get('mode'),('joint-krawczyk','joint-central-krawczyk'),p)
        self.assertLess(p['dist'],1e-12)
        self.save_certificate(rule,p)
        # A separate high certificate cannot establish a compact lower rule.
        rule['family'] = 'ordinary'
        self.write(rule)
        self.assertFalse(emb.certify(self.path,joint=False)['proved'])
        rule['nodes'][1][0] = 1e-5
        self.write(rule)
        self.assertFalse(emb.valid_certificate(unpack_rule(rule),self.path))

    def test_interval_linear_extension_of_real_high_certificate(self):
        rule = self.rule(rational=False,support=2,family='ordinary')
        self.write(rule)
        proof = vr.check_rule(str(self.path))
        proof['ok_stored'],proof['ok_exist'] = vr.verdict(proof)
        self.assertTrue(proof['ok_exist'])
        high_path = self.path.with_suffix('.proof')
        high_path.write_text(json.dumps(proof),encoding='utf8')
        p = emb.certify(self.path)
        self.assertEqual(p.get('mode'),'upper-box-lower-weights',p)
        self.assertLess(p['dist'],1e-11)
        self.save_certificate(rule,p)
        proof['exist']['dist'] *= 1e6
        high_path.write_text(json.dumps(proof),encoding='utf8')
        self.assertFalse(emb.valid_certificate(unpack_rule(rule),self.path))
        proof['sha'] = 'wrong'
        high_path.write_text(json.dumps(proof),encoding='utf8')
        self.assertFalse(emb.certify(self.path,joint=False)['proved'])

    def test_invalid_subset_or_quality(self):
        for mutate in (
                lambda r:r['embedding'].update(degree=2),
                lambda r:r['embedding'].update(weights=[[0,1],[0,1]],points=2),
                lambda r:r['embedding'].update(weights=[[0,-1],[2,3]],points=2,quality='NI'),
                lambda r:r['embedding'].update(weights=[[3,2]])):
            rule = self.rule()
            mutate(rule)
            self.write(rule)
            self.assertFalse(emb.certify(self.path)['proved'])

    def test_surface_joint_proofs(self):
        for d,dom in ((3,'sphere'),(4,'sphere3')):
            with self.subTest(dom=dom):
                v = 4*math.pi if d==3 else 2*math.pi**2
                r = {'id':'test','family':'embedded','domain':dom,'degree':3,
                     'dimension':d,'points':2*d,'quality':'PI','origin':'found',
                     'nodes':[[s*int(i==j) for i in range(d)]+[v/(2*d)]
                              for j in range(d) for s in (-1,1)],
                     'embedding':{'degree':1,'points':2,'quality':'PI','status':'found',
                                  'weights':[[0,v/2],[1,v/2]]}}
                self.write(r)
                p = emb.certify(self.path)
                self.assertEqual(p.get('mode'),'joint-surface-krawczyk',p)
                self.assertTrue(p['antipodal'])
                self.save_certificate(r,p)

    def test_interpolatory_exact_mode_is_accepted(self):
        # The mode is produced by exact_interpolatory (no upper proof file).
        r = self.rule()
        self.write(r)
        p = dict(emb.certify(self.path))
        self.assertTrue(p.get('proved'),p)
        p['mode'] = 'interpolatory-exact'
        self.save_certificate(r,p)
        p['proof_sha'] = 'x'
        r['embedding']['certificate'] = p
        self.write(r)
        self.assertFalse(emb.valid_certificate(unpack_rule(r),self.path))

    def test_invalid_cached_certificates_and_redundant_degree(self):
        r = self.rule()
        for certificate in (None,[],42,{'status':'proven','reason':[]},'fake'):
            r['embedding']['certificate'] = certificate
            self.write(r)
            self.assertFalse(emb.valid_certificate(unpack_rule(r),self.path))
        # The lower Simpson formula is itself cubic-exact, so cannot form
        # the requested d-2/d pair even though its support is a subset.
        r = {'id':'test','family':'embedded','domain':'interval','degree':3,
             'dimension':1,'points':5,'quality':'PI','origin':'found',
             'nodes':[[-1,1/6],[-.5,2/3],[0,1/3],[.5,2/3],[1,1/6]],
             'embedding':{'degree':1,'points':3,'quality':'PI','status':'found',
                          'weights':[[0,1/3],[2,4/3],[4,1/3]]}}
        self.write(r)
        self.assertFalse(emb.certify(self.path)['proved'])

    def partial_rule(self,rational=True,family='embedded'):
        rule = self.rule(rational=rational,family=family)
        x = -rule['nodes'][0][0]
        # Degree one on two nodes: reuse the negative upper node, while
        # the positive node 1/2 is exclusive to the lower formula.
        rule['embedding'] = {'degree':1,'points':2,'quality':'PI','status':'found',
                             'weights':[[0,2/(1+2*x)]],
                             'extra_nodes':[[.5,2*x/(.5+x)]]}
        return rule

    def test_partial_rational_and_joint_nonlinear(self):
        for rational,mode in ((True,'joint-rational-witness'),(False,'joint-krawczyk')):
            with self.subTest(mode=mode):
                rule = self.partial_rule(rational=rational)
                self.write(rule)
                p = emb.certify(self.path)
                self.assertEqual(p.get('mode'),mode,p)
                self.assertTrue(p['proved'])
                self.save_certificate(rule,p)
                rule['embedding']['extra_nodes'][0][0]=.50001
                self.write(rule)
                self.assertFalse(emb.valid_certificate(unpack_rule(rule),self.path))
                self.assertFalse(emb.certify(self.path)['proved'])

    def test_partial_interval_weight_extension(self):
        rule = self.partial_rule(rational=False,family='ordinary')
        self.write(rule)
        proof = vr.check_rule(str(self.path))
        proof['ok_stored'],proof['ok_exist'] = vr.verdict(proof)
        self.assertTrue(proof['ok_exist'])
        self.path.with_suffix('.proof').write_text(json.dumps(proof),encoding='utf8')
        p = emb.certify(self.path,joint=False)
        self.assertEqual(p.get('mode'),'upper-box-lower-weights',p)
        self.save_certificate(rule,p)

    def test_ordinary_pair_can_have_positive_high_and_signed_low(self):
        rule = self.rule(family='ordinary')
        rule['embedding'] = {'degree':1,'points':2,'quality':'NI','status':'found',
                             'weights':[[2,-2]],'extra_nodes':[[.5,4]]}
        self.write(rule)
        p = emb.certify(self.path)
        self.assertEqual(p.get('mode'),'joint-rational-witness',p)
        self.assertTrue(p['proved'])
        rule['family'] = 'embedded'
        self.write(rule)
        self.assertFalse(emb.certify(self.path)['proved'])

    def test_partial_wrong_count_overlap_and_weight(self):
        for mutate in (
                lambda r:r['embedding'].update(points=3,extra_nodes=[[.5,1],[.25,1]]),
                lambda r:r['embedding'].update(extra_nodes=[[0,1.3]]),
                lambda r:r['embedding'].update(extra_nodes=[[.5,0]]),
                lambda r:r['embedding'].update(weights=[],extra_nodes=[[.5,1],[-.5,1]])):
            rule=self.partial_rule()
            mutate(rule)
            self.write(rule)
            self.assertFalse(emb.certify(self.path)['proved'])

    def test_exact_moments_cover_all_reference_domains(self):
        volumes = {
            'interval':(2,0),'triangle':(Fraction(1,2),0),'square':(4,0),
            'disk':(1,1),'sphere':(4,1),'torus':(8,2),'tetra':(Fraction(1,6),0),
            'cube':(8,0),'pyramid':(Fraction(4,3),0),'prism':(1,0),
            'cone':(Fraction(1,3),1),'cylinder':(2,1),'shell':(Fraction(7,6),1),
            'ball':(Fraction(4,3),1),'hypersphere':(2,2),'sphere3':(2,2),
            'pentatope':(Fraction(1,24),0),'tesseract':(16,0),'hyperball':(Fraction(1,2),2),
        }
        from build_atlas import monomials
        for dom,(volume,power) in volumes.items():
            with self.subTest(dom=dom):
                self.assertEqual(emb.moment(dom,(0,)*emb.DIM[dom]),(volume,power))
                # Independently compare every moment through degree 4 with
                # the website's existing moment formula implementation.
                exps,targets = monomials('sphere3' if dom=='hypersphere' else dom,4)
                for e,t in zip(exps,targets):
                    q,k = emb.moment(dom,tuple(map(int,e)))
                    self.assertAlmostEqual(float(q)*math.pi**k,t,places=11)
                self.assertEqual(len(emb.indices(dom,4,independent=True)),
                                 emb.dimension(dom,4,independent=True))


if __name__ == '__main__':
    unittest.main()
