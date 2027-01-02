"""Exact Gaussian sign-orbit certificates: normal proof dispatch and fail-closed checks."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import unittest

from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import gaussian_sign_orbit_proof as proof
import gauss_weight_proof
import verify_rigorous


def orbit(coords, weight):
    return {'squared_coordinates': [list(map(str, pair)) for pair in coords],
            'normalized_weight': str(weight)}


def gaussian_product():
    return {'radicand': 2, 'sign_orbits': [orbit([(Fraction(1,2),0)]*2, Fraction(1,4))]}


def icosahedral_example():
    """Three nontrivial radial shells, exact degree nine, 45 nodes.

    This is test data, not a stored Atlas rule. The verifier uses no identity,
    family, or analytic assumption about icosahedral symmetry.
    """
    f = Fraction
    witness = {'radicand': 5, 'sign_orbits': [orbit([(0,0)]*3, f(28,135))]}
    for r, s, w in [(f(3,4),f(3,20),f(25,432)),(f(15,4),f(3,4),f(1,2160)),
                    (f(9,4),f(-3,4),f(1,216))]:
        x = [(0,0),(r,-s),(r,s)]
        witness['sign_orbits'].extend(orbit(x[i:]+x[:i],w) for i in range(3))
    witness['sign_orbits'].append(orbit([(f(3,2),0)]*3, f(1,216)))
    return witness


def decimal_nodes(witness, d):
    """Independently expand witness data into rounded stored decimal numbers."""
    ctx.prec = 200
    def rat(x):
        f = Fraction(x)
        return arb(f.numerator)/f.denominator
    D = arb(witness['radicand']).sqrt()
    vol = arb.pi()**(arb(d)/2)
    rows = []
    for o in witness['sign_orbits']:
        squared = [rat(a)+rat(b)*D for a,b in o['squared_coordinates']]
        xs = [x.sqrt() for x in squared]
        for signs in product(*[(1,) if x == 0 else (-1,1) for x in squared]):
            rows.append([float(s*x) for s,x in zip(signs,xs)]+[float(rat(o['normalized_weight'])*vol)])
    X = [[Fraction(str(v)) for v in row[:-1]] for row in rows]
    W = [Fraction(str(row[-1])) for row in rows]
    return X, W


class GaussianSignOrbitWitnessTests(unittest.TestCase):
    def test_exact_rational_product(self):
        witness = gaussian_product()
        X,W = decimal_nodes(witness,2)
        result, reason = proof.prove(3,2,X,W,witness)
        self.assertIsNone(reason)
        self.assertEqual(result['mode'], proof.MODE)
        self.assertEqual(result['quality_proved'], 'PI')
        self.assertLess(result['dist'], 1e-14)

    def test_signed_exact_witness(self):
        witness = {'radicand': 3, 'sign_orbits': [orbit([(0,0)],2), orbit([(1,0)],Fraction(-1,2))]}
        X,W = decimal_nodes(witness,1)
        result, reason = proof.prove(1,1,X,W,witness)
        self.assertIsNone(reason)
        self.assertEqual(result['quality_proved'],'NI')
        self.assertTrue(result['neg'])
        self.assertFalse(result['pos'])

    def test_quadratic_field_normal_strict_dispatch(self):
        witness = icosahedral_example()
        X,W = decimal_nodes(witness,3)
        nodes = [list(map(float,x))+[float(w)] for x,w in zip(X,W)]
        rule = dict(id='test-45', family='test',domain='space_gauss',dimension=3,degree=9,
                    points=45,quality='PI',status='found',nodes=nodes,gaussian_sign_orbit_witness=witness)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'candidate.json'
            path.write_text(json.dumps(rule))
            result = verify_rigorous.check_rule(path)
            self.assertTrue(result['stored']['res_ok'])
            self.assertTrue(result['exist']['proved'])
            self.assertEqual(result['exist']['mode'],proof.MODE)
            self.assertEqual(result['exist']['equations'],220)
            self.assertLess(result['exist']['dist'],1e-14)
            # Even explicit null is an invalid requested certificate, not an
            # instruction to silently use a different proof.
            rule['gaussian_sign_orbit_witness'] = None
            path.write_text(json.dumps(rule))
            result = verify_rigorous.check_rule(path)
            self.assertFalse(result['exist']['proved'])

    def test_certificate_bound_to_proof_hash(self):
        from rule_io import content_sha
        from prepare_pr_rules import has_matching_proof
        from verify_embedding import read_input, checked_upper
        witness = gaussian_product()
        X,W = decimal_nodes(witness,2)
        rule = dict(id='test-4',family='test',domain='plane_gauss',dimension=2,degree=3,
                    points=4,quality='PI',status='proven',
                    nodes=[list(map(float,x))+[float(w)] for x,w in zip(X,W)])
        original = content_sha(json.dumps(rule))
        rule['gaussian_sign_orbit_witness'] = witness
        correct = content_sha(json.dumps(rule))
        self.assertNotEqual(original,correct)
        self.assertEqual(content_sha(json.dumps(rule,sort_keys=True)),correct)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'candidate.json'
            path.write_text(json.dumps(rule))
            result = verify_rigorous.check_rule(path)
            result.update(ok_stored=True,ok_exist=True)
            path.with_suffix('.proof').write_text(json.dumps(result))
            self.assertTrue(has_matching_proof(path))
            self.assertTrue(checked_upper(read_input(path)[1],result))
            changed = deepcopy(rule)
            changed['gaussian_sign_orbit_witness']['radicand']='2'
            self.assertNotEqual(content_sha(json.dumps(changed)),correct)
            path.write_text(json.dumps(changed))
            self.assertFalse(has_matching_proof(path))
            self.assertFalse(checked_upper(read_input(path)[1],result))
            changed = deepcopy(rule)
            changed['gaussian_sign_orbit_witness']['sign_orbits'][0]['squared_coordinates'][0][1]=0
            self.assertNotEqual(content_sha(json.dumps(changed)),correct)
            path.write_text(json.dumps(changed))
            self.assertFalse(has_matching_proof(path))
            del rule['gaussian_sign_orbit_witness']
            path.write_text(json.dumps(rule))
            self.assertFalse(has_matching_proof(path))

    def test_wrong_exact_moments_degree_and_weight(self):
        witness = icosahedral_example()
        X,W = decimal_nodes(witness,3)
        self.assertIsNone(proof.prove(10,3,X,W,witness)[0])
        tampered = deepcopy(witness)
        tampered['sign_orbits'][0]['normalized_weight'] = '1/5'
        self.assertIsNone(proof.prove(9,3,X,W,tampered)[0])
        tampered = deepcopy(witness)
        tampered['sign_orbits'][1]['squared_coordinates'][0] = ['0','1']
        self.assertIsNone(proof.prove(9,3,X,W,tampered)[0])

    def test_tampered_stored_coordinates_and_weights(self):
        witness = gaussian_product()
        X,W = decimal_nodes(witness,2)
        # Alter stored numbers by more than the rigorous matching tolerance,
        # but less than the floating residual tolerance. The mandatory stored
        # check still passes; the exact matched witness must not.
        changed = deepcopy(W)
        changed[0] += Fraction(2,10**12)
        stored, exist = gauss_weight_proof.check('plane_gauss',3,X,changed,witness)
        self.assertTrue(stored['res_ok'])
        self.assertFalse(exist['proved'])
        self.assertIn('match',exist['reason'])
        changed_x = deepcopy(X)
        changed_x[0][0] += Fraction(2,10**12)
        stored, exist = gauss_weight_proof.check('plane_gauss',3,changed_x,W,witness)
        self.assertTrue(stored['res_ok'])
        self.assertFalse(exist['proved'])
        self.assertIn('match',exist['reason'])
        self.assertIsNone(proof.prove(3,2,X,[-W[0]]+W[1:],witness)[0])
        # The stored check is never bypassed by a valid witness.
        changed[0] += Fraction(1,10)
        stored,exist = gauss_weight_proof.check('plane_gauss',3,X,changed,witness)
        self.assertFalse(stored['res_ok'])
        self.assertFalse(exist['proved'])

    def test_duplicate_and_missing_support(self):
        witness = icosahedral_example()
        X,W = decimal_nodes(witness,3)
        duplicate = deepcopy(witness)
        duplicate['sign_orbits'].append(duplicate['sign_orbits'][0])
        self.assertIsNone(proof.prove(9,3,X,W,duplicate)[0])
        missing = deepcopy(witness)
        missing['sign_orbits'].pop()
        self.assertIsNone(proof.prove(9,3,X,W,missing)[0])
        self.assertIsNone(proof.prove(9,3,X[:-1],W[:-1],witness)[0])
        X[-1] = X[-2]
        self.assertIsNone(proof.prove(9,3,X,W,witness)[0])

    def test_malformed_witness_fails_closed(self):
        witness = gaussian_product()
        X,W = decimal_nodes(witness,2)
        for bad in [None,22,['wrong'],{},dict(witness, tolerance='1'),dict(witness,radicand=True),
                    dict(witness,radicand=4),dict(witness,radicand=1000001),
                    dict(witness,radicand='2')]:
            with self.subTest(witness=bad):
                self.assertIsNone(proof.prove(3,2,X,W,bad)[0])
        for value in ['1/0','nan','1e-3','9'*101,0,True,{},'--1']:
            bad = deepcopy(witness)
            bad['sign_orbits'][0]['normalized_weight'] = value
            with self.subTest(weight=value):
                self.assertIsNone(proof.prove(3,2,X,W,bad)[0])
        bad = deepcopy(witness)
        bad['sign_orbits'][0]['squared_coordinates'][0] = ['1','-2']
        self.assertIsNone(proof.prove(3,2,X,W,bad)[0])
        bad = deepcopy(witness)
        bad['sign_orbits'][0]['squared_coordinates'].pop()
        self.assertIsNone(proof.prove(3,2,X,W,bad)[0])


if __name__ == '__main__':
    unittest.main()
