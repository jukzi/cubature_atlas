"""Numerical reconstruction metrics for every canonical domain."""
import contextlib
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.special import roots_jacobi, roots_legendre
from scipy.linalg import svdvals

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from add_interpolation import (DIM, BOX, SURFACE, evaluation_matrix, space_dimension,
    interpolation_metrics, singular_values, replace_interpolation, main, Unavailable)
from rule_io import content_sha


def product_rule(axes):
    nodes = np.array(list(itertools.product(*(a[0] for a in axes))))
    weights = np.prod(np.array(list(itertools.product(*(a[1] for a in axes)))),axis=1)
    return nodes,weights


def jac01(n,a,b=0):
    x,w=roots_jacobi(n,a,b)
    return (x+1)/2,w/2**(a+b+1)


def simplex_rule(d,n):
    t,w=product_rule([jac01(n,i) for i in range(d)])
    x=t.copy()
    for i in range(d):
        x[:,i] *= np.prod(1-t[:,i+1:],axis=1)
    return x,w


def sphere_rule(d,n):
    if d==2:
        t=np.arange(4*n)*2*np.pi/(4*n)
        return np.c_[np.cos(t),np.sin(t)],np.full(len(t),2*np.pi/len(t))
    x,w=sphere_rule(d-1,n)
    t,v=roots_jacobi(n,(d-3)/2,(d-3)/2)
    return np.vstack([np.c_[x*np.sqrt(1-z*z),np.full(len(x),z)] for z in t]), np.concatenate([w*a for a in v])


def reference_rule(domain,n):
    d=DIM[domain]
    if domain in BOX:
        return product_rule([roots_legendre(n)]*d)
    if domain.endswith('_gauss'):
        return product_rule([np.polynomial.hermite.hermgauss(n+4)]*d)
    if domain in ('triangle','tetra','pentatope'):
        return simplex_rule(d,n)
    if domain=='prism':
        x,w=simplex_rule(2,n)
        t,v=roots_legendre(n)
        return np.vstack([np.c_[x,np.full(len(x),z)] for z in t]),np.concatenate([w*a for a in v])
    if domain=='pyramid':
        x,w=product_rule([roots_legendre(n)]*2)
        t,v=jac01(n,2)
        return np.vstack([np.c_[x*(1-z),np.full(len(x),z)] for z in t]),np.concatenate([w*a for a in v])
    if domain in SURFACE:
        return sphere_rule(d,n)
    if domain == 'shell':
        x,w=sphere_rule(3,n)
        t,v=roots_legendre(n)
        r=(3+t)/4
        return np.vstack([x*a for a in r]),np.concatenate([w*b*a*a/4 for a,b in zip(r,v)])
    if domain == 'cylinder':
        x,w=reference_rule('disk',n)
        t,v=roots_legendre(n)
        return np.vstack([np.c_[x,np.full(len(x),z)] for z in t]),np.concatenate([w*a for a in v])
    if domain == 'cone':
        x,w=reference_rule('disk',n)
        t,v=jac01(n,0,2)
        return np.vstack([np.c_[x*z,np.full(len(x),z)] for z in t]),np.concatenate([w*a for a in v])
    if domain == 'torus':
        u,v=np.meshgrid(np.arange(4*n)*2*np.pi/(4*n),np.arange(4*n)*2*np.pi/(4*n))
        rho=2+np.cos(v)
        x=np.c_[(rho*np.cos(u)).ravel(),(rho*np.sin(u)).ravel(),np.sin(v).ravel()]
        return x,rho.ravel()*(2*np.pi/(4*n))**2
    x,w=sphere_rule(d,n)
    t,v=jac01(n,0,d/2-1)
    return np.vstack([x*np.sqrt(z) for z in t]),np.concatenate([w*a/2 for a in v])


class InterpolationTest(unittest.TestCase):
    def test_orthonormal_every_domain(self):
        for domain in DIM:
            with self.subTest(domain=domain):
                x,w=reference_rule(domain,6)
                A=evaluation_matrix(domain,4,x)
                self.assertEqual(A.shape,(len(w),space_dimension(domain,4)))
                np.testing.assert_allclose(A.T@(w[:,None]*A),np.eye(A.shape[1]),atol=3e-12 if domain in ('shell','torus','cone','cylinder') else 2e-13,rtol=0)

    def test_stable_round_volume_bases(self):
        from add_interpolation import general_basis
        for domain in ('cone','cylinder','shell'):
            with self.subTest(domain=domain):
                x,w = reference_rule(domain,10)
                A = evaluation_matrix(domain,8,x)
                np.testing.assert_allclose(A.T@(w[:,None]*A),
                    np.eye(A.shape[1]),atol=2e-12,rtol=0)
                # The old low-degree orthonormal basis spans the same
                # space; changing it must not change singular values.
                sample=x[::17]
                np.testing.assert_allclose(
                    svdvals(evaluation_matrix(domain,4,sample)),
                    svdvals(general_basis(domain,4,sample)),rtol=5e-10,atol=2e-10)
        # Homogenization remains polynomial and finite at the cone apex.
        points=np.array([[0.,0.,0.],[.2,.1,.3],[.4,0.,.9]])
        values=evaluation_matrix('cone',26,points)
        self.assertEqual(values.shape,(3,space_dimension('cone',26)))
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertAlmostEqual(values[0,0],math.sqrt(3/math.pi))

    def test_new_domain_dimensions_and_rank(self):
        self.assertEqual(space_dimension('torus',4),34)
        self.assertEqual(space_dimension('torus',5),52)
        for domain in ('shell','torus','cylinder','cone'):
            x,w=reference_rule(domain,2)
            metrics=interpolation_metrics(domain,x[:4],10**8)
            self.assertTrue(metrics['degree']>=0)
            self.assertTrue(metrics['condition']>=1)

    def test_gauss(self):
        for n in (1,2,8,50):
            x,w=roots_legendre(n)
            r=interpolation_metrics('interval',x[:,None],10**8)
            self.assertEqual(r['degree'],n-1)
            self.assertAlmostEqual(r['condition'],math.sqrt(max(w)/min(w)),places=10)

    def test_rank_deficient_and_tensor(self):
        x=np.c_[np.linspace(-1,1,6),np.zeros(6)]
        self.assertEqual(interpolation_metrics('square',x,10**8),{'degree':0,'condition':1.})
        x,_=product_rule([roots_legendre(3),roots_legendre(4)])
        self.assertEqual(interpolation_metrics('square',x,10**8)['degree'],2)
        x=np.c_[np.zeros(6),np.cos(np.arange(6)*np.pi/3),np.sin(np.arange(6)*np.pi/3)]
        self.assertEqual(interpolation_metrics('sphere',x,10**8)['degree'],0)

    def test_simplex_and_sphere(self):
        triangle=np.array([[0,0],[1,0],[0,1]],float)
        self.assertEqual(interpolation_metrics('triangle',triangle,10**8)['degree'],1)
        sphere=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],float)/np.sqrt(3)
        r=interpolation_metrics('sphere',sphere,10**8)
        self.assertEqual(r['degree'],1)
        self.assertAlmostEqual(r['condition'],1.,places=12)
        hyper=np.vstack((np.eye(4),-np.eye(4)))
        r=interpolation_metrics('hypersphere',hyper,10**8)
        self.assertEqual(r['degree'],1)
        self.assertAlmostEqual(r['condition'],1.,places=12)

    def test_qr_streaming(self):
        x=np.random.default_rng(42).uniform(-1,1,(200,2))
        dense=singular_values('square',2,x,10**8)
        stream=singular_values('square',2,x,12000)
        np.testing.assert_allclose(dense,stream,rtol=1e-13,atol=1e-13)
        with self.assertRaises(Unavailable):
            singular_values('square',2,x,1)

    def test_exact_reflection_character_blocks(self):
        for domain in ('interval','square','cube','pyramid','prism','sphere','disk',
                       'ball','hyperball','hypersphere','tesseract','triangle','tetra','pentatope'):
            with self.subTest(domain=domain):
                rng=np.random.default_rng(42)
                d=DIM[domain]
                x=rng.uniform(.1,.3,(20,d))
                if domain in SURFACE:
                    x /= np.linalg.norm(x,axis=1)[:,None]
                if domain in ('triangle','tetra','pentatope','prism'):
                    y=x.copy(); y[:,0],y[:,1]=x[:,1],x[:,0]
                    x=np.vstack((x,y))
                elif domain=='pyramid':
                    x=np.vstack((x,x*np.array([-1,-1,1]),x*np.array([-1,1,1]),
                                 x*np.array([1,-1,1])))
                else:
                    # Central inversion without individual mirrors.
                    x=np.vstack((x,-x))
                q=3
                if space_dimension(domain,q)>len(x):
                    q=2
                dense=svdvals(evaluation_matrix(domain,q,x))
                reduced=singular_values(domain,q,x,10**8)
                np.testing.assert_allclose(dense,reduced,rtol=2e-12,atol=2e-12)

    def test_metadata_preserves_exact_tokens(self):
        original='{"id":"CA-I1-1-1-PI-X","domain":"interval","degree":1,"quality":"PI", "source":{"text":"braces } and interpolation"},"nodes":[[0.0000,2.00e0]],"dimension":1,"points":1}\r\n '
        metrics={'degree':0,'condition':1.}
        modified=replace_interpolation(original,metrics)
        self.assertEqual(content_sha(original),content_sha(modified))
        self.assertIn('[0.0000,2.00e0]',modified)
        data=json.loads(modified); self.assertEqual(data.pop('interpolation'),metrics)
        self.assertEqual(data,json.loads(original))
        self.assertEqual(replace_interpolation(modified,metrics),modified)
        self.assertEqual(json.loads(replace_interpolation(modified,{'degree':1,'condition':2.}))['interpolation']['degree'],1)

    def test_known_measurement_requires_exact_node_and_proof_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            path=root/'rules'/'CA-I1-1-1-PI-X.json'
            path.parent.mkdir()
            raw='{"id":"CA-I1-1-1-PI-X","domain":"interval","quality":"PI","degree":1,"points":1,"dimension":1,"nodes":[[0.0,2.000]]}\n'
            path.write_text(raw)
            proof={'id':'CA-I1-1-1-PI-X','sha':content_sha(raw),'ok_stored':True,'ok_exist':True}
            sidecar=path.with_suffix('.proof')
            sidecar.write_text(json.dumps(proof))
            manifest=root/'known.json'
            entry={'id':proof['id'],'core_sha':proof['sha'],
                   'node_sha256':hashlib.sha256(np.array([[0.]],dtype='<f8').tobytes()).hexdigest(),
                   'interpolation':{'degree':0,'condition':1.}}
            manifest.write_text(json.dumps({'rules/'+path.name:entry}))
            args=['--root',str(root),'--known-metrics',str(manifest),'--known-only']
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args),0)
            self.assertEqual(json.loads(path.read_text())['interpolation'],entry['interpolation'])
            self.assertEqual(content_sha(path.read_text()),proof['sha'])
            self.assertEqual(json.loads(sidecar.read_text()),proof)
            path.write_text(raw)
            entry['node_sha256']='bad'
            manifest.write_text(json.dumps({'rules/'+path.name:entry}))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args),1)
            self.assertEqual(path.read_text(),raw)

    def test_cli_is_atomic_and_resumable(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'CA-I1-1-1-PI-X.json'
            original='{"id":"CA-I1-1-1-PI-X","domain":"interval","quality":"PI","degree":1,"points":1,"dimension":1,"nodes":[[0.0,2.000]]}\n'
            path.write_text(original)
            proof=path.with_suffix('.proof')
            proof_data={'id':'CA-I1-1-1-PI-X','sha':content_sha(original),'ok_stored':True,'ok_exist':True}
            proof.write_text(json.dumps(proof_data))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(path),'--dry-run']),0)
                self.assertEqual(path.read_text(),original)
                self.assertEqual(main([str(path)]),0)
                updated=path.read_text()
                self.assertEqual(main([str(path)]),0)
            self.assertEqual(path.read_text(),updated)
            self.assertEqual(content_sha(updated),proof_data['sha'])
            self.assertEqual(json.loads(updated)['interpolation'],{'degree':0,'condition':1.})
            self.assertEqual(json.loads(proof.read_text()),proof_data)
            proof.unlink()
            report=Path(temp)/'status.jsonl'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(path),'--force','--report',str(report)]),1)
            self.assertEqual(path.read_text(),updated)
            self.assertEqual(json.loads(report.read_text())['status'],'invalid')
            proof.write_text(json.dumps(proof_data))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--retry-report',str(report),'--force','--report',str(report)]),0)
            self.assertEqual(json.loads(report.read_text().splitlines()[-1])['status'],'computed')


if __name__=='__main__':
    unittest.main()
