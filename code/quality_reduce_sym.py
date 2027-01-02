"""Unrestricted whole-orbit elimination, classified only after convergence.

The coordinates in each orbit's affine stabilizer space and its total mass
are independent real variables, including ambient coordinates on surfaces.
No sign or containment constraint is present in the residual, LM, or polish.
"""
import argparse
from dataclasses import dataclass
import itertools
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import atlas_symmetry as symmetry
import build_atlas as atlas
import cubature_generic as cg
from rule_paths import resolve_negative_rule_path
from rule_io import load_rule, write_rule
from search_memory import dense_element_budget
from atlas_kernels import legendre as legendre_tables
from gaussian_search import hermite as _hermite
hermite = njit(cache=True)(_hermite)

SUPPORTED_DOMAINS = frozenset(atlas.DIM) - {'interval', 'line_gauss'}
FAMILIES = {'PI': ('minimal_fully_symmetric', 'MSYM'),
            **{q: ('symmetric_pointcount_for_degree_n_' + q, 'SMPCPO' if q == 'PO' else 'SMPC')
               for q in ('PO', 'NI', 'NO')}}
SIMPLEX = {'triangle', 'tetra', 'pentatope'}
BOXS = {'square', 'cube', 'tesseract'}
SPHERES = {'sphere', 'sphere3'}
AXIAL = {'cylinder', 'cone', 'torus'}
ROUND2 = {'disk', 'plane_gauss'}


def affine_group(domain, rule):
    """Use the Atlas's full group, or its D2 convention in aligned coordinates."""
    d = atlas.DIM[domain]
    frame = np.eye(d)
    if domain in ROUND2 | AXIAL:
        maps = symmetry.symmetry_maps(rule)
        refs = [g for g in maps if np.linalg.det(g[:2, :2]) < 0 and
                (d == 2 or g[2, 2] > 0)]
        if refs:
            vals, vecs = np.linalg.eigh(refs[0][:2, :2])
            axis = vecs[:, np.argmax(vals)]
            frame[:2, :2] = np.column_stack((axis, [-axis[1], axis[0]]))
        elif np.max(np.linalg.norm(np.asarray(rule['nodes'])[:, :2], axis=1)) > 1e-12:
            raise ValueError('no vertical reflection axis in the source')
        # An even dihedral group contains these two perpendicular mirrors.
        signs = list(itertools.product((-1., 1.), repeat=d))
        if domain == 'cone':
            signs = [s for s in signs if s[2] == 1]
        return [cg.AffineTransform(np.diag(s), np.zeros(d)) for s in signs], frame
    # Derive exact affine maps from authoritative stock domain maps, also in 4D.
    probes = np.vstack([np.zeros(d), np.eye(d)])
    group = []
    for g in symmetry.domain_maps(domain):
        x = symmetry.map_nodes(domain, g, probes)
        group.append(cg.AffineTransform((x[1:]-x[0]).T, x[0]))
    return group, frame


def images(group, point):
    return np.array([g.linear @ point + g.translation for g in group])


def unique_images(group, point, tol=1e-8):
    return np.asarray(cg._distinct_images(images(group, point), tol))


@dataclass
class Orbit:
    size: int
    mass: float
    origin: np.ndarray
    basis: np.ndarray
    coords: np.ndarray

    @property
    def dof(self):
        return len(self.coords)

    def decode(self, coords):
        return self.origin + self.basis @ coords, self.basis


def orbit_from_point(domain, group, point, size, mass):
    d = len(point)
    stabilizer = [g for g in group if np.linalg.norm(g.linear @ point + g.translation-point) < 1e-7]
    if not stabilizer:
        raise ValueError('source stabilizer is empty')
    A = np.vstack([g.linear-np.eye(d) for g in stabilizer])
    b = -np.concatenate([g.translation for g in stabilizer])
    _, s, V = np.linalg.svd(A, full_matrices=False)
    rank = int(np.sum(s>1e-9))
    B = V[rank:].T
    origin = np.linalg.lstsq(A,b,rcond=1e-9)[0] if rank else np.zeros(d)
    return Orbit(size,mass,origin,B,B.T@(point-origin))


def reconstruct(rule, group, frame):
    domain = rule['domain']
    X = np.asarray(rule['nodes'],float)@frame
    W = np.asarray(rule['weights'],float)/atlas.VOL[domain]
    tree = cKDTree(X)
    remaining = set(range(len(W)))
    out = []
    # Use source coordinates without changing source files. A reconstructed
    # orbit is checked for its original number of distinct images.
    while remaining:
        j = min(remaining)
        dist, idx = tree.query(unique_images(group,X[j]))
        idx = set(map(int,idx))
        if max(dist)>1e-6 or not idx <= remaining:
            raise ValueError('source cannot be partitioned into complete symmetry orbits')
        if np.ptp(W[list(idx)])>1e-7*max(np.max(np.abs(W)),1e-300):
            raise ValueError('different weights inside source orbit')
        o = orbit_from_point(domain,group,X[j],len(idx),float(W[list(idx)].sum()))
        if len(unique_images(group,o.decode(o.coords)[0])) != len(idx):
            raise ValueError('source orbit has ambiguous stabilizer')
        out.append(o)
        remaining -= idx
    return out


def permutations(ex, axes):
    if axes<2: return [tuple(ex)]
    return sorted({tuple(p)+tuple(ex[axes:]) for p in itertools.permutations(ex[:axes])})


@njit(cache=True)
def monomial_values(X, exps):
    n,d = X.shape
    k = len(exps)
    V = np.ones((k,n))
    G = np.zeros((d,k,n))
    for j in range(k):
        for i in range(n):
            for a in range(d):
                V[j,i] *= X[i,a]**exps[j,a]
            for a in range(d):
                if exps[j,a]:
                    v = float(exps[j,a])
                    for b in range(d):
                        v *= X[i,b]**(exps[j,b]-(a==b))
                    G[a,j,i] = v
    return V,G


@njit(cache=True)
def hermite_values(X, exps, p):
    H = hermite(X,p)
    n,d = X.shape
    k = len(exps)
    V = np.ones((k,n)); G = np.zeros((d,k,n))
    for j in range(k):
        for i in range(n):
            for a in range(d):
                V[j,i] *= H[i,a,exps[j,a]]
            for a in range(d):
                if exps[j,a]:
                    v=math.sqrt(2.*exps[j,a])
                    for b in range(d):
                        v*=H[i,b,exps[j,b]-(a==b)]
                    G[a,j,i]=v
    return V,G


class SignedBasis:
    """Reynolds-invariant Hermite products or analytic-moment-whitened polynomials.

    For surfaces a full-dimensional auxiliary measure defines the inner
    product but every ambient moment has its actual surface target. Loss of
    numerical rank is a technical failure, not a claim of infeasibility.
    """
    def __init__(self,domain,p):
        self.p=p; self.domain=domain
        d=atlas.DIM[domain]
        axes=0 if domain in ROUND2|AXIAL else 2 if domain=='pyramid' else d
        even=d-1 if domain in ('pyramid','cone') else d
        if math.comb(p+d,d)*(d+2)>dense_element_budget(copies=4):
            raise MemoryError('polynomial index table exceeds current RAM budget')
        es=[tuple(e) for e in cg.generate_multi_indices(d,p) if not any(t%2 for t in e[:even])]
        lookup={e:i for i,e in enumerate(es)}
        patterns=[e for e in es if e[:axes]==tuple(sorted(e[:axes]))]
        m,k=len(patterns),len(es)
        if max(k*k,m*k,math.comb(2*p+d,d)*(d+2))>dense_element_budget(copies=6):
            raise MemoryError('invariant basis exceeds current RAM budget')
        self.exps=np.array(es,dtype=np.int64)
        C=np.zeros((m,k))
        for i,e in enumerate(patterns):
            perm=permutations(e,axes)
            C[i,[lookup[v] for v in perm]]=1/math.sqrt(len(perm))
        self.gaussian=domain in atlas.GAUSSIAN
        self.scale=np.ones(d)
        if self.gaussian:
            self.T=C
            self.target=C[:,lookup[(0,)*d]]
        else:
            if domain=='torus': self.scale[:2]=3.
            e2,v2=atlas.monomials(domain,2*p)
            moments={tuple(e):float(v)/atlas.VOL[domain]/np.prod(self.scale**e)
                     for e,v in zip(e2,v2)}
            mu=np.array([moments[e] for e in es])
            # Surface measures are singular on ambient polynomials. Use the
            # ball (sphere) / unit cube in scaled coordinates (torus) as a
            # positive-volume inner product, but use the exact SURFACE target
            # in every ambient equation, including radial identities.
            gram_domain={'sphere':'ball','sphere3':'hyperball','torus':'cube'}.get(domain,domain)
            if gram_domain!=domain:
                ge,gv=atlas.monomials(gram_domain,2*p)
                gm={tuple(e):float(v)/atlas.VOL[gram_domain] for e,v in zip(ge,gv)}
            else: gm=moments
            M=np.array([[gm[tuple(a+b for a,b in zip(e,f))] for f in es] for e in es])
            gram=C@M@C.T
            E,U=np.linalg.eigh((gram+gram.T)/2)
            if E[0]<=1e-14*E[-1]:
                raise ValueError('analytic invariant moment Gram matrix is ill-conditioned')
            self.T=(U/np.sqrt(E)).T@C
            self.target=self.T@mu
        self.K=len(self.target)

    def evaluate(self,X):
        if self.gaussian: V,G=hermite_values(X,self.exps,self.p)
        else:
            V,G=monomial_values(X/self.scale,self.exps)
            G=G/self.scale[:,None,None]
        return self.T@V,np.stack([self.T@g for g in G])


class PolynomialBasis:
    def __init__(self,domain,p,group):
        d=atlas.DIM[domain]
        if math.comb(p+d,d)**2>dense_element_budget(copies=4):
            raise MemoryError('orthogonal basis exceeds current RAM budget')
        base=cg.SimplexBasis(d,p) if domain in SIMPLEX else cg.CubeBasis(d,p)
        self.basis=cg.SymmetricBasis(base,'full',group)
        self.target=self.basis.exact_moments
        self.K=len(self.target)

    def evaluate(self,X):
        return self.basis.evaluate_values_and_gradients(X)


class PrismBasis:
    def __init__(self,p):
        self.p=p
        if math.comb(p+2,2)**2>dense_element_budget(copies=4):
            raise MemoryError('prism invariant projection exceeds current RAM budget')
        self.base=cg.SimplexBasis(2,p)
        group=cg.build_symmetry_group('simplex',2,'full')
        self.basis=cg.SymmetricBasis(self.base,'full',group)
        degrees=np.array([sum(e) for e in self.base.multi_indices])
        P=self.basis._full_sparse_proj
        order=np.array([max(degrees[P.indices[P.indptr[i]:P.indptr[i+1]]]) for i in range(P.shape[0])])
        self.blocks=[(k,np.flatnonzero(order<=p-k)) for k in range(0,p+1,2)]
        self.target=np.concatenate([self.basis.exact_moments[ids] if k==0 else np.zeros(len(ids)) for k,ids in self.blocks])
        self.K=len(self.target)

    def evaluate(self,X):
        V,G=self.basis.evaluate_values_and_gradients(X[:,:2])
        L,D=legendre_tables(X[:,2],self.p,measure=1)
        out=[]; grad=[]
        for k,ids in self.blocks:
            out.append(V[ids]*L[k])
            grad.append(np.concatenate([G[:,ids,:]*L[k],(V[ids]*D[k])[None,:,:]],axis=0))
        return np.concatenate(out),np.concatenate(grad,axis=1)


def make_basis(domain,p,group):
    if domain in SIMPLEX|BOXS: return PolynomialBasis(domain,p,group)
    if domain=='prism': return PrismBasis(p)
    return SignedBasis(domain,p)


def pack(orbits):
    return np.concatenate([np.r_[o.coords,o.mass] for o in orbits])


def decode(orbits,u):
    points=[]; masses=[]; geometry=[]; starts=[]
    j=0
    for o in orbits:
        x,D=o.decode(u[j:j+o.dof]); points.append(x); geometry.append(D); starts.append(j)
        masses.append(u[j+o.dof]); j+=o.dof+1
    return np.array(points),np.array(masses),geometry,starts


def system(basis,orbits,u):
    X,W,D,starts=decode(orbits,u)
    V,G=basis.evaluate(X)
    r=V@W-basis.target
    J=np.empty((len(r),len(u)))
    for j,(o,start,M) in enumerate(zip(orbits,starts,D)):
        J[:,start:start+o.dof]=W[j]*(G[:,:,j].T@M)
        J[:,start+o.dof]=V[:,j]
    return r,J


def lm(basis,orbits,u,deadline,max_steps=100):
    """Marquardt-scaled geodesic-accelerated LM, real masses and coordinates.

    Directional second derivatives use a centered derivative of the analytic
    Jacobian. Geodesic acceleration is accepted only if its size is modest
    compared with the LM velocity; all acceptance uses pure moment cost.
    """
    if max(basis.K*len(u),min(basis.K,len(u))**2)>dense_element_budget(copies=8):
        raise MemoryError('LM matrix exceeds current RAM budget')
    lam=1e-3; r,J=system(basis,orbits,u)
    best=float(np.linalg.norm(r)); stall=0
    for step in range(max_steps):
        if time.monotonic()>=deadline or np.max(np.abs(r))<2e-14: break
        scale=np.sqrt(np.maximum(np.sum(J*J,axis=0),1e-16))
        A=J/scale
        # Solve the smaller of the row and column normal equations.
        dual=A.shape[0]<A.shape[1]
        H=A@A.T if dual else A.T@A
        ok=False
        for trial in range(6):
            if time.monotonic()>=deadline: break
            try:
                fac=cho_factor(H+lam*np.eye(len(H)),check_finite=False)
                def solve(rhs):
                    if dual: return (A.T@cho_solve(fac,rhs,check_finite=False))/scale
                    return cho_solve(fac,A.T@rhs,check_finite=False)/scale
                vel=solve(-r)
                if not np.all(np.isfinite(vel)): break
                h=1e-3/max(1.,np.linalg.norm(vel))
                _,jp=system(basis,orbits,u+h*vel)
                _,jm=system(basis,orbits,u-h*vel)
                acc=solve(-((jp-jm)@vel)/(2*h))
                v=vel+.5*acc if np.linalg.norm(acc*scale)<=.75*np.linalg.norm(vel*scale) else vel
                cand=u+v
                rr,jj=system(basis,orbits,cand)
                norm=float(np.linalg.norm(rr))
                if np.isfinite(norm) and norm<best:
                    stall=stall+1 if norm>best*.999 else 0
                    best=norm; u,r,J=cand,rr,jj
                    lam=max(1e-13,lam*.35); ok=True; break
            except (ValueError,np.linalg.LinAlgError,FloatingPointError,OverflowError):
                pass
            lam*=8
        if not ok or stall>=10: break
    return u,float(np.max(np.abs(r)))


def expand(domain,group,frame,orbits,u):
    X,W,_,_=decode(orbits,u)
    A=[];B=[]
    for o,x,w in zip(orbits,X,W):
        pts=unique_images(group,x)
        if len(pts)!=o.size: return None
        A.extend(pts); B.extend([w*atlas.VOL[domain]/o.size]*o.size)
    X=np.asarray(A)@frame.T; W=np.asarray(B)
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(W)) or np.any(W==0.): return None
    if len(W)>1 and cKDTree(X).query(X,k=2)[0][:,1].min()<1e-8: return None
    return X,W


def candidate(domain,p,group,frame,orbits,u):
    result=expand(domain,group,frame,orbits,u)
    if result is None: return None
    X,W=result
    res=atlas.moment_residual(domain,p,X,W)
    if not np.isfinite(res) or res>atlas.RES_TOL: return None
    q=atlas.quality(float(W.min()),atlas.margin(domain,X))
    r=dict(domain=domain,degree=p,dimension=atlas.DIM[domain],points=len(X),quality=q,nodes=X.tolist(),weights=W.tolist())
    if not atlas.best_symmetric_rule(r): return None
    r['symmetry']=atlas.rule_symmetry_key(r)
    for key in ('_symkey','_symorder'): r.pop(key,None)
    return r,res


def rebase(orbits,u):
    """Retain the solved affine coordinates for a further orbit deletion."""
    out=[];j=0
    for o in orbits:
        out.append(Orbit(o.size,float(u[j+o.dof]),o.origin,o.basis,u[j:j+o.dof].copy()))
        j+=o.dof+1
    return out


def search(source,p,out,seconds,seed,steps=25,max_points=None):
    source=resolve_negative_rule_path(source)
    src=load_rule(source); domain=src['domain']
    src.pop('_symkey',None); src.pop('_symorder',None)
    if domain not in SUPPORTED_DOMAINS: raise ValueError('unsupported domain '+domain)
    if not atlas.best_symmetric_rule(src): raise ValueError('source does not have full Atlas symmetry')
    if p>src['degree']: raise ValueError('source degree is below requested degree')
    if p<1 or seconds<1 or steps<1 or (max_points is not None and max_points<1): raise ValueError('degree, time and steps must be positive')
    rng=np.random.default_rng(seed); end=time.monotonic()+seconds
    group,frame=affine_group(domain,src)
    original=reconstruct(src,group,frame)
    basis=make_basis(domain,p,group)
    print('source',src['id'],'orbits',len(original),'invariants',basis.K,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    limit=min(src['points']-1,max_points if max_points is not None else src['points']-1)
    queue=[(original,[],None)]; best={}; seen=set(); tried=0
    while queue and time.monotonic()<end:
        orbits,history,pending=queue.pop(0)
        if len(orbits)<2: continue
        # Prefer low invariant disturbance, but also try alternative deletions
        # and jittered real weights/coordinates. No equation-count hard cut.
        pts,masses,_,_=decode(orbits,pack(orbits))
        V,_=basis.evaluate(pts)
        score=np.linalg.norm(V*masses[None,:],axis=0)/np.array([o.size for o in orbits])
        order=np.argsort(score+rng.uniform(0.,max(1e-15,float(score.max())*.02),len(score))) if pending is None else pending
        for pos,j in enumerate(order):
            if time.monotonic()>=end: break
            fit_orbits=[o for i,o in enumerate(orbits) if i!=j]
            N=sum(o.size for o in fit_orbits)
            u=pack(fit_orbits)
            # Give deleted mass to remaining orbits proportionally to their
            # current magnitudes, without sign restrictions.
            cols=np.cumsum([o.dof+1 for o in fit_orbits])-1
            m=u[cols]; d=np.sum(abs(m))
            if d>0: u[cols]+=(1-m.sum())*abs(m)/d
            else: u[cols]+=(1-m.sum())/len(m)
            move=history+[int(j)]
            for attempt in range(2):
                if time.monotonic()>=end: break
                start=u.copy()
                if attempt:
                    start+=rng.normal(0,.01,len(u)); start[cols]=u[cols]+rng.normal(0,.01,len(cols))
                # Time is bounded globally and every trial gets only a few LM steps.
                try: solved,res=lm(basis,fit_orbits,start,min(end,time.monotonic()+max(2,seconds/min(6,len(orbits)))),steps)
                except (ValueError,np.linalg.LinAlgError,FloatingPointError,OverflowError): continue
                tried+=1
                print('remove',move,'N',N,'orthogonal max',res,flush=True)
                if res>1e-12: continue
                result=candidate(domain,p,group,frame,fit_orbits,solved)
                if result is None: continue
                rec,stock=result; q=rec['quality']
                layout=(q,tuple(sorted((o.size,o.dof) for o in fit_orbits)))
                is_improvement=N<best.get(q,math.inf)
                if layout not in seen:
                    seen.add(layout)
                    queue.insert(0,(rebase(fit_orbits,solved),move,None))
                if not is_improvement: break
                best[q]=N
                # Intermediate reductions larger than a requested cap may
                # still seed a later smaller fit, but are never emitted.
                if N>limit: break
                family,tag=FAMILIES[q]
                rid=f'CA-{atlas.SYM[domain]}-{p:02d}-{N}-{q}-{tag}'
                path=out/(rid+'.json')
                if path.exists():
                    print('not replacing existing',path,flush=True); break
                source=source.resolve()
                source_arg=source.relative_to(ROOT) if source.is_relative_to(ROOT) else source
                command=shlex.join(['python','code/quality_reduce_sym.py','--from-rule',str(source_arg),'--degree',str(p),'--seconds',str(seconds),'--seed',str(seed),'--steps',str(steps),'--out','results']+(['--max-points',str(max_points)] if max_points is not None else []))
                prior=src.get('reproduce') or {}
                old_seed=prior.get('seed')
                seeds=(list(old_seed) if isinstance(old_seed,list) else [old_seed] if old_seed is not None else [])+[seed]
                if prior.get('command'):
                    command=prior['command']+' && '+command
                rec.update(id=rid,family=family,origin='found',status='proposed',author='Cubature Atlas numerical search',method=f'Unrestricted real-mass whole-orbit elimination from {src["id"]}, removed orbit indices {move}; invariant orthogonal moments, geodesic-accelerated LM. Quality classified after convergence. '+str(src.get('method') or ''),reproduce=dict(script='code/quality_reduce_sym.py',seed=seeds,command=command))
                rec['_path']=str(path)
                errors=atlas._check_rule_data(family,tag,q,domain,rec,path.name,require_proof=False)
                if q=='PO':
                    import family_checks
                    try: family_checks.beats_pi(rec)
                    except ValueError as exc: errors.append(str(exc))
                if errors:
                    print('not emitted:', '; '.join(errors),flush=True); break
                rec={k:v for k,v in rec.items() if not k.startswith('_')}
                write_rule(path,rec);print('Accepted',rid,'stock residual',stock,flush=True)
                break
            # Follow an improving route immediately, then explore alternatives.
            if queue and queue[0][1]==move:
                if pos+1<len(order): queue.append((orbits,history,order[pos+1:]))
                break
    print('attempted',tried,'best by quality',best,flush=True)
    return best


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-rule',type=Path,required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--seconds',type=int,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=25)
    p.add_argument('--max-points',type=int)
    a=p.parse_args(argv)
    try: search(a.from_rule,a.degree,a.out,a.seconds,a.seed,a.steps,a.max_points)
    except (ValueError,MemoryError,OSError,np.linalg.LinAlgError) as e:
        p.error(str(e))
    return 0

if __name__=='__main__':
    raise SystemExit(main())
