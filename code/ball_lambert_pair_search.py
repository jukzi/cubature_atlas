"""Lambert lattice initialization with only antipodal symmetry retained."""
from search_memory import dense_element_budget
import argparse
import math
from pathlib import Path
import shlex
import time

import numpy as np
from sphere_harmonic_kernels import real_rows as native_rows,real_rows_fast
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import eval_jacobi, sph_harm_y

from ball_harmonic_search import lambert_grid, bs, atlas, V, write_rule
from ball_central_search import ScaledSystem, mapped_fit


class CentralHarmonicSystem:
    """Orthonormal real solid harmonics times radial Jacobi polynomials."""
    def __init__(self, degree):
        self.degree = degree
        self.K = sum((2*l+1)*((degree-l)//2+1) for l in range(0,degree+1,2))
        self.rotation = Rotation.from_rotvec([.037,.053,.019])

    def residual_jac(self, X, w, jac=True):
        Q = self.rotation.apply(X)
        r = np.linalg.norm(Q,axis=1)
        xy = np.hypot(Q[:,0],Q[:,1])
        theta = np.arctan2(xy,Q[:,2])
        phi = np.arctan2(Q[:,1],Q[:,0])
        F, G = [], []
        direction = np.divide(Q,r[:,None],out=np.zeros_like(Q),where=r[:,None]>0)
        gt, gp = np.zeros_like(Q), np.zeros_like(Q)
        ok = (r>0)&(xy>1e-14)
        a,b = theta[ok],phi[ok]
        gt[ok] = np.c_[np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),-np.sin(a)]/r[ok,None]
        gp[ok] = np.c_[-Q[ok,1],Q[ok,0],np.zeros(ok.sum())]/xy[ok,None]**2
        native = native_rows(self.degree,True,theta,phi,jac,orthonormal=True) if real_rows_fast is not None else None
        off=0
        for l in range(0,self.degree+1,2):
            if native is None:
                if jac:
                    Y,D = sph_harm_y(l,np.arange(l+1)[:,None],theta[None,:],phi[None,:],diff_n=1)
                else:
                    Y = sph_harm_y(l,np.arange(l+1)[:,None],theta[None,:],phi[None,:])
                scale = np.sqrt(4*np.pi)*np.r_[1.,np.full(l,np.sqrt(2.))]
                A = np.concatenate([(Y*scale[:,None]).real,(Y[1:]*scale[1:,None]).imag])
                if jac:
                    DY = np.concatenate([(D*scale[:,None,None]).real,(D[1:]*scale[1:,None,None]).imag])
                    DA = DY[:,:,0,None]*gt + DY[:,:,1,None]*gp
            else:
                ids=off+np.r_[0,np.arange(1,2*l,2),np.arange(2,2*l+1,2)]
                A=native[0][ids]*np.sqrt(4*np.pi)
                if jac:
                    DA=np.sqrt(4*np.pi)*(native[1][ids,:,None]*gt+native[2][ids,:,None]*gp)
                off+=2*l+1
            rl = r**l
            for k in range((self.degree-l)//2+1):
                v = eval_jacobi(k,0,l+.5,2*r*r-1)
                c = np.sqrt((4*k+2*l+3)/3)
                radial = c*rl*v
                F.append(A*radial)
                if jac:
                    dr = np.zeros_like(r) if l==0 else l*r**(l-1)*v
                    if k:
                        dr += 2*r*rl*(k+l+1.5)*eval_jacobi(k-1,1,l+1.5,2*r*r-1)
                    G.append(DA*radial[None,:,None]+A[:,:,None]*(c*dr)[None,:,None]*direction)
        F = np.concatenate(F)
        residual = F@(2*w)
        residual[0] -= 1
        if not jac:
            return residual
        G = np.concatenate(G) @ self.rotation.as_matrix()
        J = np.hstack([G[:,:,i]*(2*w) for i in range(3)]+[2*F])
        return residual,J


def pair_start(degree, kind, target, seed):
    orbits, method = lambert_grid(degree, kind, target)
    X, W = bs.expand(orbits)
    # Choose one representative of each pair; drop the singleton origin.
    # A small deterministic jitter breaks higher symmetry, but pairs remain exact.
    mask = np.array([next((a > 0 for a in p if a != 0), False) for p in X])
    X, W = X[mask], W[mask]
    rng = np.random.default_rng(seed)
    X += 0.015 * len(X)**(-1/3) * rng.normal(size=X.shape)
    r = np.linalg.norm(X, axis=1)
    X *= np.minimum(1, .999/r)[:,None]
    return X, W/(2*W.sum()), method


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--degree', type=int, required=True)
    ap.add_argument('--points', type=int, required=True)
    ap.add_argument('--starter', choices=('lambert-sc','lambert-bcc','lambert-fcc'), required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tries', type=int, default=3)
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--basis',choices=('auto','legendre','harmonic'),default='auto')
    a = ap.parse_args()
    n = a.degree
    K = sum((l+1)*(l+2)//2 for l in range(0,n+1,2))
    if n < 1 or a.points < 2 or a.tries < 1 or a.seconds <= 0 or K*K+2*K*a.points > dense_element_budget():
        ap.error('invalid arguments or dense budget exceeded')
    degree = n if n%2==0 else n-1
    basis = "harmonic" if a.basis == "harmonic" or (a.basis == "auto" and n >= 13) else "legendre"
    if basis == "legendre":
        try:
            system = ScaledSystem(degree)
        except np.linalg.LinAlgError:
            basis = "harmonic"
    if basis == "harmonic":
        system = CentralHarmonicSystem(degree)
    end = time.monotonic() + a.seconds
    a.out.mkdir(parents=True,exist_ok=True)
    def fit(X,W):
        if len(X)*4 < K or K*K+4*K*len(X)>dense_element_budget() or time.monotonic()>end:
            return None
        try:
            X,W = mapped_fit(system,X,W,steps=160)
        except (ValueError,np.linalg.LinAlgError):
            return None
        P = np.vstack([X,-X])
        w = np.tile(W,2)*V
        if w.min()<=0 or np.max(np.linalg.norm(P,axis=1))>=1 or cKDTree(P).query(P,k=2)[0][:,1].min()<1e-5:
            return None
        if atlas.moment_residual('ball',n,P,w)>1e-12:
            return None
        return X,W
    best = None
    for i in range(a.tries):
        X,W,method = pair_start(n,a.starter.split('-')[1],round(a.points*1.1**i),a.seed+i)
        best = fit(X,W)
        if best is not None or time.monotonic()>end:
            break
    initial = None
    while best is not None:
        X,W=best
        P=np.vstack([X,-X]); w=np.tile(W,2)*V
        N=len(w)
        if initial is None:
            initial=N
        rid=f'CA-B3-{n:02d}-{N}-PI-MPC'
        command=shlex.join(['python','code/ball_lambert_pair_search.py','--degree',str(n),'--points',str(a.points),'--starter',a.starter,'--seed',str(a.seed),'--tries',str(a.tries),'--seconds',str(a.seconds),'--basis',basis,'--out','DIR'])
        rule=dict(id=rid,domain='ball',family='minimal_pointcount_for_degree_n_PI',dimension=3,degree=n,points=N,quality='PI',symmetry=atlas.rule_symmetry_key(dict(domain='ball',nodes=P,weights=w)),origin='found',status='proposed',author='Cubature Atlas numerical search',method=method+f'; jittered independent antipodal pairs (not full orbits), positive interior {basis} fit; pair deletion {initial}→{N}.',reproduce=dict(script='code/ball_lambert_pair_search.py',seed=a.seed,command=command),nodes=P.tolist(),weights=w.tolist())
        write_rule(a.out/(rid+'.json'),rule)
        print('Accepted',rid,flush=True)
        best=None
        if time.monotonic()>end:
            break
        for j in np.argsort(W)[:a.tries]:
            best=fit(np.delete(X,j,axis=0),np.delete(W,j))
            if best is not None or time.monotonic()>end:
                break


if __name__=='__main__':
    main()
