"""Cylinder D2h theoretical-weight cubature on reflected horizontal rings."""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import eval_jacobi, eval_legendre
from scipy.spatial import cKDTree
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule
from rule_io import write_rule

def expand(X, orders, plane, phase):
    pts = []
    for (r, z), m, mid, theta in zip(X, orders, plane, phase):
        t = theta + 2*np.pi*np.arange(m)/m
        Q = np.c_[r*np.cos(t), r*np.sin(t), np.full(m, z)]
        pts.append(Q)
        if not mid:
            pts.append(Q*np.array([1., 1., -1.]))
    return np.concatenate(pts)

def fit(q, orders, plane, phase, rng, deadline, start=None):
    """Fixed ring layout, exact angular cancellation, analytic density Jacobian."""
    orders = np.asarray(orders)
    plane = np.asarray(plane)
    phase = np.asarray(phase)
    ring = orders > 1
    ir = np.flatnonzero(ring)
    iz = np.flatnonzero(~plane)
    n = len(orders)
    multiplicity = orders*np.where(plane, 1, 2)
    modes = np.array([(m,j,k,m+2*j) for m in range(0,q+1,2)
                      for j in range((q-m)//2+1)
                      for k in range(0,q-m-2*j+1,2)])[1:]
    m,j,k,d = modes.T[:,:,None]
    fac = np.cos(m*phase[None,:])*(m%orders[None,:]==0)
    fac[:,~ring] *= m==0
    active = np.any(abs(fac)>1e-14,axis=1)
    if active.sum()>len(ir)+len(iz):
        return None,np.inf
    m,j,k,d = m[active],j[active],k[active],d[active]
    factor = fac[active]*multiplicity[None,:]*np.sqrt((d+1)*(2*k+1)*np.where(m>0,2,1))
    if start is None:
        p = np.r_[np.sqrt(rng.uniform(.02,.98,len(ir))),rng.uniform(.02,.98,len(iz))]
    else:
        p = np.r_[start[ir,0],start[iz,1]]
    def ev(p,jac=False):
        if time.monotonic()>deadline:
            raise TimeoutError
        r = np.zeros(n)
        z = np.zeros(n)
        r[ir] = p[:len(ir)]
        z[iz] = p[len(ir):]
        rho = np.sqrt((1-r*r)*(1-z*z))
        mass = multiplicity*rho
        M = mass.sum()
        T = 2*r*r-1
        J = eval_jacobi(j,0,m,T)
        P = eval_legendre(k,z)
        A = r**m
        G = A*J*P*factor*rho[None,:]/M
        val = G.sum(axis=1)
        if not jac:
            return val
        dr = m*r**np.maximum(m-1,0)*J+2*r**(m+1)*(j+m+1)*(j>0)*eval_jacobi(np.maximum(j-1,0),1,m+1,T)
        dz = k*(eval_legendre(np.maximum(k-1,0),z)-z*P)/(1-z*z)
        lr = -r/(1-r*r)
        lz = -z/(1-z*z)
        correction = G-val[:,None]*mass[None,:]/M
        return np.hstack((((dr*P*factor*rho[None,:]/M)+correction*lr)[:,ir],
                          ((A*J*dz*factor*rho[None,:]/M)+correction*lz)[:,iz]))
    try:
        sol = least_squares(ev,p.clip(1e-5,1-1e-5),jac=lambda p:ev(p,True),bounds=(1e-5,1-1e-5),
                            ftol=3e-15,xtol=3e-15,gtol=3e-15,max_nfev=300,x_scale='jac')
    except TimeoutError:
        return None,np.inf
    X = np.zeros((n,2))
    X[ir,0] = sol.x[:len(ir)]
    X[iz,1] = sol.x[len(ir):]
    return X,float(np.max(abs(sol.fun)))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--max-points',type=int,required=True)
    parser.add_argument('--seconds',type=int,default=150)
    parser.add_argument('--seed',type=int,default=3203)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rng = np.random.default_rng(args.seed)
    q = args.degree
    end = time.monotonic()+args.seconds
    low_m = 2*(q//4+1)
    high_m = 2*(q//2+1)
    E = sum((q-2*j)//2+1 for j in range(q//2+1))-1
    best = None
    best_n = args.max_points+1
    minerr = np.inf
    tries = 0
    while time.monotonic()<end:
        tries += 1
        if q==3 and tries<=12:
            X = None
            ct = np.array([4,1])
            mid = np.array([True,False])
            ph = np.array([0.,0.])
        elif best is not None and tries%3:
            X,ct,mid,ph = best
            X,ct,mid,ph = X.copy(),ct.copy(),mid.copy(),ph.copy()
            i = rng.integers(len(ct))
            if ct[i]>low_m and rng.random()<.3:
                ct[i] = low_m
                ph[i] = rng.integers(2)*np.pi/ct[i]
            elif not mid[i] and rng.random()<.3:
                mid[i] = True
                X[i,1] = 0
            else:
                X,ct,mid,ph = np.delete(X,i,axis=0),np.delete(ct,i),np.delete(mid,i),np.delete(ph,i)
        else:
            X = None
            nr = max(1,math.ceil(E/2))+rng.integers(0,max(2,q//2))
            na = rng.integers(0,max(2,q))
            ct = np.r_[rng.choice([low_m,high_m],nr,p=[.7,.3]),np.ones(na,dtype=int)]
            mid = rng.random(len(ct))<.32
            if na:
                mid[-na:] = False
                if rng.random()<.5:
                    mid[-1] = True
            ph = np.where(ct>1,rng.integers(0,2,len(ct))*np.pi/ct,0.)
        N = int(np.sum(ct*np.where(mid,1,2)))
        if N>=best_n or len(ct)<2 or np.sum((ct==1)&mid)>1:
            continue
        X,e = fit(q,ct,mid,ph,rng,min(end,time.monotonic()+1.8),X)
        minerr = min(minerr,e)
        if X is None or e>2e-12:
            continue
        pts = expand(X,ct,mid,ph)
        rho = np.sqrt((1-(pts[:,:2]**2).sum(1))*(1-pts[:,2]**2))
        W = rho*(2*math.pi)/rho.sum()
        ok,mono,margin = verify('cylinder',q,pts,W)
        sep = cKDTree(pts).query(pts,k=2)[0][:,1].min()
        rid = f'CA-Y3-{q:02d}-{N}-PI-STW'
        r = dict(id=rid,domain='cylinder',family='symmetric_theoretical_weights',dimension=3,degree=q,points=N,
                 quality='PI',origin='found',status='proposed',author='ChatGPT (AI-assisted)',
                 method=f'Theoretical boundary density on D2h horizontal polygon rings; orders {ct.tolist()}, midplane {mid.tolist()}, exact harmonic cancellation, analytic normalized-density Jacobian and orbit elimination.',
                 reproduce=dict(script='code/cylinder_theoretical_rings.py',seed=args.seed,command='python code/cylinder_theoretical_rings.py '+shlex.join(sys.argv[1:])),
                 nodes=pts.tolist(),weights=W.tolist())
        if not(ok and mono<1e-13 and sep>1e-5 and margin>1e-7 and best_symmetric_rule(r)):
            continue
        best = (X,ct,mid,ph)
        best_n = N
        print('ACCEPT',rid,e,mono,margin,sep,ct.tolist(),mid.tolist(),flush=True)
        r.pop('_symkey',None)
        write_rule(args.out/(rid+'.json'),r)
    print('degree',q,'attempts',tries,'best count',best_n,'lowest norm',minerr,flush=True)
if __name__=='__main__':
    main()
