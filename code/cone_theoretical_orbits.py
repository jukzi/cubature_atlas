"""Cone fixed-density cubature with reflected horizontal polygon rings.

A general D2 orbit is a horizontal rectangle; axis orbits are singletons and
the two axial pairs lie in either vertical mirror. Regular even polygons
cancel Fourier modes not divisible by their order. The physical density is
sqrt((z^2-r^2)(1-z)), normalized over the actual node list.
"""
import argparse, math, shlex, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from cone_sym_continue import Basis
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule, rule_symmetry_key
from rule_io import write_rule
import build_atlas as atlas

# Negative count represents general D2 rectangle, with free angle.
def fit(q, kinds, phases, rng, deadline, start=None):
    k=np.asarray(kinds)
    counts=np.abs(k)
    ring=k!=1
    ir=np.flatnonzero(ring)
    it=np.flatnonzero(k<0)
    nr=len(ir)
    nz=len(k)
    nt=len(it)
    B=Basis(q,2)
    m=B.modes[:,0]
    fac=(m[:,None]%counts[None,:]==0)|(k[None,:]<0)
    fac[:,~ring]&=m[:,None]==0
    active=fac.any(axis=1)&(np.arange(len(m))!=0)
    if nr+nz+nt<active.sum():
        return None, np.inf
    if start is None:
        z=np.cbrt((np.cumsum(counts)-rng.uniform(.15,.85,nz)*counts)/counts.sum())[rng.permutation(nz)]
        a=np.sqrt(rng.uniform(.04,.94,nr))
        th=rng.uniform(.04,np.pi/2-.04,nt)
        p=np.r_[a,z,th]
    else:
        p=np.r_[start[ir,0],start[:,1],start[it,2]]
    lo=np.r_[np.full(nr,2e-6),np.full(nz,2e-6),np.full(nt,2e-6)]
    hi=np.r_[np.full(nr,1-2e-6),np.full(nz,1-2e-6),np.full(nt,np.pi/2-2e-6)]
    def decode(p):
        a=np.zeros(nz)
        a[ir]=p[:nr]
        z=p[nr:nr+nz]
        th=np.array(phases,dtype=float)
        th[it]=p[nr+nz:]
        return a,z,th
    def ev(p,jac=False):
        if time.monotonic()>deadline:
            raise TimeoutError
        a,z,th=decode(p)
        rho=counts*z*np.sqrt((1-a*a)*(1-z))
        M=rho/rho.sum()
        V,R,Z,T=B(a*z,z,th,jac)
        V*=fac
        f=V@M
        if not jac:
            return f[active]
        R*=fac
        Z*=fac
        T*=fac
        A=(R*z-(V-f[:,None])*a/(1-a*a))*M
        H=(Z+R*a+(V-f[:,None])*(1/z-.5/(1-z)))*M
        return np.hstack((A[:,ir],H,(T*M)[:,it]))[active]
    try:
        sol=least_squares(ev,np.clip(p,lo+1e-10,hi-1e-10),jac=lambda p:ev(p,True),bounds=(lo,hi),ftol=1e-13,xtol=1e-13,gtol=1e-13,max_nfev=240,x_scale='jac')
    except TimeoutError:
        return None,np.inf
    return np.array(decode(sol.x)).T,float(max(abs(sol.fun)))

def expand(kinds,X):
    pts=[]
    for k,(a,z,t) in zip(kinds,X):
        angles=np.array([t,-t,np.pi-t,np.pi+t]) if k<0 else t+2*np.pi*np.arange(k)/k
        pts.extend(np.c_[a*z*np.cos(angles),a*z*np.sin(angles),np.full(len(angles),z)])
    pts=np.asarray(pts)
    rho=np.sqrt((pts[:,2]**2-np.sum(pts[:,:2]**2,axis=1))*(1-pts[:,2]))
    return pts, rho/rho.sum()*(math.pi/3)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--degrees',nargs='+',type=int,required=True)
    p.add_argument('--min-points',type=int,default=1)
    p.add_argument('--max-points',type=int,default=2000)
    p.add_argument('--seed',type=int,default=40444)
    p.add_argument('--seconds',type=int,default=180)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    stop=time.monotonic()+args.seconds
    for iq,q in enumerate(args.degrees):
        end=time.monotonic()+(stop-time.monotonic())/(len(args.degrees)-iq)
        B=Basis(q,2)
        E=B.E-1
        min_count=max(args.min_points,math.comb(q//2+3,3))
        best=None
        best_n=args.max_points+1
        low=np.inf
        attempt=0
        # Mix axis singles, axial pairs, free rectangles and angularly exact regular rings.
        full=2*(q//2+1)
        while time.monotonic()<end and best_n>min_count:
            attempt+=1
            if best and attempt%4!=0:
                X,ct,ph=best
                X=X.copy()
                ct=ct.copy()
                ph=ph.copy()
                i=rng.integers(len(ct))
                if abs(ct[i])>2 and rng.random()<.30:
                    ct[i]=rng.choice([2,-4]) if abs(ct[i])>4 else 2
                    ph[i]=rng.integers(2)*np.pi/2
                else:
                    X=np.delete(X,i,axis=0)
                    ct=np.delete(ct,i)
                    ph=np.delete(ph,i)
                if len(ct)<2:
                    continue
            elif attempt%8==0 or (not best and args.max_points<E):
                # Draw exact-size mixed orbit configurations even when the cap
                # excludes the larger exploratory layouts. This is especially
                # useful after reaching an incumbent through orbit deletion.
                upper=min(best_n-1,max(min_count,2*E+full))
                target=rng.integers(max(min_count,upper-max(4,q)),upper+1)
                rem=int(target)
                lay=[]
                while rem:
                    options=[i for i in [-4,2,full,1] if abs(i)<=rem]
                    weights=np.array([.56 if i==-4 else .25 if i==2 else .09 if i==1 else .10 for i in options])
                    # For small remainders prefer singletons over overshooting.
                    c=int(rng.choice(options,p=weights/weights.sum()))
                    lay.append(c)
                    rem-=abs(c)
                ct=np.array(lay)
                ph=np.array([0 if k==1 or k<0 else rng.integers(2)*np.pi/k for k in ct])
                X=None
            else:
                # Broad distribution: generic rectangles first, then mixtures and exact high-order rings.
                nr=max(1,math.ceil(E/3))+rng.integers(0,max(3,q//2+1))
                if attempt%4==0:
                    nr=max(1,math.ceil(sum(q-2*j+1 for j in range(q//2+1))/2))+rng.integers(0,3)
                    ct=np.r_[np.full(nr,full),np.ones(rng.integers(0,4),int)]
                else:
                    ct=rng.choice([-4,2,full,1],nr,p=[.56,.25,.10,.09])
                    ct=np.r_[ct,np.full(rng.integers(0,3),2),np.ones(rng.integers(0,4),int)]
                ph=np.array([0 if k==1 or k<0 else rng.integers(2)*np.pi/k for k in ct])
                X=None
            N=int(np.abs(ct).sum())
            if N>=best_n or N<min_count:
                continue
            X,e=fit(q,ct,ph,rng,min(end,time.monotonic()+max(2.5,.04*q*q)),X)
            low=min(low,e)
            if X is None or e>1e-11:
                continue
            pts,W=expand(ct,X)
            ok,mono,margin=verify('cone',q,pts,W)
            sep=cKDTree(pts).query(pts,k=2)[0][:,1].min()
            rid=f'CA-K3-{q:02d}-{N}-PI-STW'
            r=dict(id=rid,domain='cone',family='symmetric_theoretical_weights',dimension=3,degree=q,points=N,quality='PI',origin='found',status='proposed',author='ChatGPT (AI-assisted)',method=f'D2 horizontal reflected polygon orbits {ct.tolist()}; analytic collapsed Zernike-Jacobi moments and normalized theoretical-density derivative, orbit deletion and demotion.',reproduce=dict(script='code/cone_theoretical_orbits.py',seed=args.seed,command='python code/cone_theoretical_orbits.py '+shlex.join(sys.argv[1:])),nodes=pts.tolist(),weights=W.tolist())
            if not (ok and mono<1e-13 and sep>1e-5 and margin>1e-7 and best_symmetric_rule(r)):
                continue
            rho=atlas.theoretical_weight_deviation('cone',pts,W)
            if rho>atlas.THEO_WEIGHT_TOL:
                continue
            best=(X,ct,ph)
            best_n=N
            print('ACCEPT',rid,e,mono,rho,margin,sep,rule_symmetry_key(r),ct.tolist(),flush=True)
            r['symmetry']=rule_symmetry_key(r)
            r.pop('_symkey',None)
            r.pop('_symorder',None)
            write_rule(args.out/(rid+'.json'),r)
        print('degree',q,'attempts',attempt,'best count',best_n,'lowest norm',low,flush=True)
if __name__=='__main__':
    main()
