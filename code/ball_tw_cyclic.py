"""Fixed theoretical-weight ball search with cyclic axis rotations and antipodal symmetry."""
import argparse
import math
from pathlib import Path
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import eval_jacobi, sph_harm_y
from scipy.spatial import cKDTree
from scipy.stats import qmc
from rule_io import write_rule
import build_atlas as atlas


def system(q, g, p, jac=True):
    p = p.reshape(-1, 3)
    u, theta, phi = p.T
    s = 1 / np.sqrt(1 + u*u)
    r = u*s
    mass = s/s.sum()
    fs = []
    gs = []
    for l in range(0, q+1, 2):
        m = np.arange(0, l+1, g)[:, None]
        if jac:
            y, dy = sph_harm_y(l, m, theta[None, :], phi[None, :], diff_n=1)
        else:
            y = sph_harm_y(l, m, theta[None, :], phi[None, :])
        coef = np.sqrt(4*np.pi)*np.where(m == 0, 1, np.sqrt(2.0))
        y *= coef
        if jac:
            dy *= coef[:, :, None]
        for k in range((q-l)//2+1):
            if k == l == 0:
                continue
            z = 2*r*r-1
            h = eval_jacobi(k, 0, l+.5, z)
            scale = np.sqrt((4*k+2*l+3)/3)
            rad = scale*r**l*h
            raw = y*rad
            fs.extend([raw.real, raw[1:].imag])
            if jac:
                dr = scale*(l*r**(l-1)*h if l else np.zeros_like(r))
                if k:
                    dr += scale*r**l*2*r*(k+l+1.5)*eval_jacobi(k-1, 1, l+1.5, z)
                G = np.stack((y*dr*s**3, dy[:,:,0]*rad, dy[:,:,1]*rad),axis=-1)
                gs.extend([G.real, G[1:].imag])
    f = np.concatenate(fs, axis=0)
    err = f@mass
    if not jac:
        return err
    J = np.concatenate(gs,axis=0)*mass[None,:,None]
    J[:,:,0] -= (f-err[:,None])*mass[None,:]*(u*s*s)[None,:]
    return err, J.reshape(len(err),-1)


def fit(q, g, p, stop):
    r, J = system(q,g,p)
    damp = 1e-4
    for i in range(450):
        err = np.linalg.norm(r)
        if err < 2e-13 or time.monotonic() > stop:
            break
        scale = 1/np.maximum(np.linalg.norm(J,axis=0),.005)
        A = J*scale
        H = A@A.T
        h = np.trace(H)/len(H)
        for _ in range(9):
            step = scale*(A.T@cho_solve(cho_factor(H+damp*h*np.eye(len(H))),r))
            t = p-step.reshape(p.shape)*min(1, .6/max(.6,np.max(abs(step))))
            val = system(q,g,t,False)
            if np.linalg.norm(val) < err:
                p = t
                r,J = system(q,g,p)
                damp = max(1e-14,damp*.3)
                break
            damp *= 5
        else:
            break
        if i%50 == 0:
            print('iteration',q,i,np.linalg.norm(r),flush=True)
    return p,np.linalg.norm(r)


def start(n,seed,g):
    h = qmc.Halton(3,scramble=True,seed=seed).random(n)
    # Radial CDF for the desired node density is proportional to asin(r)-r sqrt(1-r²).
    lo=np.zeros(n);hi=np.ones(n)
    for _ in range(40):
        r=(lo+hi)/2
        c=2/np.pi*(np.arcsin(r)-r*np.sqrt(1-r*r))
        lo=np.where(c<h[:,0],r,lo)
        hi=np.where(c<h[:,0],hi,r)
    r=(lo+hi)/2
    return np.c_[r/np.sqrt(1-r*r),np.arccos(h[:,1]),2*np.pi*h[:,2]/g]


def save(p,args):
    u,theta,phi=p.T
    s=1/np.sqrt(1+u*u)
    r=u*s
    ph=(phi[:,None]+2*np.pi*np.arange(args.group)/args.group).ravel()
    z=np.repeat(r*np.cos(theta),args.group)
    radius=np.repeat(r*np.sin(theta),args.group)
    X=np.c_[radius*np.cos(ph),radius*np.sin(ph),z]
    X=np.vstack([X,-X]);N=len(X)
    rho=np.sqrt(1-(X*X).sum(1));W=atlas.VOL['ball']*rho/rho.sum()
    residual=atlas.moment_residual('ball',args.degree,X,W)
    separation=cKDTree(X).query(X,k=2)[0][:,1].min()
    print('candidate',N,residual,separation,atlas.margin('ball',X),flush=True)
    if residual>1e-13 or separation<1e-5 or atlas.margin('ball',X)<=0:
        return False
    ident=f'CA-B3-{args.degree:02d}-{N}-PI-TW'
    command=f'python code/ball_tw_cyclic.py --degree {args.degree} --group {args.group} --orbits {args.orbits} --seed {args.seed} --seconds {args.seconds} --out results'
    record=dict(id=ident,domain='ball',family='theoretical_weights',dimension=3,degree=args.degree,points=N,quality='PI',origin='found',status='proposed',author='Cubature Atlas numerical search',method='Normalized sqrt(1-r²) theoretical weights; C3 rotations with antipodal pairs, volume-equal Lambert Halton start, cyclic invariant harmonic/Jacobi moments and degree continuation.',reproduce=dict(script='code/ball_tw_cyclic.py',seed=args.seed,command=command),nodes=X.tolist(),weights=W.tolist())
    write_rule(args.out/(ident+'.json'),record)
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name,val in [('degree',20),('group',3),('orbits',115),('seed',412),('seconds',120)]:
        parser.add_argument('--'+name,type=int,default=val)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    stop=time.monotonic()+args.seconds
    p=start(args.orbits,args.seed,args.group)
    for q in range(max(2,args.degree-6),args.degree+1,2):
        p,e=fit(q,args.group,p,min(stop,time.monotonic()+30))
        print('degree',q,'N',len(p)*args.group*2,'norm',e,flush=True)
        if e>1e-9:
            return
    if not save(p,args):
        return
    rng=np.random.default_rng(args.seed)
    while time.monotonic()<stop:
        found=False
        for i in rng.permutation(len(p))[:5]:
            y,e=fit(args.degree,args.group,np.delete(p,i,0),min(stop,time.monotonic()+12))
            print('delete',len(y)*args.group*2,e,flush=True)
            if e<1e-10 and save(y,args):
                p=y;found=True;break
        if not found:
            break

if __name__=='__main__':main()
