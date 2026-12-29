"""Release reflection symmetry while preserving antipodal pairs on the disk."""
from search_memory import dense_element_budget
import argparse
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from atlas_kernels import compiled
from disk_moment_kernels import _radial_impl
from rule_io import load_rule, write_rule
import build_atlas as atlas


def _moments(rows, u, f, jac):
    N = len(u)//3
    for i, (l,m,s) in enumerate(rows):
        normal = math.sqrt((l+1)*(1+(m>0)))
        v = 0.
        for j in range(N):
            r,t,w = u[j],u[N+j],u[2*N+j]
            z,d = _radial_impl(l,m,r)
            cs = math.cos(m*t)
            sn = math.sin(m*t)
            a,b = (sn,m*cs) if s else (cs,-m*sn)
            v += normal*z*a*w
            jac[i,j] = normal*d*a*w
            jac[i,N+j] = normal*z*b*w
            jac[i,2*N+j] = normal*z*a
        f[i] = v-(1 if l==0 else 0)

moments_fast=compiled(_moments)


def moments(rows,u):
    # The optional last scalar is the normalized mass at the origin.
    # Only radial (m=0) Zernike modes are nonzero there.
    center=len(u)%3==1
    v=u[:-1] if center else u
    f=np.empty(len(rows))
    jac=np.empty((len(rows),len(v)))
    (moments_fast or _moments)(rows,v,f,jac)
    if center:
        l=rows[:,0]
        c=np.where(rows[:,1]==0,np.sqrt(l+1)*(-1.)**(l//2),0.)
        f+=u[-1]*c
        jac=np.column_stack([jac,c])
    return f,jac


def pairs(rule):
    x=np.asarray(rule['nodes'])
    w=np.asarray(rule['weights'])
    ds,idx=cKDTree(x).query(-x)
    if (max(ds)>2e-10 or max(abs(w-w[idx]))>2e-10
            or not np.array_equal(idx[idx],np.arange(len(x)))):
        raise ValueError('not antipodal')
    reps=np.where(np.arange(len(x))<idx)[0]
    return np.hypot(*x[reps].T),np.arctan2(x[reps,1],x[reps,0]),w[reps]*2/math.pi


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--degree',type=int,required=True)
    ap.add_argument('--target',type=int,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=173)
    ap.add_argument('--seconds',type=int,default=120)
    a=ap.parse_args()
    src=load_rule(a.source if a.source.exists() else ROOT/a.source)
    r,t,w=pairs(src)
    N=a.target//2
    center=a.target%2
    if a.degree<1 or a.seconds<1 or a.target<2 or a.target>=src['points'] or len(r)<N:
        ap.error('target must be smaller and admit the required antipodal pairs')
    rows=np.array([(l,m,s) for l in range(0,a.degree+1,2) for m in range(0,l+1,2) for s in range(1+(m!=0))],dtype=np.int64)
    unknowns=3*N+center
    if unknowns<len(rows) or unknowns*len(rows)>dense_element_budget(copies=6):
        ap.error('too few free variables or dense workspace budget exceeded')
    rng=np.random.default_rng(a.seed)
    a.out.mkdir(exist_ok=True,parents=True)
    deadline=time.monotonic()+a.seconds
    low=np.argsort(w)
    lo=np.r_[np.full(N,1e-8),np.full(N,-np.inf),np.full(N,1e-10)]
    hi=np.r_[np.full(N,1-1e-8),np.full(N,np.inf),np.ones(N)]
    if center:
        lo=np.r_[lo,1e-10]
        hi=np.r_[hi,1.]
    for i in range(200):
        if time.monotonic()>=deadline:
            break
        remove=low[:len(r)-N] if i<2 else rng.choice(low[:max(5,len(r)-N)],len(r)-N,replace=False)
        if center and len(r)>N and i%3==0:
            # Replace a pair close to the origin by the center, removing
            # any additional pairs at the light end as usual.
            near=int(np.argmin(r))
            remove=np.r_[near,low[low!=near][:len(r)-N-1]]
        keep=np.setdiff1d(np.arange(len(r)),remove)
        rr,tt,ww=r[keep].copy(),t[keep].copy(),w[keep].copy()
        sig=[.001,.008,.025,.06][i%4]
        rr=np.clip(rr+rng.normal(0,sig,N),.0001,.9998)
        tt+=rng.normal(0,sig,N)
        ww*=np.exp(rng.normal(0,sig,N))
        if center:
            cw=max(1-w.sum(),np.mean(w)/2)
            total=ww.sum()+cw
            start=np.r_[rr,tt,ww/total,cw/total]
        else:
            ww/=ww.sum()
            start=np.r_[rr,tt,ww]
        cache=[None,None]
        # The limit bounds a single attempt as well as the entire process.
        stop=min(deadline,time.monotonic()+25)
        def f(u):
            if time.monotonic()>stop: raise TimeoutError
            if cache[0] is None or not np.array_equal(u,cache[0]):
                cache[:]=[u.copy(),moments(rows,u)]
            return cache[1]
        try:
            sol=least_squares(lambda u:f(u)[0],start,
                 jac=lambda u:f(u)[1],bounds=(lo,hi),method='trf',x_scale='jac',
                 max_nfev=350,ftol=1e-14,xtol=1e-14,gtol=1e-14)
            u=sol.x
        except TimeoutError:
            if cache[0] is None: continue
            u=cache[0]
        residual=moments(rows,u)[0]
        rr,tt,ww=u[:3*N].reshape(3,N)
        print(i, 'norm',np.linalg.norm(residual),'max',np.max(abs(residual)), 'minw',u[2*N:].min(),flush=True)
        if np.max(abs(residual))>1e-12: continue
        x=np.column_stack([rr*np.cos(tt),rr*np.sin(tt)])
        X=np.concatenate([x,-x])
        W=np.tile(ww*math.pi/2,2)
        if center:
            X=np.vstack([X,[0.,0.]])
            W=np.r_[W,u[-1]*math.pi]
        if cKDTree(X).query(X,k=2)[0][:,1].min()<1e-6 or atlas.quality(W.min(),atlas.margin('disk',X))!='PI' or atlas.moment_residual('disk',a.degree,X,W)>atlas.RES_TOL:
            continue
        rid=f'CA-B2-{a.degree:02d}-{len(W)}-PI-MPC'
        cmd=shlex.join(['python','code/disk_cyclic_reduce.py','--source',str(a.source),'--degree',str(a.degree),'--target',str(a.target),'--seed',str(a.seed),'--seconds',str(a.seconds),'--out','DIR'])
        if src.get('reproduce',{}).get('command'):
            cmd=src['reproduce']['command']+' && '+cmd
        rule=dict(id=rid,domain='disk',family='minimal_pointcount_for_degree_n_PI',degree=a.degree,dimension=2,points=len(W),quality='PI',origin='found',status='proposed',author='OpenAI Codex (AI-assisted)',method=f'Antipodal pair refit in complete even Zernike basis (center={bool(center)}), reflection symmetry released, warm source {a.source}. '+src.get('method',''),reproduce=dict(script='code/disk_cyclic_reduce.py',seed=src.get('reproduce',{}).get('seed') if src.get('reproduce',{}).get('seed') is not None else a.seed,command=cmd),nodes=X.tolist(),weights=W.tolist())
        if src.get('source'): rule['source']='Warm start: '+src['source']
        write_rule(a.out/(rid+'.json'),rule)
        print('FOUND',rid,flush=True)
        return


if __name__=='__main__':
    main()
