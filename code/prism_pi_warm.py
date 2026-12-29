"""Bounded positive prism refits from proven compact rules, with optional mirror pairs.

Unlike Halton cold starts, this removes low-mass nodes/pairs from a valid
incumbent and refits the remaining independent coordinates. The triangle's
permutation symmetry is not imposed. Accepted reductions are written immediately.
"""
from search_memory import dense_element_budget
import argparse
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import build_atlas as atlas
from rule_io import load_rule, write_rule
import cubature_atlas as C

FAMILY = 'minimal_pointcount_for_degree_n_PI'


def representatives(x,w):
    """Use z-mirror pairs when present; otherwise retain independent nodes."""
    x,w = np.asarray(x,float), np.asarray(w,float)
    mirrored = x.copy(); mirrored[:,2] *= -1
    dist, match = cKDTree(x).query(mirrored)
    if np.max(dist) > 1e-8 or np.max(abs(w-w[match])) > 1e-10 or not np.array_equal(match[match],np.arange(len(w))):
        return np.c_[x,w], np.zeros(len(w),bool), False
    rows, pairs = [], []
    for i,j in enumerate(match):
        if i > j: continue
        if i == j:
            rows.append([*x[i,:2],0.,w[i]]); pairs.append(False)
        else:
            rows.append([*(x[i,:2]+x[j,:2])/2,(abs(x[i,2])+abs(x[j,2]))/2,w[i]+w[j]])
            pairs.append(True)
    return np.asarray(rows), np.asarray(pairs), True


def expand(rows,pairs):
    p = rows[pairs,:3].copy(); p[:,2] *= -1
    x = np.concatenate([rows[:,:3],p]); w = rows[:,3].copy(); w[pairs] *= .5
    return x,np.r_[w,w[pairs]]


def feasible(rows,pairs,mirror):
    x,y,z,w=rows.T
    return (np.all(np.isfinite(rows)) and min(x.min(),y.min(),(1-x-y).min(),(1-abs(z)).min(),w.min())>0
            and (not mirror or (np.all(z[pairs]>0) and np.all(z[~pairs]==0))))


class System:
    def __init__(self,n,mirror):
        self.n,self.mirror=n,mirror
        self.idx=np.asarray(C.indices('prism',n));i,j,k=self.idx.T
        self.keep=k%2==0 if mirror else np.ones(len(i),bool)
        self.scale=np.sqrt((2*i+1)*(i+j+1)*(2*k+1))[self.keep]
        self.target=np.zeros(len(self.scale));self.target[0]=1.

    def phi(self,x):
        return C.raw('prism',self.n,np.asarray(x))[:,self.keep]*self.scale

    def residual(self,rows):
        return self.phi(rows[:,:3]).T@rows[:,3]-self.target

    def jacobian(self,rows,pairs):
        x=rows[:,:3];w=rows[:,3];N=len(w)
        coeff=self.phi(x);J=np.empty((len(self.target),N,4));J[:,:,3]=coeff.T
        for k in range(3):
            c=x.astype(complex);c[:,k]+=1e-30j
            J[:,:,k]=(self.phi(c).imag*(w[:,None]/1e-30)).T
        active=np.ones((N,4),bool)
        if self.mirror: active[:,2]=pairs
        return J[:,active],active


def fit(system,rows,pairs,deadline,max_iter=70):
    rows=rows.copy();r=system.residual(rows);mu=1e-6
    for _ in range(max_iter):
        if time.monotonic()>=deadline: return None
        if np.max(abs(r))<8e-14: return rows
        J,active=system.jacobian(rows,pairs)
        if J.shape[1]<J.shape[0]: return None
        # Scale the columns and solve the damped row-space system rather than
        # recomputing a large dense parameter-space SVD every iteration.
        scales=1./np.maximum(np.linalg.norm(J,axis=0),1e-14)
        A=J*scales;G=A@A.T;diagonal=np.maximum(np.diag(G),1e-10)
        previous=np.linalg.norm(r);success=False
        for retry in range(8):
            H=G.copy();H.flat[::len(H)+1]+=mu*diagonal
            try:step=scales*(A.T@cho_solve(cho_factor(H,check_finite=False),-r,check_finite=False))
            except np.linalg.LinAlgError:
                mu*=10;continue
            delta=np.zeros_like(rows);delta[active]=step
            for a in (1.,.5,.25,.125,.0625,.03125,.015625):
                if time.monotonic()>=deadline:return None
                trial=rows+a*delta
                if not feasible(trial,pairs,system.mirror):continue
                rr=system.residual(trial)
                if np.linalg.norm(rr)<previous:
                    rows,r=trial,rr;mu=max(1e-14,mu*.25);success=True;break
            if success:break
            mu*=10
        if not success:return None
    return rows if np.max(abs(r))<8e-14 else None


def homotopy_drop(system, rows, pairs, i, deadline):
    """Fade one fixed representative's mass to zero while independently refitting the rest."""
    keep=np.arange(len(rows))!=i;rr,pp=rows[keep].copy(),pairs[keep]
    target=system.target.copy();contribution=system.phi(rows[i:i+1,:3])[0]*rows[i,3]
    fraction=1.;step=.125
    try:
        while fraction>0 and time.monotonic()<deadline:
            next_fraction=max(0.,fraction-step)
            system.target=target-next_fraction*contribution
            sol=fit(system,rr,pp,deadline,max_iter=45)
            if sol is not None:
                rr=sol;fraction=next_fraction;step=min(.5,step*1.5)
            else:
                step*=.5
                if step<.015625:break
        if fraction==0:return rr
        print(f"Prism fade stopped with {fraction:.3f} of the selected orbit mass remaining.",flush=True)
    finally:
        system.target=target
    return None


def valid(n,rows,pairs,mirror):
    if not feasible(rows,pairs,mirror):return False
    x,w=expand(rows,pairs)
    return ((len(w)<2 or cKDTree(x).query(x,k=2)[0][:,1].min()>1e-6)
            and atlas.moment_residual('prism',n,x,w)<3e-14)


def resize(rows,pairs,target,mirror):
    """Expand a lower-degree warm layout by splitting heavy representatives."""
    rows=rows.copy();pairs=pairs.copy()
    while len(rows)+pairs.sum()<target:
        i=int(np.argmax(rows[:,3]));new=rows[i].copy();rows[i,3]*=.5;new[3]*=.5
        # Split in a feasible x direction; mirror mates follow automatically.
        span=min(rows[i,0],1-rows[i,0]-rows[i,1]);delta=.15*span
        rows[i,0]-=delta;new[0]+=delta
        rows=np.vstack([rows,new]);pairs=np.r_[pairs,pairs[i]]
    return rows,pairs


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-rule',type=Path,required=True);p.add_argument('--degree',type=int,required=True)
    p.add_argument('--target',type=int,required=True);p.add_argument('--tries',type=int,default=4)
    p.add_argument('--seconds',type=float,default=120);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv);deadline=time.monotonic()+a.seconds
    if min(a.degree,a.target,a.tries,a.seconds)<=0:p.error('positive budgets required')
    src=load_rule(a.from_rule)
    if src.get('domain')!='prism' or src.get('quality')!='PI':p.error('expected PI prism source')
    rows,pairs,mirror=representatives(src['nodes'],src['weights'])
    system=System(a.degree,mirror)
    estimated_rows=max(len(rows),a.target if src['degree']<a.degree else len(rows))
    if system.target.size*(system.target.size+4*estimated_rows)>dense_element_budget():
        print('Dense prism system exceeds currently available RAM allowance.', flush=True)
        return
    initial_count=len(expand(rows,pairs)[1]);best=initial_count
    command=shlex.join(['python','code/prism_pi_warm.py','--from-rule',str(a.from_rule),'--degree',str(a.degree),'--target',str(a.target),'--tries',str(a.tries),'--seconds',str(a.seconds),'--out','results'])
    a.out.mkdir(parents=True,exist_ok=True)
    def checkpoint(rows,pairs):
        nonlocal best
        x,w=expand(rows,pairs);N=len(w)
        if not valid(a.degree,rows,pairs,mirror):return
        rid=f'CA-W3-{a.degree:02d}-{N}-PI-MPC'
        rule=dict(id=rid,domain='prism',family=FAMILY,dimension=3,degree=a.degree,points=N,quality='PI',origin='found',status='proposed',author='Cubature Atlas numerical search',method=f'Independent prism node refit from {src["id"]}; '+('kept z-reflection pairs. ' if mirror else 'unrestricted coordinates. ')+src.get('method',''),reproduce=dict(script='code/prism_pi_warm.py',seed=None,command=command),nodes=x.tolist(),weights=w.tolist())
        path=a.out/(rid+'.json');tmp=path.with_suffix('.tmp');write_rule(tmp,rule);tmp.replace(path);best=N
        print(f'Accepted prism {rid}, residual {atlas.moment_residual("prism",a.degree,x,w):.3e}',flush=True)
    if src['degree']<a.degree:
        rows,pairs=resize(rows,pairs,a.target,mirror)
        sol=fit(system,rows,pairs,deadline)
        if sol is None or not valid(a.degree,sol,pairs,mirror):return 1
        rows=sol;checkpoint(rows,pairs)
    elif not valid(a.degree,rows,pairs,mirror):return 1
    print(f'Prism warm {initial_count} nodes, {len(system.target)} orthogonal equations, mirror={mirror}',flush=True)
    attempts=0
    while len(rows)>1 and attempts<a.tries and time.monotonic()<deadline:
        # Near a corner a tiny weight can still have high orthogonal moment
        # leverage. Prefer low perturbation per boundary distance; use a
        # single midplane node as the tie-breaker, not a hard restriction.
        distances=np.minimum.reduce([rows[:,0],rows[:,1],1-rows[:,0]-rows[:,1],1-abs(rows[:,2])])
        scores=rows[:,3]*np.linalg.norm(system.phi(rows[:,:3]),axis=1)/np.maximum(distances,.01)
        for i in np.lexsort((pairs.astype(int),scores)):
            if attempts>=a.tries or time.monotonic()>=deadline:break
            keep=np.arange(len(rows))!=i;rr,pp=rows[keep],pairs[keep]
            if 4*len(rr)-(len(rr)-pp.sum() if mirror else 0)<len(system.target):continue
            attempts+=1
            print(f'Prism attempt {attempts}: {len(expand(rows,pairs)[1])} -> {len(expand(rr,pp)[1])}',flush=True)
            stop=min(deadline,time.monotonic()+max(2,a.seconds/a.tries))
            sol=homotopy_drop(system,rows,pairs,i,stop)
            if sol is not None and valid(a.degree,sol,pp,mirror):
                rows,pairs=sol,pp;checkpoint(rows,pairs);break
        else:break
        if attempts>=a.tries or time.monotonic()>=deadline:break
    print(f'Prism completed {attempts} reduction attempts; best {best}',flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
