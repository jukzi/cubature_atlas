"""Release cube symmetry and delete single nodes with prescribed theoretical weights."""
from search_memory import dense_element_budget
import argparse
import shlex
import time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
import theoretical_weights as tw
from rule_io import load_rule, write_rule
import build_atlas as atlas

def fit(theta, degree, deadline, maxiter):
    idx=tw.box_basis_idx(3,degree)
    if len(idx)*(len(idx)+theta.size)>dense_element_budget():
        return None
    t=theta.copy().ravel()
    r,J=tw.box_resid_jac(t,3,degree,idx)
    damping=1e-4
    for _ in range(maxiter):
        if max(abs(r))<=2e-14 or time.monotonic()>deadline:
            break
        scale=1/np.maximum(np.linalg.norm(J,axis=0),.02)
        A=J*scale
        H=A@A.T
        diag=np.trace(H)/len(H)
        for k in range(12):
            if time.monotonic()>deadline:
                break
            try:
                delta=-scale*(A.T@cho_solve(cho_factor(H+damping*diag*np.eye(len(H)),lower=True),r))
            except np.linalg.LinAlgError:
                damping*=5
                continue
            dt=min(1.,.25/max(1e-100,np.max(abs(delta))))
            v=np.clip(t+dt*delta,1e-5,np.pi-1e-5)
            rr=tw.box_resid_jac(v,3,degree,idx,False)
            if rr@rr<r@r:
                t=v
                r,J=tw.box_resid_jac(t,3,degree,idx)
                damping=max(damping/3,1e-13)
                break
            damping*=5
        else:
            break
    err=max(abs(r))
    print("fit",len(theta),"max residual",err,flush=True)
    if err>1e-13:
        return None
    th=t.reshape(-1,3)
    X=np.cos(th)
    
    rho=np.prod(np.sqrt(1-X*X),axis=1)
    w=8*rho/rho.sum()
    if w.min()<=0 or atlas.margin('cube',X)<=0 or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-5 or atlas.moment_residual('cube',degree,X,w)>atlas.RES_TOL:
        return None
    return th,X,w

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--from-rule',type=Path,required=True)
    a.add_argument('--degree',type=int,required=True)
    a.add_argument('--seconds',type=int,default=240)
    a.add_argument('--seed',type=int,default=42)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--maxiter',type=int,default=80)
    a.add_argument('--drops',type=int,nargs='+',default=[24,12,6,2,1])
    p=a.parse_args()
    if not 1<=p.degree<=51 or p.seconds<=0 or p.maxiter<1 or any(n<1 for n in p.drops):
        a.error('invalid degree, search budget or pair count')
    src=load_rule(p.from_rule)
    X,W=map(np.asarray,(src['nodes'],src['weights']))
    N=len(W)
    if src['domain']!='cube' or src['degree']<p.degree or src.get('quality')!='PI':
        a.error('requires a cube rule of sufficient degree')
    theta=np.arccos(X)
    rho=np.prod(np.sin(theta),axis=1)
    if atlas.theoretical_weight_deviation('cube',X,W)>atlas.THEO_WEIGHT_TOL:
        a.error('warm source does not have prescribed weights')
    rng=np.random.default_rng(p.seed)
    end=time.monotonic()+p.seconds
    p.out.mkdir(parents=True,exist_ok=True)
    command=shlex.join(['python','code/cube_theoretical_release.py','--from-rule',str(p.from_rule),'--degree',str(p.degree),'--seconds',str(p.seconds),'--seed',str(p.seed),'--maxiter',str(p.maxiter),'--drops',*map(str,p.drops),'--out',str(p.out)])
    if src.get('reproduce',{}).get('command'):
        command=src['reproduce']['command']+' && '+command
    while time.monotonic()<end:
        accepted=False
        for drop in p.drops:
            if time.monotonic()>end or len(theta)-drop<1:
                break
            for j in range(3):
                if time.monotonic()>end:
                    break
                spacing=cKDTree(np.cos(theta)).query(np.cos(theta),k=2)[0][:,1]
                key=(rho*spacing if j==0 else spacing if j==1 else rho*rng.uniform(.4,1.6,len(theta)))
                trial=np.delete(theta,np.argsort(key)[:drop],axis=0)
                print('trial',len(theta),'->',len(trial),j,flush=True)
                sol=fit(trial,p.degree,min(end,time.monotonic()+60),p.maxiter)
                if sol is None:
                    continue
                theta,X,W=sol
                rho=np.prod(np.sin(theta),axis=1)
                n=len(W)
                rid=f'CA-C3-{p.degree:02d}-{n}-PI-TW'
                rule=dict(id=rid,domain='cube',degree=p.degree,dimension=3,points=n,family='theoretical_weights',quality='PI',symmetry=atlas.rule_symmetry_key(dict(domain='cube',nodes=X,weights=W)),origin='found',status='proposed',author='Cubature Atlas numerical search',method=f'Unrestricted single-node deletion and prescribed theoretical-weight orthogonal refit {N} to {n}. '+src.get('method',''),reproduce=dict(script='code/cube_theoretical_release.py',seed=src.get('reproduce',{}).get('seed') if src.get('reproduce',{}).get('seed') is not None else p.seed,command=command),nodes=X.tolist(),weights=W.tolist())
                write_rule(p.out/(rid+'.json'),rule)
                print('Accepted',rid,flush=True)
                accepted=True
                break
            if accepted:
                break
        if not accepted:
            break
if __name__=='__main__':main()
