"""Fixed positive facet traces, moving interior C4v volume orbits."""
import argparse,time,sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
import pyramid_elim as pe
import pyramid_sbp as sbp
import build_atlas as ba
from rule_io import load_rule,write_rule
import boundary_check as bc

class Collocated(pe.Rule):
    def boundary(self):
        return (np.abs(self.X[:,2]) < 1e-10) | (np.max(np.abs(self.X[:,:2]),axis=1)>1-1e-10)
    def layout(self):
        return [(o,c) for o,(t,b) in enumerate(zip(self.typ,self.boundary())) for c in ((3,) if b else pe.FREE[t]+(3,))]
    def copy(self):
        return Collocated(self.group,self.typ,self.X.copy(),self.w.copy())
    def drop(self,o):
        keep=np.arange(len(self.typ))!=o
        return Collocated(self.group,np.array(self.typ)[keep],self.X[keep],self.w[keep])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--from-rule',required=True)
    p.add_argument('--add-traces',action='store_true')
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--seconds',type=int,default=120)
    p.add_argument('--seed',type=int,default=1725)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    d=load_rule(a.from_rule)
    rows=np.c_[d['nodes'],d['weights']]
    if a.add_traces:
        traces=[o for o in sbp.compact_face_lattice(a.degree) if np.any(np.abs(o[:,2]) < 1e-10) or np.any(np.abs(np.max(np.abs(o[:,:2]),axis=1)+o[:,2]-1)<1e-10)]
        T=np.vstack(traces)
        mass=1e-4
        rows=np.vstack([np.c_[rows[:,:3],rows[:,3]*(1-mass*len(T)/(4/3))],np.c_[T,np.full(len(T),mass)]])
    r0=pe.from_nodes(rows, 'C4v')
    r=Collocated(r0.group,r0.typ,r0.X,r0.w)
    n=a.degree
    s=pe.Solver(n,'C4v',1e-5)
    rng=np.random.default_rng(a.seed)
    stop=time.monotonic()+a.seconds
    fail=0
    print('start',r.points(),sum(r.size()[r.boundary()]),len(s.basis.rhs),flush=True)
    def save(q):
        rows=np.array(q.nodes());X,W=rows[:,:3],rows[:,3]
        err=ba.moment_residual('pyramid',n,X,W)
        if err>ba.RES_TOL or min(W)<=1e-8 or pdist(X).min()<1e-5 or not bc.is_boundary_collocated('pyramid',X,W,n,'full'):return False
        rid=f'CA-P3-{n:02d}-{len(W)}-PI-SBP'
        rec=dict(id=rid,family='boundary_collocated',domain='pyramid',dimension=3,degree=n,points=len(W),quality='PI',status='proposed',symmetry='full',origin='found',author='Cubature Atlas numerical search',method='Fixed positive base and triangular trace supports with Gauss–Newton interior orbit removal; '+d['method'],reproduce=dict(script='code/pyramid_sbp_warm.py',seed=a.seed,command=(d.get('reproduce',{}).get('command','')+' && ' if d.get('reproduce',{}).get('command') else '')+'python code/pyramid_sbp_warm.py --from-rule '+str(a.from_rule)+(' --add-traces' if a.add_traces else '')+' --degree '+str(n)+' --seconds '+str(a.seconds)+' --seed '+str(a.seed)+' --out results'),nodes=X.tolist(),weights=W.tolist())
        a.out.mkdir(parents=True,exist_ok=True)
        write_rule(a.out/(rid+'.json'),rec)
        print('ACCEPT',rid,err,min(W),pdist(X).min(),flush=True)
        return True
    if a.add_traces:
        r,e=s.solve(r,200,tol=4e-15,stall=22)
        print('trace initial fit',e,flush=True)
        if e>1e-12:return
    save(r)
    while time.monotonic()<stop:
        eligible=np.flatnonzero(~r.boundary())
        order=eligible[np.argsort(r.w[eligible]/r.size()[eligible]*rng.uniform(.7,1.3,len(eligible)))]
        for o in order:
            if time.monotonic()>stop:break
            q,err=s.solve(r.drop(o),120,tol=4e-15,stall=18)
            if err<1e-12 and save(q):
                r=q
                break
            print('fail',q.points(),err,flush=True)
        else:
            break

if __name__=='__main__':main()
