"""Fixed equal weights on tetrahedra with positive barycentric gaps."""
from search_memory import dense_element_budget
import argparse
import time
import shlex
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import build_atlas as atlas
from rule_io import load_rule,write_rule
import sym_elim as se
from tetra_orbit_chain import AnalyticTetraBasis,build_invariant_blocks,FastOrbitProblem

def augment(G,orbs,X,add,rng):
    if not add:
        return list(orbs)
    P=rng.dirichlet(np.ones(4),size=8192)[:,1:]
    d=cKDTree(X).query(P)[0]
    ob=se.Orbit(G,(tuple(range(4)),))
    out=list(orbs)
    for _ in range(add):
        i=int(np.argmax(d))
        x=P[i]
        q=se.duffy_inv(np.linalg.lstsq(ob.E,x-ob.F[0],rcond=None)[0])
        out.append((ob,q,1.))
        for g in G:
            y=se.apply(g,x[None])[0]
            d=np.minimum(d,np.linalg.norm(P-y,axis=1))
    return out

def fit(G,basis,blocks,M,orbs,deadline,maxiter):
    prob=FastOrbitProblem(basis,blocks,M)
    x0=prob.setup(orbs)
    nq=prob.off[-1]
    N=int(prob.size.sum())
    if nq<M-1 or (M-1)*(M-1+nq)>dense_element_budget():
        return None
    w=np.full(prob.n,1/(6*N))
    P,_=prob.points(x0)
    B=se.bary(P)
    transforms=[]
    variables=[]
    eps=.001
    for ob,b in zip(prob.ob,B):
        groups=[np.flatnonzero(row>0) for row in se.bary(ob.F)]
        groups.sort(key=lambda i: b[i].mean())
        count=np.array([len(g) for g in groups])
        T=np.zeros((4,len(groups)))
        for j in range(len(groups)):
            T[np.concatenate(groups[j:]),j]=1/count[j:].sum()
        vals=np.array([b[g].mean() for g in groups])
        mass=np.diff(np.r_[0.,vals])*np.cumsum(count[::-1])[::-1]
        g=np.maximum((mass-eps)/(1-len(groups)*eps),1e-8)
        variables.extend(np.log(g[:-1]/g[-1]))
        transforms.append(T)
    q=np.clip(np.array(variables),-16,16)
    def decode(v):
        P,J=[],[]
        for i,T in enumerate(transforms):
            vals=np.r_[v[prob.off[i]:prob.off[i+1]],0.]
            g=np.exp(vals-vals.max())
            g/=g.sum()
            P.append((T@(eps+(1-len(g)*eps)*g))[1:])
            J.append((1-len(g)*eps)*T[1:]@(np.diag(g)-np.outer(g,g))[:,:-1])
        return np.array(P),J
    def calc(v,jac=False):
        P,J=decode(v)
        sw=prob.size*w
        if not jac:
            raw=basis.raw_values(P)
            return prob._project_raw_rows((sw@raw)[None])[0]-prob.T
        raw,ds=basis.raw_basis(P)
        r=prob._project_raw_rows((sw@raw)[None])[0]-prob.T
        grad=np.stack([prob._project_raw_rows(d) for d in ds])
        A=np.empty((M,nq))
        for i,D in enumerate(J):
            A[:,prob.off[i]:prob.off[i+1]]=sw[i]*grad[:,i,:].T@D
        return r,A
    r=calc(q)
    damping=1e-4
    for it in range(maxiter):
        if max(abs(r))<=2e-14 or time.monotonic()>deadline:
            break
        r,J=calc(q,True)
        J=J[1:]
        y=r[1:]
        s=1/np.maximum(np.linalg.norm(J,axis=0),.02)
        A=J*s
        H=A@A.T
        diag=np.trace(H)/len(H)
        for k in range(10):
            if time.monotonic()>deadline:
                break
            try:
                step=-s*(A.T@cho_solve(cho_factor(H+damping*diag*np.eye(len(H)),lower=True),y))
            except np.linalg.LinAlgError:
                damping*=5
                continue
            v=np.clip(q+min(1.,1./max(1e-100,np.max(abs(step))))*step,-16,16)
            rr=calc(v)
            if rr@rr<r@r:
                q,r=v,rr
                damping=max(damping/3,1e-14)
                break
            damping*=5
        else:
            break
    err=max(abs(r))
    print('fit',N,'max',err,flush=True)
    if err>1e-13:
        return None
    P,_=decode(q)
    newq=np.concatenate([se.duffy_inv(np.linalg.lstsq(o.E,p-o.F[0],rcond=None)[0]) if o.e else np.zeros(0) for o,p in zip(prob.ob,P)])
    X,W=se.expand(G,prob,np.r_[newq,w])
    near=cKDTree(X).query(X,k=2)[0][:,1].min()
    margin=atlas.margin('tetra',X)
    mono=atlas.moment_residual('tetra',basis.deg,X,W)
    print('geometry',len(W),'nearest',near,'margin',margin,'mono',mono,flush=True)
    if len(W)!=N or margin<=0 or near<1e-5 or mono>atlas.RES_TOL:
        return None
    out=[(ob,newq[prob.off[i]:prob.off[i+1]],w[i]) for i,ob in enumerate(prob.ob)]
    return out,X,W

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--from-rule',type=Path)
    a.add_argument('--lattice',nargs='+',type=int)
    a.add_argument('--group',choices=('d2','s4'),default='d2')
    a.add_argument('--degree',type=int,required=True)
    a.add_argument('--add-orbits',nargs='+',type=int,default=[0])
    a.add_argument('--seed',type=int,default=42)
    a.add_argument('--seconds',type=int,default=180)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--maxiter',type=int,default=100)
    a.add_argument('--drop-batch',type=int,default=1)
    a.add_argument('--nearest-first',action='store_true')
    p=a.parse_args()
    if p.drop_batch<1 or p.seconds<=0 or p.degree<2:
        a.error('positive search budget, batch size and degree required')
    if (p.from_rule is None)==(p.lattice is None):
        a.error('choose exactly one warm source or uniform lattice')
    G=se.make_group(se.GENS[p.group])
    if p.from_rule:
        src=load_rule(p.from_rule)
        X,W=map(np.asarray,(src['nodes'],src['weights']))
        initial=se.decompose(G,X,W)
    else:
        src={'id':'uniform simplex lattice','method':'Uniform positive integer-composition simplex lattice.'}
        X=W=initial=None
    basis=AnalyticTetraBasis(p.degree)
    blocks,M=build_invariant_blocks(G,basis,p.seed)
    print('invariant equations',M,flush=True)
    end=time.monotonic()+p.seconds
    rng=np.random.default_rng(p.seed)
    p.out.mkdir(parents=True,exist_ok=True)
    for add in (p.lattice or p.add_orbits):
        if time.monotonic()>end:
            return
        if p.lattice:
            k=add
            X=np.array([(i+.3,j+.3,h+.3) for i in range(k+1) for j in range(k-i+1) for h in range(k-i-j+1)])/(k+1.2)
            W=np.full(len(X),1/(6*len(X)))
            orbs=se.decompose(G,X,W)
        else:
            orbs=augment(G,initial,X,add,rng)
        print('start',sum(o.size for o,_,_ in orbs),flush=True)
        sol=fit(G,basis,blocks,M,orbs,min(end,time.monotonic()+100),p.maxiter)
        if sol is not None:
            orbs,P,W=sol
            break
    else:
        return
    start=len(W)
    cmd=shlex.join(['python','code/tetra_equal_gap_refit.py','--degree',str(p.degree),'--group',p.group,'--seed',str(p.seed),'--seconds',str(p.seconds),'--maxiter',str(p.maxiter),'--out',str(p.out)]+(['--lattice',*map(str,p.lattice)] if p.lattice else ['--from-rule',str(p.from_rule),'--add-orbits',*map(str,p.add_orbits)]))
    if p.nearest_first:
        cmd+=' --nearest-first'
    cmd+=' --drop-batch '+str(p.drop_batch)
    if src.get('reproduce',{}).get('command'):
        cmd=src['reproduce']['command']+' && '+cmd
    def save(X,W):
        n=len(W)
        rid=f'CA-T3-{p.degree:02d}-{n}-PI-EQW'
        rule=dict(id=rid,domain='tetra',degree=p.degree,dimension=3,points=n,family='equal_weights',quality='PI',symmetry=atlas.rule_symmetry_key(dict(domain='tetra',nodes=X,weights=W)),origin='found',status='proposed',author='Cubature Atlas numerical search',method=f'{p.group} fixed equal weights, positive ordered barycentric gaps, analytic block-invariant Dubiner refit from {src["id"]} plus farthest uniform-simplex orbits; true orbit removal {start} to {n}. '+src.get('method',''),reproduce=dict(script='code/tetra_equal_gap_refit.py',seed=p.seed,command=cmd),nodes=X.tolist(),weights=W.tolist())
        write_rule(p.out/(rid+'.json'),rule)
        print('Accepted',rid,flush=True)
    save(P,W)
    while time.monotonic()<end:
        if p.nearest_first:
            pr=FastOrbitProblem(basis,blocks,M)
            reps,_=pr.points(pr.setup(orbs))
            B=np.sort(se.bary(reps),axis=1)
            dist=cKDTree(B).query(B,k=2)[0][:,1]
            candidates=sorted(range(len(orbs)),key=lambda i:(dist[i],-orbs[i][0].size))
        else:
            candidates=sorted(range(len(orbs)),key=lambda i:orbs[i][0].size,reverse=True)
        batches=[set(candidates[i:i+p.drop_batch]) for i in range(0,min(4*p.drop_batch,len(candidates)),p.drop_batch)]
        for drop in batches:
            if time.monotonic()>end:
                return
            sol=fit(G,basis,blocks,M,[o for i,o in enumerate(orbs) if i not in drop],min(end,time.monotonic()+35),p.maxiter)
            if sol is not None:
                orbs,P,W=sol
                save(P,W)
                break
        else:
            break
if __name__=='__main__':main()
