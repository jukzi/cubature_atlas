"""Remove interior D2 orbits while retaining all cone facet quadrature nodes."""
import argparse, math, shlex, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist
from cone_sym_continue import Basis
import build_atlas as a
from boundary_check import is_boundary_collocated
from atlas_symmetry import rule_symmetry_key
from rule_io import load_rule, write_rule

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--seconds',type=int,default=120)
    parser.add_argument('--fast',action='store_true')
    parser.add_argument('--mass-floor',type=float,default=1e-10)
    parser.add_argument('--polish-start',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    o=parser.parse_args()
    src=load_rule(o.source)
    X=np.asarray(src['nodes'])
    W=np.asarray(src['weights'])
    groups={}
    for x,w in zip(X,W):
        p=np.r_[np.abs(x[:2]), x[2]]
        groups.setdefault(tuple(np.round(p,12)),[]).append((p,w))
    P=[]
    for group in groups.values():
        x=np.mean([v[0] for v in group],axis=0)
        r=np.linalg.norm(x[:2])
        z=x[2]
        t=math.atan2(x[1],x[0])
        b=abs(z-1)<1e-10 or abs(r-z)<1e-10
        P.append([r,z,t,sum(v[1] for v in group)/a.VOL['cone'],len(group),b])
    P=np.asarray(P)
    end=time.monotonic()+o.seconds
    B=Basis(o.degree,2)
    target=np.zeros(B.E)
    target[0]=1
    o.out.mkdir(exist_ok=True,parents=True)
    def fit(S,stop):
        S=S.copy()
        idx=np.flatnonzero(S[:,5]==0)
        ir=idx[S[idx,4]>1]
        iz=idx
        it=idx[S[idx,4]==4]
        R,Z,T,M=S[:,:4].T
        A=np.divide(R,Z,out=np.zeros_like(R),where=Z!=0)
        nr,nz,nt=map(len,(ir,iz,it))
        ns=nr+nz+nt
        q=np.r_[A[ir],Z[iz],T[it],M]
        lo=np.r_[np.full(ns,1e-6),np.full(len(S),o.mass_floor)]
        hi=np.r_[np.ones(nr+nz)-1e-6,np.full(nt,np.pi/2-1e-6),np.ones(len(S))]
        class Timeout(Exception): pass
        def decode(q):
            x=A.copy()
            z=Z.copy()
            t=T.copy()
            x[ir]=q[:nr]
            z[iz]=q[nr:nr+nz]
            t[it]=q[nr+nz:ns]
            return x,z,t,q[ns:]
        def ev(q,jac=False):
            if time.monotonic()>stop: raise Timeout()
            x,z,t,m=decode(q)
            V,R,Z,T=B(x*z,z,t,jac)
            if jac:
                return np.hstack((R[:,ir]*z[ir]*m[ir],(Z[:,iz]+R[:,iz]*x[iz])*m[iz],T[:,it]*m[it],V))
            return V@m-target
        try:
            q=np.clip(q,lo+1e-11,hi-1e-11)
            if o.fast:
                r=ev(q)
                lam=1e-4
                for _ in range(300):
                    if np.linalg.norm(r)<1e-13:break
                    J=ev(q,True)
                    H=J@J.T
                    scale=np.maximum(np.mean(np.diag(H)),1e-12)
                    for _ in range(12):
                        try:
                            delta=J.T@cho_solve(cho_factor(H+lam*scale*np.eye(len(r))),r)
                        except np.linalg.LinAlgError:
                            lam*=5
                            continue
                        x=np.clip(q-delta,lo+1e-11,hi-1e-11)
                        trial_res=ev(x)
                        if np.linalg.norm(trial_res)<np.linalg.norm(r):
                            q,r=x,trial_res
                            lam=max(1e-13,lam*.3)
                            break
                        lam*=5
                    else:break
                e=np.linalg.norm(r)
            else:
                sol=least_squares(ev,q,jac=lambda q:ev(q,True),bounds=(lo,hi),x_scale='jac',gtol=1e-13,xtol=1e-13,ftol=1e-13,max_nfev=300)
                q,e=sol.x,np.linalg.norm(sol.fun)
        except Timeout:
            print('timeout',int(S[:,4].sum()),flush=True)
            return None
        print('fit',int(S[:,4].sum()),e,flush=True)
        if e>1e-11:return None
        x,z,t,m=decode(q)
        S[:,:4]=np.c_[x*z,z,t,m]
        return S
    def save(S):
        X=[]
        W=[]
        for r,z,t,m,k,b in S:
            x,y=r*np.cos(t),r*np.sin(t)
            if abs(x)<1e-12:x=0
            if abs(y)<1e-12:y=0
            v=sorted(set((s*x,u*y,z) for s in [-1,1] for u in [-1,1]))
            if len(v)!=k:return False
            X.extend(v)
            W.extend([m*a.VOL['cone']/k]*len(v))
        X=np.array(X)
        W=np.array(W)
        n=len(X)
        rid=f'CA-K3-{o.degree:02d}-{n}-PI-SBP'
        rec=dict(id=rid,domain='cone',dimension=3,degree=o.degree,points=n,quality='PI',family='boundary_collocated',status='proposed',origin='found',author='ChatGPT (AI-assisted)',method='D2 interior orbit removal with fixed independent positive facet support and orthonormal cone refit. '+src['method'],reproduce=dict(script='code/cone_boundary_reduce.py',seed=src['reproduce'].get('seed') if src['reproduce'].get('seed') is not None else o.seed,command=src['reproduce']['command']+' && python code/cone_boundary_reduce.py '+shlex.join(sys.argv[1:])),nodes=X.tolist(),weights=W.tolist())
        res=a.moment_residual('cone',o.degree,X,W)
        sym=rule_symmetry_key(rec)
        if res>a.RES_TOL or W.min()<=0 or pdist(X).min()<1e-5 or not is_boundary_collocated('cone',X,W,o.degree,sym):return False
        write_rule(o.out/(rid+'.json'),rec)
        print('ACCEPT',rid,res,W.min(),pdist(X).min(),flush=True)
        return True
    if o.polish_start:
        Q=fit(P,min(end,time.monotonic()+15))
        if Q is None or not save(Q):return
        P=Q
    while time.monotonic()<end:
        idx=np.flatnonzero(P[:,5]==0)
        order=idx[np.argsort(P[idx,3]/P[idx,4])]
        success=False
        for i in order[:8]:
            S=np.delete(P,i,axis=0)
            S[:,3]/=S[:,3].sum()
            Q=fit(S,min(end,time.monotonic()+15))
            if Q is not None and save(Q):
                P=Q
                success=True
                break
        if not success:break
if __name__=='__main__':main()
