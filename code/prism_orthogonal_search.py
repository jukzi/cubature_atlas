"""Refit full D3h prism orbits with orthogonal averaged triangle/Legendre moments."""
from search_memory import dense_element_budget
import argparse
import itertools
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.special import eval_jacobi, eval_legendre
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import build_atlas as atlas
from rule_io import load_rule, write_rule

PERM=np.array(list(itertools.permutations(range(3))))

def triangle_degree(d,B,grad):
    """Average Dubiner polynomials of exact degree d over all triangle permutations."""
    Q=B[:,PERM].reshape(-1,3)
    x,y=Q[:,0],Q[:,1]
    h=Q[:,0]+Q[:,2]
    u=2*x/h-1
    v=2*y-1
    i=np.arange(d+1)[:,None]
    j=d-i
    t=eval_jacobi(i,0,0,u)
    a=eval_jacobi(j,2*i+1,0,v)
    scale=np.sqrt((2*i+1)*(d+1))
    w=h**i
    F=(scale*w*t*a).reshape(d+1,len(B),6).mean(2)
    if not grad:
        return F
    dt=np.where(i>0,(i+1)/2*eval_jacobi(np.maximum(i-1,0),1,1,u),0)
    da=np.where(j>0,(j+2*i+2)/2*eval_jacobi(np.maximum(j-1,0),2*i+2,1,v),0)
    dx=scale*w*a*dt*2/h
    dy=scale*w*(2*t*da+a*(dt*2*x/h**2-i*t/h))
    dx,dy=dx.reshape(d+1,len(B),6),dy.reshape(d+1,len(B),6)
    D=np.zeros((d+1,len(B),3))
    for k,p in enumerate(PERM):
        D[:,:,p[0]]+=dx[:,:,k]/6
        D[:,:,p[1]]+=dy[:,:,k]/6
    return F,D

class System:
    def __init__(self,n):
        self.n=n
        rng=np.random.default_rng(42)
        B=rng.dirichlet([1,1,1],max(100,4*n))
        self.proj=[]
        for d in range(n+1):
            count=sum(1 for b in range(d//3+1) if (d-3*b)%2==0)
            if not count:
                continue
            U,S,V=np.linalg.svd(triangle_degree(d,B,False),full_matrices=False)
            if S[count-1]<1e-8 or (count<len(S) and S[count]>1e-8*S[0]):
                raise ValueError(f'wrong invariant rank {d} {S}')
            self.proj.append((d,np.ones((1,1)) if d==0 else U[:,:count].T))
        self.K=sum(len(P)*((n-d)//2+1) for d,P in self.proj)

    def evaluate(self,B,z):
        F,G,H=[],[],[]
        for d,P in self.proj:
            T,D=triangle_degree(d,B,True)
            T=P@T
            D=np.einsum('am,mri->ari',P,D,optimize=True)
            for k in range(0,self.n-d+1,2):
                v=np.sqrt(2*k+1)*eval_legendre(k,z)
                dv=np.sqrt(2*k+1)*(k+1)/2*eval_jacobi(k-1,1,1,z) if k else np.zeros_like(z)
                F.append(T*v)
                G.append(D*v[None,:,None])
                H.append(T*dv)
        return np.concatenate(F),np.concatenate(G),np.concatenate(H)

def orbits(X,W):
    groups={}
    for p,w in zip(X,W):
        a,b,c=sorted([p[0],p[1],1-p[0]-p[1]])
        if c-a<1e-8:
            a=b=c=1/3
        elif b-a<1e-8:
            a=b=(a+b)/2
            c=1-a-b
        elif c-b<1e-8:
            b=c=(1-a)/2
        z=abs(p[2]) if abs(p[2])>1e-9 else 0.
        key=tuple(np.round([a,b,c,z],9))
        r=groups.setdefault(key,[a,b,c,z,0.])
        r[4]+=w
    return np.array(list(groups.values()))

def expand(rows):
    X,W=[],[]
    for a,b,c,z,w in rows:
        pts=sorted({(x,y,h) for x,y,_ in itertools.permutations((a,b,c)) for h in (z,-z)})
        X.extend(pts)
        W.extend([w/len(pts)]*len(pts))
    return np.array(X),np.array(W)

def directions(rows):
    out=[]
    for a,b,c,z,w in rows:
        D=[]
        if a!=c:
            if a==b:
                D.append([1,1,-2])
            elif b==c:
                D.append([-2,1,1])
            else:
                D.extend([[1,-1,0],[0,1,-1]])
        out.append((np.array(D).reshape(-1,3),z!=0))
    return out

def fit(sys,rows,deadline,max_nfev=100):
    dirs=directions(rows)
    R=len(rows)
    # Unconstrained orbit variables with smooth positivity/interior maps.
    v=list(np.log(rows[:,4]))
    for (D,z),(a,b,c,h,w) in zip(dirs,rows):
        if len(D):
            v.extend(np.linalg.lstsq(D.T,np.log([a,b,c]),rcond=None)[0])
        if z:
            v.append(np.arctanh(h))
    if len(v)<sys.K:
        return None
    v=np.array(v)
    def decode(v):
        B,z,grad=[],[],[]
        p=R
        for D,has_z in dirs:
            k=len(D)
            x=v[p:p+k]@D
            x=np.exp(x-x.max())
            b=x/x.sum()
            B.append(b)
            J=(np.diag(b)-np.outer(b,b))@D.T
            p+=k
            h=np.tanh(v[p]) if has_z else 0.
            p+=has_z
            z.append(h)
            grad.append((J,1-h*h if has_z else None))
        return np.array(B),np.array(z),np.exp(v[:R]),grad
    cache=[None,None,None]
    def run(v):
        if time.monotonic()>deadline:
            raise TimeoutError
        if cache[0] is not None and np.array_equal(v,cache[0]):
            return cache[1],cache[2]
        B,z,w,ds=decode(v)
        F,G,H=sys.evaluate(B,z)
        r=F@w
        r[0]-=1
        J=np.empty((sys.K,len(v)))
        J[:,:R]=F*w
        p=R
        for i,(D,dz) in enumerate(ds):
            k=D.shape[1]
            J[:,p:p+k]=w[i]*G[:,i,:]@D
            p+=k
            if dz is not None:
                J[:,p]=w[i]*H[:,i]*dz
                p+=1
        cache[:]=[v.copy(),r,J]
        return r,J
    try:
        # Keep logarithmic sizes bounded to avoid vanishing weights/floating overflow.
        x=least_squares(lambda v:run(v)[0],v,jac=lambda v:run(v)[1],bounds=(-20,20),method='trf',x_scale='jac',max_nfev=max_nfev,ftol=1e-13,xtol=1e-13,gtol=1e-13)
        v=x.x.copy()
        r,J=run(v)
        for polish in range(20):
            if np.max(abs(r))<=2e-14:
                break
            step=np.linalg.lstsq(J,-r,rcond=1e-14)[0]
            accepted=False
            for scale in (1.,.5,.25,.125):
                if np.max(abs(v+scale*step))>20:
                    continue
                rr,JJ=run(v+scale*step)
                if np.linalg.norm(rr)<np.linalg.norm(r):
                    v,r,J=v+scale*step,rr,JJ
                    accepted=True
                    break
            if not accepted:
                break
        if np.max(abs(r))>1e-12:
            print('nonconvergence',np.linalg.norm(r),flush=True)
            return
        B,z,w,_=decode(v)
        return np.c_[B,abs(z),w]
    except (TimeoutError,ValueError,np.linalg.LinAlgError):
        return None

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--from-rule',type=Path,required=True)
    ap.add_argument('--degree',type=int,required=True)
    ap.add_argument('--seconds',type=float,default=120)
    ap.add_argument('--tries',type=int,default=12)
    ap.add_argument('--skip',type=int,default=0)
    ap.add_argument('--max-nfev',type=int,default=100)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.degree<1 or a.seconds<=0 or a.tries<1 or a.skip<0 or a.max_nfev<1:
        ap.error("positive degree, seconds, tries and iterations required")
    src=load_rule(a.from_rule)
    if src.get("domain")!="prism" or src.get("degree",0)<a.degree or src.get("symmetry")!="full" or src.get("quality")!="PI":
        ap.error("expected a full-symmetric positive interior prism source of sufficient degree")
    X,W=map(np.asarray,(src['nodes'],src['weights']))
    if W.min()<=0 or atlas.margin("prism",X)<=0:
        ap.error("source must have strictly positive weights and interior points")
    rows=orbits(X,W)
    if len(expand(rows)[1])!=len(W):
        raise ValueError('orbit reconstruction changed count')
    sys=System(a.degree)
    if sys.K*(sys.K+len(rows)*8)>dense_element_budget():
        ap.error("invariant system exceeds dense budget")
    end=time.monotonic()+a.seconds
    n=len(W)
    print('start',n,'orbits',len(rows),'equations',sys.K,'unknowns',sum(1+len(D)+z for D,z in directions(rows)),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    while time.monotonic()<end:
        accepted=False
        for i in np.argsort(rows[:,4])[a.skip:a.skip+a.tries]:
            candidate=np.delete(rows,i,axis=0)
            m=len(expand(candidate)[1])
            print('trial',n,'->',m,flush=True)
            sol=fit(sys,candidate,min(end,time.monotonic()+max(20,a.seconds/a.tries)),a.max_nfev)
            if sol is None:
                continue
            X,W=expand(sol)
            if len(W)!=m or W.min()<=0 or atlas.margin('prism',X)<=0 or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-6 or atlas.moment_residual('prism',a.degree,X,W)>atlas.RES_TOL or atlas.rule_symmetry_key(dict(domain='prism',nodes=X,weights=W))!='full':
                continue
            rid=f'CA-W3-{a.degree:02d}-{m}-PI-MSYM'
            method=f'Orthogonal D3h Dubiner/Legendre orbit refit from {src["id"]}, actual orbit deletion {n}→{m}. '+src.get('method','')
            command=shlex.join(['python','code/prism_orthogonal_search.py','--from-rule',str(a.from_rule),'--degree',str(a.degree),'--seconds',str(a.seconds),'--tries',str(a.tries),'--skip',str(a.skip),'--max-nfev',str(a.max_nfev),'--out','DIR'])
            rule=dict(id=rid,domain='prism',dimension=3,degree=a.degree,points=m,quality='PI',family='minimal_fully_symmetric',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',source=src.get('source',''),method=method,reproduce=dict(script='code/prism_orthogonal_search.py',seed=42,command=command),nodes=X.tolist(),weights=W.tolist())
            write_rule(a.out/(rid+'.json'),rule)
            print('Accepted',rid,flush=True)
            rows,n=sol,m
            accepted=True
            break
        if not accepted:
            break

if __name__=='__main__':
    main()
