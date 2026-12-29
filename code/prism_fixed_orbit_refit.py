"""Prescribed theoretical/equal weight refit of D3h prism orbits."""
from search_memory import dense_element_budget
import argparse
import itertools
import sys
import shlex
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import eval_jacobi, eval_legendre
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_atlas as atlas
from rule_io import load_rule,write_rule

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



def fit(sys, rows, mode, deadline, maxeval=250):
    dirs=directions(rows)
    counts=np.array([len(expand(row[None,:])[1]) for row in rows])
    variables=[]
    for (D,z),(a,b,c,h,w) in zip(dirs,rows):
        if len(D):
            variables.extend(np.linalg.lstsq(D.T,np.log([a,b,c]),rcond=None)[0])
        if z:
            variables.append(np.arctanh(h))
    u=np.array(variables)
    if len(u)<sys.K-1 or sys.K*(len(u)+sys.K+4*len(rows))>dense_element_budget():
        return None
    def decode(v):
        B,z,grad=[],[],[]
        p=0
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
        B=np.array(B)
        z=np.array(z)
        rho=np.sqrt(np.prod(B,axis=1)*(1-z*z)) if mode=='TW' else np.ones(len(rows))
        w=counts*rho
        w/=w.sum()
        return B,z,w,grad
    def calc(v):
        if time.monotonic()>deadline:
            raise TimeoutError
        B,z,w,ds=decode(v)
        F,G,H=sys.evaluate(B,z)
        r=F@w
        J=np.empty((sys.K,len(v)))
        p=0
        for i,(D,dz) in enumerate(ds):
            k=D.shape[1]
            J[:,p:p+k]=w[i]*G[:,i,:]@D
            if mode=='TW':
                J[:,p:p+k]+=w[i]*np.outer(F[:,i]-r,.5*np.sum(D/B[i,:,None],axis=0))
            p+=k
            if dz is not None:
                J[:,p]=w[i]*H[:,i]*dz
                if mode=='TW':
                    J[:,p]-=w[i]*(F[:,i]-r)*z[i]
                p+=1
        return r[1:],J[1:]
    cache=[None,None]
    def run(v):
        if cache[0] is None or not np.array_equal(v,cache[0]):
            cache[:]=[v.copy(),calc(v)]
        return cache[1]
    try:
        result=least_squares(lambda v:run(v)[0],u,jac=lambda v:run(v)[1],bounds=(-20,20),method='trf',x_scale='jac',max_nfev=maxeval,ftol=1e-13,xtol=1e-13,gtol=1e-13)
        v=result.x.copy()
        r,J=calc(v)
        for _ in range(12):
            if np.max(abs(r))<=2e-14:
                break
            step=np.linalg.lstsq(J,-r,rcond=1e-14)[0]
            for alpha in (1.,.5,.25,.125):
                if np.max(abs(v+alpha*step))>=20:
                    continue
                rr,JJ=calc(v+alpha*step)
                if np.linalg.norm(rr)<np.linalg.norm(r):
                    v,r,J=v+alpha*step,rr,JJ
                    break
            else:
                break
        print('fit',int(counts.sum()),'variables',len(v),'max',np.max(abs(r)),flush=True)
        if np.max(abs(r))>1e-13:
            return None
        B,z,w,_=decode(v)
        sol=np.c_[B,abs(z),w]
        X,W=expand(sol)
        rho=np.sqrt(np.prod(np.c_[X[:,:2],1-X[:,:2].sum(axis=1)],axis=1)*(1-X[:,2]**2)) if mode=='TW' else np.ones(len(W))
        W=rho/rho.sum()
        if len(W)!=counts.sum() or W.min()<=0 or atlas.margin('prism',X)<=0 or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-5 or atlas.moment_residual('prism',sys.n,X,W)>atlas.RES_TOL or atlas.rule_symmetry_key(dict(domain='prism',nodes=X,weights=W))!='full':
            return None
        return sol,X,W
    except (TimeoutError,ValueError,np.linalg.LinAlgError):
        return None

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--from-rule',type=Path,required=True)
    a.add_argument('--degree',type=int,required=True)
    a.add_argument('--mode',choices=('TW','EQW'),required=True)
    a.add_argument('--seconds',type=int,default=240)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--tries',type=int,default=8)
    p=a.parse_args()
    if not 2<=p.degree<=35 or p.seconds<=0 or p.tries<1:
        a.error('invalid degree or search budget')
    src=load_rule(p.from_rule)
    X,W=map(np.asarray,(src['nodes'],src['weights']))
    if src.get('domain')!='prism' or src.get('degree',0)<p.degree or src.get('quality')!='PI' or src.get('symmetry')!='full':
        a.error('expected a full-symmetric PI prism source of sufficient degree')
    rows=orbits(X,W)
    if len(expand(rows)[1])!=len(W):
        a.error('orbit reconstruction changed point count')
    sys=System(p.degree)
    end=time.monotonic()+p.seconds
    p.out.mkdir(parents=True,exist_ok=True)
    first=fit(sys,rows,p.mode,min(end,time.monotonic()+100),500)
    if first is None:
        return
    rows,X,W=first
    family='theoretical_weights' if p.mode=='TW' else 'equal_weights'
    cmd=shlex.join(['python','code/prism_fixed_orbit_refit.py','--from-rule',str(p.from_rule),'--degree',str(p.degree),'--mode',p.mode,'--seconds',str(p.seconds),'--tries',str(p.tries),'--out',str(p.out)])
    def save(X,W):
        n=len(W)
        rid=f'CA-W3-{p.degree:02d}-{n}-PI-{p.mode}'
        rule=dict(id=rid,domain='prism',degree=p.degree,dimension=3,points=n,family=family,quality='PI',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',source=src.get('source',''),method=f'Fixed {p.mode} weights (not variables), complete D3h orthogonal Dubiner/Legendre moments; genuine refit and orbit deletion {src["points"]} to {n}. '+src.get('method',''),reproduce=dict(script='code/prism_fixed_orbit_refit.py',seed=42,command=cmd),nodes=X.tolist(),weights=W.tolist())
        write_rule(p.out/(rid+'.json'),rule)
        print('Accepted',rid,flush=True)
    save(X,W)
    while time.monotonic()<end:
        accepted=False
        for j in np.argsort(rows[:,4])[:p.tries]:
            if time.monotonic()>end:
                break
            sol=fit(sys,np.delete(rows,j,axis=0),p.mode,min(end,time.monotonic()+40),250)
            if sol is not None:
                rows,X,W=sol
                save(X,W)
                accepted=True
                break
        if not accepted:
            break
if __name__=='__main__':main()
