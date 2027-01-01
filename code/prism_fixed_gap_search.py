"""Fixed-weight prism orbit refits with positive barycentric gaps."""
from search_memory import dense_element_budget
import argparse
import itertools
import sys
import shlex
import time
from pathlib import Path
import numpy as np
from scipy.special import expit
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



def fit(sys, rows, mode, deadline, maxeval=250, orbit_sep=0.):
    counts=np.array([len(expand(row[None,:])[1]) for row in rows])
    variables=[]
    transforms=[]
    eps=.0002
    T=np.array([[1/3,0,0],[1/3,1/2,0],[1/3,1/2,1.]])
    for a,b,c,z,w in rows:
        active=[0]
        if b>a:
            active.append(1)
        if c>b:
            active.append(2)
        M=T[:,active]
        transforms.append((M,z!=0))
        v=np.array([3*a,2*(b-a),c-b])[active]
        v=np.maximum((v-eps)/(1-len(active)*eps),1e-10)
        variables.extend(np.log(v[:-1]/v[-1]))
        if z!=0:
            x=np.clip((z-eps)/(1-2*eps),1e-8,1-1e-8)
            variables.append(np.log(x/(1-x)))
    u=np.clip(np.array(variables),-19.9,19.9)
    if len(u)<sys.K-1 or sys.K*(len(u)+sys.K+4*len(rows))>dense_element_budget():
        return None
    def decode(v):
        B,z,grad=[],[],[]
        p=0
        for M,has_z in transforms:
            k=M.shape[1]-1
            q=np.r_[v[p:p+k],0.]
            q=np.exp(q-q.max())
            q/=q.sum()
            b=M@(eps+(1-(k+1)*eps)*q)
            J=(1-(k+1)*eps)*M@(np.diag(q)-np.outer(q,q))[:,:k]
            p+=k
            h=expit(v[p]) if has_z else 0.
            p+=has_z
            z.append(eps+(1-2*eps)*h if has_z else 0.)
            B.append(b)
            grad.append((J,(1-2*eps)*h*(1-h) if has_z else None))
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
                    J[:,p]-=w[i]*(F[:,i]-r)*z[i]*dz/(1-z[i]*z[i])
                p+=1
        if orbit_sep>0 and len(B)>1:
            # Keep distinct orbit representatives apart during the fit. This
            # adds a zero-at-feasibility hinge, never relaxes the exact moment
            # or expanded-node checks below. Sorted barycentric coordinates
            # and |z| are canonical representatives of identical D3h orbits.
            P=np.c_[B,z]
            dist,idx=cKDTree(P).query(P,k=2)
            nearest=np.where(idx[:,1]==np.arange(len(P)),idx[:,0],idx[:,1])
            separation=dist[:,1]
            gap=np.maximum(0.,orbit_sep-separation)
            if not np.any(gap):
                return np.r_[r[1:],gap],np.vstack((J[1:],np.zeros((len(B),len(v)))))
            Dcoord=np.zeros((len(B),4,len(v)))
            off=0
            for i,(D,dz) in enumerate(ds):
                k=D.shape[1]
                Dcoord[i,:3,off:off+k]=D
                off+=k
                if dz is not None:
                    Dcoord[i,3,off]=dz
                    off+=1
            Dj=np.zeros((len(B),len(v)))
            for i in np.flatnonzero(gap):
                j=nearest[i]
                delta=P[i]-P[j]
                if separation[i]>1e-15:
                    delta/=separation[i]
                else:
                    delta=np.array([1.,0.,0.,0.])
                Dj[i]=-delta@(Dcoord[i]-Dcoord[j])
            return np.r_[r[1:],gap],np.vstack((J[1:],Dj))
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
            print('rejected geometry/full check',len(W),'nearest',cKDTree(X).query(X,k=2)[0][:,1].min(),'margin',atlas.margin('prism',X),flush=True)
            return None
        return sol,X,W
    except (TimeoutError,ValueError,np.linalg.LinAlgError) as e:
        print(type(e).__name__,str(e),flush=True)
        return None

def augment(rows,n,rng,mode):
    B=np.sort(rng.dirichlet([.5,.5,.5],size=4096),axis=1)
    z=np.cos(rng.uniform(.025,np.pi/2-.025,len(B)))
    P=np.c_[B,z]
    # Farthest points in independent reference-angle coordinates.
    def ang(X):
        return np.c_[np.sqrt(X[:,:3]),np.arcsin(X[:,3])]
    candidates=ang(P)
    d=cKDTree(ang(rows[:,:4])).query(candidates)[0]
    for _ in range(n):
        i=np.argmax(d)
        rows=np.vstack([rows,np.r_[P[i],1.]])
        d=np.minimum(d,np.linalg.norm(candidates-candidates[i],axis=1))
    return rows

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--from-rule',type=Path,required=True)
    a.add_argument('--degree',type=int,required=True)
    a.add_argument('--mode',choices=('TW','EQW'),required=True)
    a.add_argument('--add-orbits',nargs='+',type=int,required=True)
    a.add_argument('--seed',type=int,default=42)
    a.add_argument('--seconds',type=int,default=240)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--largest-first',action='store_true')
    a.add_argument('--drop-batch',type=int,default=1)
    p=a.parse_args()
    if not 2<=p.degree<=35 or p.seconds<=0 or p.drop_batch<1 or min(p.add_orbits)<0:
        a.error('invalid degree, count or search budget')
    src=load_rule(p.from_rule)
    X,W=map(np.asarray,(src['nodes'],src['weights']))
    if src.get('domain')!='prism' or src.get('degree',0)<p.degree or src.get('quality')!='PI' or src.get('symmetry')!='full':
        a.error('expected a full-symmetric PI prism source of sufficient degree')
    initial=orbits(X,W)
    sys=System(p.degree)
    end=time.monotonic()+p.seconds
    rng=np.random.default_rng(p.seed)
    p.out.mkdir(parents=True,exist_ok=True)
    cmd=shlex.join(['python','code/prism_fixed_gap_search.py','--from-rule',str(p.from_rule),'--degree',str(p.degree),'--mode',p.mode,'--add-orbits',*map(str,p.add_orbits),'--seed',str(p.seed),'--seconds',str(p.seconds),'--out',str(p.out)])
    if p.largest_first:
        cmd+=' --largest-first'
    cmd+=f' --drop-batch {p.drop_batch}'
    family='theoretical_weights' if p.mode=='TW' else 'equal_weights'
    for k in p.add_orbits:
        if time.monotonic()>end:
            return
        rows=augment(initial,k,rng,p.mode)
        print('start',len(expand(rows)[1]),'added',k,flush=True)
        sol=fit(sys,rows,p.mode,min(end,time.monotonic()+100),500)
        if sol is not None:
            rows,X,W=sol
            break
    else:
        return
    start=len(W)
    def save(X,W):
        n=len(W)
        rid=f'CA-W3-{p.degree:02d}-{n}-PI-{p.mode}'
        rule=dict(id=rid,domain='prism',degree=p.degree,dimension=3,points=n,family=family,quality='PI',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',source=src.get('source',''),method=f'Positive ordered barycentric gaps and added farthest angular D3h orbits to {src["id"]}, fixed {p.mode} weights (not variables), complete orthogonal Dubiner/Legendre moments; genuine refit and orbit deletion {start} to {n}. '+src.get('method',''),reproduce=dict(script='code/prism_fixed_gap_search.py',seed=p.seed,command=cmd),nodes=X.tolist(),weights=W.tolist())
        write_rule(p.out/(rid+'.json'),rule)
        print('Accepted',rid,flush=True)
    save(X,W)
    while time.monotonic()<end:
        accepted=False
        order=np.argsort([-len(expand(row[None,:])[1]) for row in rows],kind='stable') if p.largest_first else np.argsort(rows[:,4])
        for j in range(min(8,len(order)-p.drop_batch+1)):
            if time.monotonic()>end:
                break
            sol=fit(sys,np.delete(rows,order[j:j+p.drop_batch],axis=0),p.mode,min(end,time.monotonic()+35),250)
            if sol is not None:
                rows,X,W=sol
                save(X,W)
                accepted=True
                break
        if not accepted:
            break
if __name__=='__main__':main()
