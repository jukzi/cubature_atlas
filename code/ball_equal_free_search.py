"""Fixed-weight, interior ball cubature using Cartesian orthogonal polynomials."""
from search_memory import dense_element_budget
import argparse
import math
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ.setdefault(var,"1")
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist
from scipy.special import gammaln
from scipy.stats import qmc
from atlas_kernels import compiled

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from build_atlas import moment_residual
from rule_io import load_rule,write_rule
VOLUME=4*math.pi/3


def _tables(T,S,degree,lam):
    v=np.empty(degree+1);dt=np.empty_like(v);ds=np.empty_like(v)
    v[0]=1.;dt[0]=ds[0]=0.
    if degree:
        v[1]=2*lam*T;dt[1]=2*lam;ds[1]=0.
    for m in range(1,degree):
        a=2*(m+lam)/(m+1);b=(m+2*lam-1)/(m+1)
        v[m+1]=a*T*v[m]-b*S*v[m-1]
        dt[m+1]=a*(v[m]+T*dt[m])-b*S*dt[m-1]
        ds[m+1]=a*T*ds[m]-b*(v[m-1]+S*ds[m-1])
    return v,dt,ds

_tables_fast=compiled(_tables)
# Bind the callee once rather than passing a process-specific Numba dispatcher
# as an argument; the resulting kernel signature is reusable across workers.
_tables_impl = _tables_fast if _tables_fast is not None else _tables

def _basis_kernel(X,degree,rows,norm):
    M=len(rows);N=len(X)
    F=np.empty((M,N));J=np.empty((M,N,3))
    for p in range(N):
        x,y,z=X[p]
        av,at,ass=_tables_impl(x,1-y*y-z*z,degree,.5)
        bv=np.zeros((degree+1,degree+1));bt=np.zeros_like(bv);bs=np.zeros_like(bv)
        cv=np.zeros_like(bv);ct=np.zeros_like(bv)
        for i in range(degree+1):
            v,dt,ds=_tables_impl(y,1-z*z,degree-i,i+1.)
            bv[i,:degree-i+1]=v;bt[i,:degree-i+1]=dt;bs[i,:degree-i+1]=ds
            v,dt,ds=_tables_impl(z,1.,degree-i,i+1.5)
            cv[i,:degree-i+1]=v;ct[i,:degree-i+1]=dt
        for r in range(M):
            i,j,k=rows[r]
            a,b,c=av[i],bv[i,j],cv[i+j,k]
            fac=norm[r]
            F[r,p]=fac*a*b*c
            J[r,p,0]=fac*at[i]*b*c
            J[r,p,1]=fac*(-2*y*ass[i]*b+a*bt[i,j])*c
            J[r,p,2]=fac*((-2*z*ass[i]*b-2*z*a*bs[i,j])*c+a*b*ct[i+j,k])
    return F,J


_basis_fast=compiled(_basis_kernel)


class System:
    """Orthonormal Cartesian ball basis; all nonconstant moments zero."""
    def __init__(self,degree,central=False):
        self.degree=degree
        self.rows=np.array([(i,j,k) for i in range(degree+1) for j in range(degree+1-i)
                           for k in range(degree+1-i-j) if i+j+k and (not central or (i+j+k)%2==0)],dtype=np.int64)
        def logh(m,l):
            return math.log(math.pi)+(1-2*l)*math.log(2)+gammaln(m+2*l)-gammaln(m+1)-math.log(m+l)-2*gammaln(l)
        self.norm=np.array([math.exp(.5*(math.log(VOLUME)-logh(i,.5)-logh(j,i+1.)-logh(k,i+j+1.5))) for i,j,k in self.rows])
    def values_grad(self,X):
        if _basis_fast is None or _tables_fast is None:
            return _basis_kernel(X,self.degree,self.rows,self.norm)
        return _basis_fast(X,self.degree,self.rows,self.norm)
    def eval(self,p):
        scale=1/np.sqrt(1+np.sum(p*p,axis=1))
        X=p*scale[:,None]
        F,grad=self.values_grad(X)
        grad=(grad-np.einsum("mnc,nc->mn",grad,X)[:,:,None]*X[None,:,:])*scale[None,:,None]
        return F.mean(1),(grad/len(X)).reshape(len(F),-1)
def fit(sys,X,deadline,iters=160,verbose=False):
    p=X/np.sqrt(np.maximum(1-np.sum(X*X,axis=1),1e-8))[:,None]
    r,J=sys.eval(p);f=r@r;damping=1e-3
    for i in range(iters):
        if f<1e-26 or time.monotonic()>deadline: break
        # Use the orthonormal moment basis directly, column-scale for mapped
        # near-boundary nodes, then damp the underdetermined GN step.
        sc=1/np.maximum(np.linalg.norm(J,axis=0),.005)
        A=J*sc; H=A@A.T; diag=np.trace(H)/len(H)
        for _ in range(10):
            if time.monotonic()>deadline:break
            try:step=-sc*(A.T@cho_solve(cho_factor(H+damping*diag*np.eye(len(r))),r))
            except np.linalg.LinAlgError:damping*=5;continue
            q=p+step.reshape(p.shape)*min(1.,.75/max(.75,np.max(np.abs(step))))
            rr,JJ=sys.eval(q);ff=rr@rr
            if np.isfinite(ff) and ff<f:
                p,r,J,f=q,rr,JJ,ff;damping=max(1e-14,damping/4);break
            damping*=5
        else:break
        if verbose and i%10==0:print("iteration",i,"residual",np.sqrt(f),flush=True)
    X=p/np.sqrt(1+np.sum(p*p,axis=1))[:,None]
    return X,np.sqrt(f)
def halton_points(N,seed):
    h=qmc.Halton(3,scramble=True,seed=seed).random(N)
    r=h[:,0]**(1/3);z=2*h[:,1]-1;phi=2*math.pi*h[:,2]
    return r[:,None]*np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
def warm_resize(X,N,seed):
    """Split far-separated source nodes rather than duplicating a cluster."""
    X=np.asarray(X).copy();rng=np.random.default_rng(seed)
    if N<len(X):
        # Greedily drop one of closest pairs.
        while len(X)>N:
            from scipy.spatial import cKDTree
            d,j=cKDTree(X).query(X,k=2);i=int(np.argmin(d[:,1]))
            X=np.delete(X,i,axis=0)
        return X
    if N==len(X):return X
    original=X.copy();needed=N-len(X)
    from scipy.spatial import cKDTree
    # Farthest point ordering distributes the splits across the source.
    d,_=cKDTree(X).query(X,k=2)
    chosen=[];mind=np.full(len(X),np.inf)
    for k in range(min(needed,len(X))):
        j=int(np.argmax(mind)) if chosen else int(np.argmax(d[:,1]))
        chosen.append(j)
        mind=np.minimum(mind,np.linalg.norm(X-X[j],axis=1));mind[chosen]=-1
    additions=[]
    for j in chosen:
        direction=rng.normal(size=3); direction/=np.linalg.norm(direction)
        delta=direction*d[j,1]*.22
        X[j]-=delta;additions.append(original[j]+delta)
    X=np.vstack([X,additions]) if additions else X
    if len(X)<N:X=np.vstack([X,halton_points(N-len(X),seed+1)])
    return X*np.minimum(1,.995/np.linalg.norm(X,axis=1))[:,None]
def fixed_weights(N):
    """Physical weights are identical by construction, never fit variables."""
    return np.full(N,VOLUME/N)


def ready_equal_source(path,maximum):
    """Only reuse actual proven, exact equal-mass, compact source rules."""
    if path is None:
        return None
    from prepare_pr_rules import is_proven_and_ready
    try:
        r=load_rule(path)
        if (r.get("domain")=="ball" and r.get("quality")=="PI" and is_proven_and_ready(path)
            and max(r["weights"])==min(r["weights"]) and r["points"]<=maximum):
            return r
    except (ValueError,TypeError,KeyError,OSError):
        pass
    return None


def good(X,n):
    N=len(X);w=fixed_weights(N)
    return (N>1 and np.isfinite(X).all() and np.max(np.linalg.norm(X,axis=1))<1
            and pdist(X).min()>1e-5 and moment_residual("ball",n,X,w)<1e-13)


def central_start(N,seed):
    """Antipodal Halton volume grid with short nearest-node relaxation."""
    from scipy.spatial import cKDTree
    X=halton_points(N//2,seed+1)
    for _ in range(10):
        P=np.r_[X,-X];d,j=cKDTree(P).query(X,k=3);diff=X-P[j[:,1]]
        X+=.03*diff/np.maximum(d[:,1,None],1e-8)
        X*=np.minimum(1,.99/np.maximum(np.linalg.norm(X,axis=1),1e-30))[:,None]
    return X


def count_ladder(estimate,tries):
    """Start near the estimate; grow boundedly if exact fixed-weight fits fail."""
    return list(dict.fromkeys(2*math.ceil(estimate*f/2) for f in (1.,1.10,1.18,1.30,1.45)[:max(1,tries)]))


def full_polish(X,n,seed,deadline):
    """Retain exact fixed weights but allow all coordinates independent."""
    rng=np.random.default_rng(seed)
    P=np.r_[X,-X]+rng.normal(0,1e-5,(2*len(X),3))
    P*=np.minimum(1,.999/np.maximum(np.linalg.norm(P,axis=1),1e-30))[:,None]
    P,e=fit(System(n),P,deadline,iters=50)
    return P if good(P,n) else None


def main(argv=None):
    import shlex
    from scipy.spatial import cKDTree
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--degree",type=int,required=True)
    a.add_argument("--points",type=int,nargs="+",required=True)
    a.add_argument("--family",choices=("equal_weights",),default="equal_weights")
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--tries",type=int,default=4)
    a.add_argument("--seconds",type=float,default=180)
    a.add_argument("--max-removals",type=int,default=3)
    a.add_argument("--from-rule",type=Path)
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args(argv)
    n=args.degree
    if n<3 or n>23 or min(args.points)<2 or args.tries<1 or args.seconds<=0 or args.max_removals<0:
        a.error("unsupported degree, point count or budget")
    deadline=time.monotonic()+args.seconds
    counts=count_ladder(args.points[0],args.tries) if len(args.points)==1 else list(dict.fromkeys(2*math.ceil(N/2) for N in args.points))
    M=math.comb(n+3,3)-1
    # Match the existing strict proof's supported system size.
    counts=[N for N in counts if M<=3*N and M*3*N<=dense_element_budget(copies=5)]
    if not counts:
        print("No count within the fixed-weight system budget",flush=True);return 1
    args.out.mkdir(parents=True,exist_ok=True)
    lower=System(max(3,n-2),central=True)
    target=System(n,central=True)
    tag="EQW" if args.family=="equal_weights" else "TW"
    best=None
    started=0
    source=ready_equal_source(args.from_rule,max(counts))
    def save(P,start,removals,method,source_path=None):
        N=len(P);rid=f"CA-B3-{n:02d}-{N}-PI-{tag}"
        command=["python","code/ball_equal_free_search.py","--degree",str(n),"--points",str(start),
                 "--family",args.family,"--seed",str(args.seed),"--seconds",str(args.seconds),
                 "--max-removals",str(removals),"--out","DIR"]
        if source_path:
            path=Path(source_path).resolve()
            command+=["--from-rule",str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)]
        rule=dict(id=rid,domain="ball",family=args.family,dimension=3,degree=n,points=N,quality="PI",
                  origin="found",status="proposed",author="Cubature Atlas numerical search",
                  method=method,reproduce=dict(script="code/ball_equal_free_search.py",seed=args.seed,command=shlex.join(command)),
                  nodes=P.tolist(),weights=fixed_weights(N).tolist())
        # Atomic candidate checkpoint. The unchanged family validator still
        # decides whether the wrapper may publish it.
        tmp=args.out/(rid+".tmp");write_rule(tmp,rule);tmp.replace(args.out/(rid+".json"))
        print("Accepted",rid,flush=True)
    # A same/lower degree source can be an unrestricted warm candidate.
    # Limit this preliminary trial so a difficult small count cannot consume
    # the configured larger-count ladder.
    if source and time.monotonic()<deadline and source["points"]<counts[0]:
        N=counts[0];P=warm_resize(np.asarray(source["nodes"]),N,args.seed)
        sub=min(deadline,time.monotonic()+min(15,args.seconds*.12))
        P,e=fit(System(n),P,sub,iters=60)
        if good(P,n):
            save(P,N,0,"Proven lower-degree equal-weight warm start, distributed node splits and unrestricted Cartesian orthogonal fixed-weight fit.",args.from_rule)
            return 0
    for N in counts:
        if time.monotonic()>=deadline:break
        print("Ball fixed weights: trying",N,"nodes",flush=True)
        X=central_start(N,args.seed)
        X,e=fit(lower,X,min(deadline,time.monotonic()+12),iters=100)
        X,e=fit(target,X,min(deadline,time.monotonic()+20),iters=250)
        print("central moment norm",e,flush=True)
        if not good(np.r_[X,-X],n):
            continue
        P=full_polish(X,n,args.seed,min(deadline,time.monotonic()+15))
        if P is None:continue
        started=N;best=P
        method="Antipodal Halton volume grid with nearest-node relaxation, degree continuation, exact equal-weight Cartesian Gegenbauer/Jacobi orthogonal fit and unrestricted fixed-weight polish."
        save(best,started,0,method)
        break
    if best is None:return 1
    # Reconstruct the recent paired geometry, then delete an entire closest
    # antipodal pair and refit with the new common weight. A candidate is
    # checkpointed only after a genuinely independent fixed-weight polish.
    X=(best[:len(best)//2]-best[len(best)//2:])/2
    for step in range(args.max_removals):
        if time.monotonic()>=deadline:break
        d,_=cKDTree(np.r_[X,-X]).query(X,k=2)
        accepted=False
        for k in np.argsort(d[:,1])[:3]:
            if time.monotonic()>=deadline:break
            P,e=fit(target,np.delete(X,k,axis=0),min(deadline,time.monotonic()+12),iters=180)
            if not good(np.r_[P,-P],n):continue
            full=full_polish(P,n,args.seed,min(deadline,time.monotonic()+15))
            if full is None:continue
            X=P;best=full;accepted=True
            save(best,started,step+1,method+f" Closest antipodal pair deletion {started}→{len(best)}.")
            break
        if not accepted:break
    return 0


if __name__=="__main__":
    sys.exit(main())
