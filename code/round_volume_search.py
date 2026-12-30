"""Small signed-permutation orbit search on the cylinder and cone.

D4 planar orbits, with optional axial reflection on the cylinder, reduce
the exact monomial conditions. Fit a whitened invariant basis with analytic
Jacobian, positive masses, and bounded radial/height coordinates.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
import math
import os
from pathlib import Path
import sys
import time

# Keep numerical search one-threaded.
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import eval_jacobi
import shlex
TOOLS=Path(__file__).resolve().parents[1]/"tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0,str(TOOLS))
from rule_io import dumps_rule
from search_memory import workspace_budget_bytes

def moment_exact(dom,a,b,c):
    if a%2 or b%2 or (dom=="cylinder" and c%2):
        return Fraction(0)
    # normalized physical monomial integral, disk cross section.
    p,q=a//2,b//2
    disk=Fraction(math.factorial(2*p)*math.factorial(2*q),4**(p+q)*math.factorial(p)*math.factorial(q)*math.factorial(p+q+1))
    return disk*(Fraction(1,c+1) if dom=="cylinder" else Fraction(3,a+b+c+3))

def moment(dom,a,b,c):
    return float(moment_exact(dom,a,b,c))

@lru_cache(maxsize=None)
def basis(dom,n):
    step=2 if dom=="cylinder" else 1
    exps=[(a,b,c) for a in range(0,n+1,2) for b in range(0,a+1,2) for c in range(0,n+1-a-b,step)]
    target=np.array([moment(dom,*e) for e in exps])
    exact=[[Fraction(1,2)*(moment_exact(dom,a+d,b+e,c+f)+moment_exact(dom,a+e,b+d,c+f)) for d,e,f in exps] for a,b,c in exps]
    gram=np.asarray(exact,float)
    if np.linalg.cond(gram)>1e12:
        # Exact rational LDL^T avoids loss of positive definiteness in
        # the cone's strongly correlated powers of height.
        m=len(exps)
        L=[[Fraction(i==j) for j in range(m)] for i in range(m)]
        D=[Fraction(0)]*m
        for i in range(m):
            D[i]=exact[i][i]-sum(L[i][k]**2*D[k] for k in range(i))
            for j in range(i+1,m):
                L[j][i]=(exact[j][i]-sum(L[j][k]*L[i][k]*D[k] for k in range(i)))/D[i]
        Li=[[Fraction(i==j) for j in range(m)] for i in range(m)]
        for i in range(m):
            for j in range(i):
                Li[i][j]=-sum(L[i][k]*Li[k][j] for k in range(j,i))
        whitening=np.asarray(Li,float)/np.sqrt(np.asarray(D,float))[:,None]
    else:
        whitening=np.linalg.solve(np.linalg.cholesky(gram),np.eye(len(exps)))
    return np.array(exps,dtype=int),target,whitening

# (radial stratum, z stratum, number of points, parameter count)
def types(dom):
    if dom=="cone":
        return [("center","free",1,2),("axis","free",4,3),("diag","free",4,3),("gen","free",8,4)]
    return [("center","zero",1,1),("center","free",2,2),("axis","zero",4,2),("diag","zero",4,2),("gen","zero",8,3),("axis","free",8,3),("diag","free",8,3),("gen","free",16,4)]

def configs(dom,E,lo,hi,degree):
    tp=types(dom)
    def visit(i,remaining,unk,counts):
        if i==len(tp):
            if remaining==0 and E<=unk<=E+max(8,E//2):
                yield tuple(counts)
            return
        kmax=remaining//tp[i][2]
        if tp[i][0]=="center":
            kmax=min(kmax,1 if tp[i][1]=="zero" else max(2,E//4))
        for k in range(kmax+1):
            yield from visit(i+1,remaining-k*tp[i][2],unk+k*tp[i][3],counts+[k])
    for N in range(lo,hi+1):
        cs=list(visit(0,N,0,[]))
        # Need at least two radial strata for angular exactness; favor varied layout.
        cs=[c for c in cs if sum(c[i] for i,t in enumerate(tp) if t[0]!="center")>0 and (sum(c[i] for i,t in enumerate(tp) if t[0]=="gen") or set(t[0] for i,t in enumerate(tp) if c[i])>={"axis","diag"})]
        if dom=="cylinder":
            cs=[c for c in cs if any(c[i] for i,t in enumerate(tp) if t[0]!="center" and t[1]=="free")]
        # On axis and diagonal rings, cos(8 theta)=1; the degree-eight
        # harmonic cannot integrate to zero with positive off-axis weights
        # unless at least one generic orbit is present.
        if degree>=8:
            cs=[c for c in cs if any(c[i] for i,t in enumerate(tp) if t[0]=="gen")]
        if dom=="cylinder" and degree>=10:
            cs=[c for c in cs if any(c[i] for i,t in enumerate(tp) if t[0]=="gen" and t[1]=="free")]
        cs.sort(key=lambda c:(-sum(bool(k) for k in c),sum(v*t[3] for v,t in zip(c,tp)),-sum(c)))
        for c in cs:
            yield N,c

def orbits_from_counts(dom,counts):
    return [t for t,k in zip(types(dom),counts) for _ in range(k)]

def spatial(t,params,dom):
    kind,zkind,N,U=t
    i=0
    if kind!="center":
        r=params[i]; i+=1
    else:r=0.
    if kind=="gen":
        th=params[i]; i+=1
    elif kind=="diag":th=math.pi/4
    else:th=0.
    if zkind=="free":
        z=params[i]
    else:z=0.
    R=r*z if dom=="cone" else r
    x,y=(R/math.sqrt(2),R/math.sqrt(2)) if kind=="diag" else (R*math.cos(th),R*math.sin(th))
    # Derivatives of representative w.r.t. spatial parameters.
    d=[]
    if kind!="center":
        f=z if dom=="cone" else 1.
        d.append((f*math.cos(th),f*math.sin(th),0.))
    if kind=="gen":
        d.append((-y,x,0.))
    if zkind=="free":
        d.append((r*math.cos(th),r*math.sin(th),1.) if dom=="cone" else (0.,0.,1.))
    return x,y,z,np.asarray(d).reshape(-1,3)

def eval_invariant(e,x,y,z):
    a,b,c=e.T
    xa,xb,ya,yb,zc=x**a,x**b,y**a,y**b,z**c
    A=.5*(xa*yb+xb*ya)
    val=A*zc
    # np.where still evaluates both branches; use safe nonnegative powers.
    gx=.5*(a*x**np.maximum(a-1,0)*yb+b*x**np.maximum(b-1,0)*ya)*zc
    gy=.5*(b*y**np.maximum(b-1,0)*xa+a*y**np.maximum(a-1,0)*xb)*zc
    gz=A*c*z**np.maximum(c-1,0)
    return val,np.column_stack([gx,gy,gz])

def orthogonal_modes(dom,degree):
    modes=[]
    step=2 if dom=="cylinder" else 1
    for m in range(0,degree+1,4):
        for j in range((degree-m)//2+1):
            d=m+2*j
            for k in range(0,degree-d+1,step):
                modes.append((m,j,k,d))
    return np.asarray(modes,dtype=int)

def eval_orthogonal(dom,modes,t,params):
    """Disk Zernike-Jacobi times Legendre or cone height Jacobi.

    The cone's physical radius is z*r; z**d times the degree-d
    disk polynomial is Cartesian polynomial of degree d. The
    remaining shifted Jacobi polynomial uses weight z**(2*d+2).
    """
    kind,zkind,N,U=t
    i=0
    if kind!="center":
        r=params[i]; i+=1
    else:r=0.
    if kind=="gen":
        th=params[i]; i+=1
    elif kind=="diag":th=math.pi/4
    else:th=0.
    z=params[i] if zkind=="free" else 0.
    m,j,k,d=modes.T
    arg=2*r*r-1
    radial=eval_jacobi(j,0,m,arg)
    R=r**m*radial
    dr=m*r**np.maximum(m-1,0)*radial+2*r**(m+1)*(j+m+1)*(j>0)*eval_jacobi(np.maximum(j-1,0),1,m+1,arg)
    ca=np.cos(m*th)
    sa=-m*np.sin(m*th)
    norm=np.sqrt((d+1)*np.where(m>0,2,1))
    if dom=="cylinder":
        hz=eval_jacobi(k,0,0,z)
        dz=.5*(k+1)*(k>0)*eval_jacobi(np.maximum(k-1,0),1,1,z)
        norm*=np.sqrt(2*k+1)
    else:
        arg=2*z-1
        p=eval_jacobi(k,0,2*d+2,arg)
        hz=z**d*p
        dz=d*z**np.maximum(d-1,0)*p+z**d*(k+2*d+3)*(k>0)*eval_jacobi(np.maximum(k-1,0),1,2*d+3,arg)
        norm*=np.sqrt((2*k+2*d+3)/3)
    v=norm*R*ca*hz
    grad=[]
    if kind!="center":grad.append(norm*dr*ca*hz)
    if kind=="gen":grad.append(norm*R*sa*hz)
    if zkind=="free":grad.append(norm*R*ca*dz)
    return v,np.asarray(grad).reshape(-1,len(v)).T

class System:
    def __init__(self,dom,n,orbits,mode="monomial"):
        self.dom=dom; self.n=n; self.orbits=orbits
        self.mode=mode
        if mode=="jacobi":
            self.e=orthogonal_modes(dom,n)
            self.target=np.all(self.e==0,axis=1).astype(float)
        else:
            self.e,self.target,self.whiten=basis(dom,n)
        if 8*(len(self.target)**2+len(self.target)*sum(t[3] for t in orbits))*8>workspace_budget_bytes():
            raise MemoryError("estimated dense workspace exceeds half of available RAM")
        self.slices=[]; self.lo=[];self.hi=[]
        off=0
        for t in orbits:
            kind,z,N,U=t
            self.slices.append(slice(off,off+U));off+=U
            if kind!="center":
                self.lo.append(1e-5);self.hi.append(1-1e-5)
            if kind=="gen":
                self.lo.append(1e-5); self.hi.append(math.pi/4-1e-5)
            if z=="free":
                self.lo.append(1e-5); self.hi.append(1-1e-5)
            self.lo.append(1e-9);self.hi.append(1.0)
        self.lo=np.asarray(self.lo);self.hi=np.asarray(self.hi)
    def evaluate(self,p,grad=False):
        res=-self.target.copy()
        jac=np.zeros((len(res),len(p))) if grad else None
        for t,s in zip(self.orbits,self.slices):
            mass=p[s][-1]
            if self.mode=="jacobi":
                val,g=eval_orthogonal(self.dom,self.e,t,p[s][:-1])
            else:
                x,y,z,d=spatial(t,p[s][:-1],self.dom)
                val,g=eval_invariant(self.e,x,y,z)
                g=g@d.T
            res+=mass*val
            if grad:
                jac[:,s.start:s.stop-1]=mass*g
                jac[:,s.stop-1]=val
        out=jac if grad else res
        return out if self.mode=="jacobi" else self.whiten@out
    def start(self,rng):
        p=rng.uniform(self.lo,self.hi)
        for t,s in zip(self.orbits,self.slices):
            p[s.stop-1]=1/len(self.orbits)
            if t[0]!="center":p[s.start]=rng.uniform(.2,.94)
            if t[1]=="free":p[s.stop-2]=rng.uniform(.15,.93)
        return p
    def expand(self,p):
        X=[];W=[]
        vol=2*math.pi if self.dom=="cylinder" else math.pi/3
        for t,s in zip(self.orbits,self.slices):
            x,y,z,_=spatial(t,p[s][:-1],self.dom)
            pts=sorted(set((a*sx,b*sy,zz) for a,b in ((x,y),(y,x)) for sx in (-1,1) for sy in (-1,1) for zz in ([z,-z] if self.dom=="cylinder" else [z])))
            # Diagonal orbit has exactly four planar images (sin and cos can round differently).
            pts=np.asarray(pts)
            if len(pts)!=t[2]:raise ValueError((t,len(pts),x,y,z))
            X.extend(pts);W.extend([p[s][-1]*vol/len(pts)]*len(pts))
        return np.asarray(X),np.asarray(W)
def check(dom,n,X,W):
    vol=2*math.pi if dom=="cylinder" else math.pi/3
    x,y,z=X.T
    r=max(abs(float(np.dot(W/vol,x**a*y**b*z**c))-moment(dom,a,b,c)) for a in range(n+1) for b in range(n+1-a) for c in range(n+1-a-b))
    margin=min(float(np.min(1-np.hypot(x,y) if dom=="cylinder" else z-np.hypot(x,y))),float(np.min(1-np.abs(z))))
    sep=float(cKDTree(X).query(X,k=2)[0][:,1].min())
    return r,margin,sep,float(W.min())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--domain",choices=["cylinder","cone"],required=True)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--min-n",type=int,required=True)
    p.add_argument("--max-n",type=int,required=True)
    p.add_argument("--starts",type=int,default=3)
    p.add_argument("--basis",choices=["monomial","jacobi"],default="monomial")
    p.add_argument("--max-evals",type=int,default=100)
    p.add_argument("--layout",help="explicit comma-separated orbit counts in the documented order")
    p.add_argument("--seconds",type=float,default=90.)
    p.add_argument("--seed",type=int,default=11)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    rng=np.random.default_rng(a.seed)
    E=len(orthogonal_modes(a.domain,a.degree));print("invariant equations",E,flush=True)
    best=float("inf");deadline=time.monotonic()+a.seconds
    # Count order starts at the user-supplied floor; stop after the first
    # accepted numerical candidate. Lower attempted layouts do not establish minimality.
    if a.layout:
        c=tuple(int(k) for k in a.layout.split(","))
        if len(c)!=len(types(a.domain)) or min(c)<0:
            p.error("invalid orbit layout")
        layouts=[(sum(k*t[2] for t,k in zip(types(a.domain),c)),c)]
    else:
        layouts=configs(a.domain,E,a.min_n,a.max_n,a.degree)
    for N,c in layouts:
        if time.monotonic()>deadline:break
        S=System(a.domain,a.degree,orbits_from_counts(a.domain,c),a.basis)
        for k in range(a.starts):
            if time.monotonic()>deadline:break
            start=S.start(rng)
            if np.linalg.matrix_rank(S.evaluate(start,True),tol=1e-10)<E:
                continue
            q=least_squares(S.evaluate,start,jac=lambda x:S.evaluate(x,True),bounds=(S.lo,S.hi),x_scale="jac",ftol=1e-13,xtol=1e-13,gtol=1e-14,max_nfev=a.max_evals)
            nr=float(np.linalg.norm(q.fun))
            if nr<best:
                best=nr;print("best",N,c,k,nr,flush=True)
            if nr>1e-11:continue
            X,W=S.expand(q.x)
            mono,margin,sep,minw=check(a.domain,a.degree,X,W)
            if mono>1e-12 or margin<=1e-8 or sep<=1e-6 or minw<=0:continue
            # Numeric Jacobian must span the reduced equations for the existing proof.
            rank=np.linalg.matrix_rank(S.evaluate(q.x,True),tol=1e-9)
            if rank<E:
                print("rank deficient",N,c,rank,E,flush=True);continue
            print("accepted",a.domain,a.degree,N,"invariant norm",nr,"monomial",mono,"margin",margin,"sep",sep,"minw",minw,"rank",rank,flush=True)
            out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
            rid=f"CA-{'Y3' if a.domain=='cylinder' else 'K3'}-{a.degree:02d}-{N}-PI-MPC"
            record=dict(id=rid,family="minimal_pointcount_for_degree_n_PI",domain=a.domain,dimension=3,degree=a.degree,points=N,quality="PI",origin="found",method=f"Bounded rotational D4 orbit search with analytic invariant-moment Jacobian, {a.basis} orthogonal moment basis, positive orbit masses and interior radii and heights.",author="ChatGPT (AI-assisted)",reproduce={"script":"code/round_volume_search.py","seed":a.seed,"command":"python code/round_volume_search.py "+shlex.join(sys.argv[1:])},status="numerical",residual_reported=mono,nodes=X.tolist(),weights=W.tolist())
            (out/(rid+".json")).write_text(dumps_rule(record))
            return
    print("no solution, best invariant norm",best,flush=True)
if __name__=="__main__":main()
