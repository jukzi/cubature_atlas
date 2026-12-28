"""Positive exterior pyramid orbit continuation from proved positive interior rules.

This small-degree backend uses an analytic diagonal-reflection invariant
orthonormal pyramid basis. A pair may be merged into a point on the
reflection plane or a single plane node deleted. Positive weights remain
bounded strictly above zero while exterior coordinates are allowed.
"""
import argparse
import itertools
import math
import os
from pathlib import Path
import shlex
import sys
import time

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(name,"1")
import numpy as np
from scipy.special import eval_jacobi,eval_legendre
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_atlas as atlas
from rule_io import load_rule,write_rule

def system(n,typ,X,w):
    # reflection swapping x,y. u=x/(1-z),v=y/(1-z)
    m=np.array([1 if t=='S' else 2 for t in typ]);N=len(X);u,v,z=X.T
    i,j,k=np.array([(i,j,k) for i in range(n+1) for j in range(i,n+1) for k in range(n-i-j+1)]).T
    # Legendre x,y and Jacobi z scaled to orthonormal exact pyramid volume.
    norm=np.sqrt((2*i+1)*(2*j+1)*(2*(i+j+k)+3)/4)
    t=2*z-1; s=1-z
    U=np.array([eval_legendre(a,u) for a in range(n+1)]);V=np.array([eval_legendre(a,v) for a in range(n+1)])
    DU=np.array([np.zeros(N) if a==0 else .5*(a+1)*eval_jacobi(a-1,1,1,u) for a in range(n+1)])
    DV=np.array([np.zeros(N) if a==0 else .5*(a+1)*eval_jacobi(a-1,1,1,v) for a in range(n+1)])
    R=np.array([s**(a+b)*eval_jacobi(c,2*(a+b)+2,0,t) for a,b,c in zip(i,j,k)])
    DR=np.array([(- (a+b)*s**(a+b-1)*eval_jacobi(c,2*(a+b)+2,0,t) if a+b else np.zeros(N))+
                 (s**(a+b)*(c+2*(a+b)+3)*eval_jacobi(c-1,2*(a+b)+3,1,t) if c else np.zeros(N)) for a,b,c in zip(i,j,k)])
    scale=np.where(i==j,1.,1/math.sqrt(2))*norm
    F=(U[i]*V[j]+U[j]*V[i])*np.where(i==j,.5,1.)[:,None]
    Fx=(DU[i]*V[j]+DU[j]*V[i])*np.where(i==j,.5,1.)[:,None]
    Fy=(U[i]*DV[j]+U[j]*DV[i])*np.where(i==j,.5,1.)[:,None]
    C=F*R*scale[:,None];gx=Fx*R*scale[:,None];gy=Fy*R*scale[:,None];gz=F*DR*scale[:,None]
    r=C@(m*w);r[0]-=math.sqrt(4/3)
    J=[]
    for o,tp in enumerate(typ):
        if tp=='S':J.extend([(gx[:,o]+gy[:,o])*m[o]*w[o],gz[:,o]*m[o]*w[o],C[:,o]*m[o]])
        else:J.extend([gx[:,o]*m[o]*w[o],gy[:,o]*m[o]*w[o],gz[:,o]*m[o]*w[o],C[:,o]*m[o]])
    return r,np.column_stack(J)
class Rule:
    def __init__(self,typ,X,w):self.typ=list(typ);self.X=np.array(X);self.w=np.array(w);self.group='mirror'
    def nodes(self):
        out=[]
        for t,(x,y,z),w in zip(self.typ,self.X,self.w):
            out.append([(1-z)*x,(1-z)*y,z,w])
            if t=='P':out.append([(1-z)*y,(1-z)*x,z,w])
        return out
def fromsource(path,n):
    r=load_rule(path);x=np.asarray(r['nodes'],dtype=float);w=np.asarray(r['weights'],dtype=float);tree=cKDTree(x);seen=set();typ=[];X=[];W=[]
    for i,y in enumerate(x):
        if i in seen:continue
        dist,j=tree.query(y[[1,0,2]])
        if dist>1e-8:return None
        seen.update((i,j))
        typ.append('S' if i==j else 'P')
        X.append([y[0]/(1-y[2]),y[1]/(1-y[2]),y[2]])
        W.append(w[i])
    return Rule(typ,X,W)
def fit(r,n,ext,deadline=None):
    lay=[(j,k) for j,t in enumerate(r.typ) for k in ((0,2,3) if t=='S' else (0,1,2,3))]
    orb=np.array([o for o,c in lay]);co=np.array([c for o,c in lay]);wt=co==3;sp=~wt;zm=co==2
    p=np.where(wt,r.w[orb],r.X[orb,np.minimum(co,2)])
    lo=np.where(wt,1e-12,np.where(zm,-ext,-1-ext));hi=np.where(wt,1.34,np.where(zm,.9999,1+ext));p=np.clip(p,lo+1e-12,hi-1e-12)
    def unpack(v):
        q=Rule(r.typ,r.X.copy(),r.w.copy());q.X[orb[sp],co[sp]]=v[sp];q.w[orb[wt]]=v[wt]
        for j,t in enumerate(q.typ):
            if t=='S':q.X[j,1]=q.X[j,0]
        return q
    def fun(v):
        if deadline is not None and time.monotonic()>=deadline:
            raise TimeoutError("pyramid continuation budget elapsed")
        q=unpack(v);return system(n,q.typ,q.X,q.w)
    sol=least_squares(lambda v:fun(v)[0],p,jac=lambda v:fun(v)[1],bounds=(lo,hi),method='trf',x_scale='jac',max_nfev=250,ftol=1e-13,gtol=1e-13,xtol=1e-13)
    return unpack(sol.x),max(abs(sol.fun)),sol.nfev

def candidate(r,n,max_points,source,drop):
    arr=np.array(r.nodes());x,w=arr[:,:3],arr[:,3]
    if len(w)>max_points or not np.isfinite(arr).all() or w.min()<=0:
        return None
    margin=atlas.margin("pyramid",x)
    err=atlas.moment_residual("pyramid",n,x,w)
    if err>=3e-14 or atlas.quality(w.min(),margin)!="PO" or pdist(x).min()<1e-6:
        return None
    rid=f"CA-P3-{n:02d}-{len(w)}-PO-MPC"
    label="rules/"+source.relative_to(ROOT/"rules").as_posix()
    method=(f"Positive exterior orbit continuation from {label}; diagonal reflection "
            f"x=y, deletion/demotion of orbit indices {drop}, analytic orthogonal "
            "pyramid moment Jacobian with strictly positive weights.")
    return dict(id=rid,family="minimal_pointcount_for_degree_n_PO",domain="pyramid",
                degree=n,dimension=3,points=len(w),quality="PO",symmetry=atlas.rule_symmetry_key(
                dict(domain="pyramid",nodes=x,weights=w)),nodes=x.tolist(),weights=w.tolist(),
                status="proposed",origin="found",author="Cubature Atlas numerical search",
                method=method)


def moves(r,loss):
    pairs=[j for j,t in enumerate(r.typ) if t=="P"]
    pairs.sort(key=lambda i:math.sqrt(r.w[i])*abs(r.X[i,0]-r.X[i,1]))
    singles=[j for j,t in enumerate(r.typ) if t=="S"]
    singles.sort(key=lambda i:r.w[i])
    if loss==1:
        # Cheap plane deletions and near-mirror pair mergers, both of
        # which preserve the correct orbit structure.
        return [(i,) for i in singles+pairs]
    return itertools.islice(itertools.combinations(pairs+singles,loss),30)


def replace(r,drop):
    typ=r.typ.copy();X=r.X.copy();w=r.w.copy();keep=[]
    for j in range(len(typ)):
        if j not in drop:
            keep.append(j)
        elif typ[j]=="P":
            typ[j]="S";X[j,0]=X[j,1]=np.mean(X[j,:2]);w[j]*=2;keep.append(j)
    return Rule([typ[j] for j in keep],X[keep],w[keep])


def search(sources,degree,max_points,seconds,save):
    deadline=time.monotonic()+seconds
    best=None
    for source in sources:
        if time.monotonic()>=deadline:
            break
        rule=fromsource(source,degree)
        if rule is None:
            continue
        label=source.relative_to(ROOT).as_posix()
        print(f"Positive pyramid mirror start: {label}, {len(rule.nodes())} nodes",flush=True)
        target=min(max_points,len(rule.nodes())-1)
        if target<=0:
            continue
        loss=len(rule.nodes())-target
        if loss>6:
            continue
        low=math.inf
        attempted=0
        def summary():
            print(f"Pyramid mirror {target} nodes: {attempted} completed layouts, best orthogonal residual {low:.3e}",flush=True)
        for drop in moves(rule,loss):
            if time.monotonic()>=deadline:
                summary()
                return best
            trial=replace(rule,drop)
            try:
                trial,err,_=fit(trial,degree,.35,deadline)
            except TimeoutError:
                summary()
                return best
            attempted+=1
            low=min(low,err)
            if err>=1e-11:
                continue
            result=candidate(trial,degree,target,source,drop)
            if result is None:
                continue
            summary()
            save(result)
            best=result
            print(f"Accepted {result['id']}",flush=True)
            # Try reducing the already verified result once more, with
            # the same family and the remaining budget.
            for next_drop in moves(trial,1):
                if time.monotonic()>=deadline:
                    return best
                try:
                    q,res,_=fit(replace(trial,next_drop),degree,.35,deadline)
                except TimeoutError:
                    return best
                if res>=1e-11:
                    continue
                reduced=candidate(q,degree,target-1,source,drop+next_drop)
                if reduced is not None:
                    reduced["method"] += f" Continued from {result['id']} with indices {next_drop}."
                    save(reduced)
                    return reduced
            return best
        summary()
    return best


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--from-rule",type=Path,action="append",required=True)
    p.add_argument("--max-points",type=int,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--seconds",type=float,default=90.)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(argv)
    sources=[x.absolute() for x in a.from_rule]
    a.out.mkdir(parents=True,exist_ok=True)
    command=["python","code/pyramid_po_search.py","--degree",str(a.degree),
             "--max-points",str(a.max_points),"--seconds",str(a.seconds),"--seed",str(a.seed)]
    for src in sources:
        command += ["--from-rule",src.relative_to(ROOT).as_posix()]
    command += ["--out","results"]
    def save(rule):
        rule["reproduce"]=dict(script="code/pyramid_po_search.py",seed=a.seed,command=shlex.join(command))
        write_rule(a.out/(rule["id"]+".json"),rule)
    return 0 if search(sources,a.degree,a.max_points,a.seconds,save) is not None else 1

if __name__=="__main__":
    sys.exit(main())
