"""Equal-weight full O_h spherical rules from mixed orbit strata."""
import argparse
from fractions import Fraction
from itertools import permutations, product
import math
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_atlas as atlas
from atlas_symmetry import best_symmetric_rule
from rule_io import write_rule

def rising(a,n):
    return math.prod(a+i for i in range(n))

def exact_target(a,b):
    s=Fraction(0)
    for i in range(a+1):
        for j in range(a-i+1):
            k=a-i-j
            ex=(i+j+b,i+k+b,j+k+b)
            s+= Fraction(math.factorial(a),math.factorial(i)*math.factorial(j)*math.factorial(k))*math.prod(rising(Fraction(1,2),z) for z in ex)/rising(Fraction(3,2),sum(ex))
    return float(s)

def compositions(n):
    rows=[]
    for a,b,c in product(range(2),repeat=3):
        left=n-6*a-8*b-12*c
        if left<0 or left%24:
            continue
        for g in range(left//48+1):
            k=(left-48*g)//24
            for z in range(k+1):
                t=k-z
                rows.append((a,b,c,z,t,g))
    return sorted(rows,key=lambda x:(-(x[3]+x[4]+2*x[5]),x))

def data(layout,z):
    a,b,c,Z,T,G=layout
    vals=[]
    sizes=[]
    nvar=Z+T+2*G
    ds=[]
    offset=0
    def add(x,d):
        vals.append(x)
        e2=x[0]*x[1]+x[0]*x[2]+x[1]*x[2]
        e3=math.prod(x)
        ds.append((e2,e3,np.array([sum(x)-v for v in x])@d,np.array([x[1]*x[2],x[0]*x[2],x[0]*x[1]])@d))
    for k,x,w in ((a,(1.,0.,0.),6),(b,(1/3,)*3,8),(c,(0.,.5,.5),12)):
        if k:
            sizes.append(w)
            add(x,np.zeros((3,nvar)))
    for _ in range(Z):
        t=z[offset]
        m=np.zeros((3,nvar))
        m[:,offset]=[0,1,-1]
        sizes.append(24)
        add((0,t,1-t),m)
        offset+=1
    for _ in range(T):
        t=z[offset]
        m=np.zeros((3,nvar))
        m[:,offset]=[1,1,-2]
        sizes.append(24)
        add((t,t,1-2*t),m)
        offset+=1
    for _ in range(G):
        u,v=z[offset:offset+2]
        m=np.zeros((3,nvar))
        m[:,offset]=[1,-v,-(1-v)]
        m[:,offset+1]=[0,1-u,-(1-u)]
        sizes.append(48)
        add((u,(1-u)*v,(1-u)*(1-v)),m)
        offset+=2
    return vals,np.array(sizes,dtype=float),ds

def fit(layout,terms,targets,n,rng,deadline,tries=12,threshold=2e-13):
    dim=layout[3]+layout[4]+2*layout[5]
    hi=np.r_[np.full(layout[3]+layout[4],.5-1e-8),np.full(2*layout[5],1-1e-8)]
    lo=np.full(dim,1e-8)
    def both(z):
        xs,sizes,ds=data(layout,z)
        rows=[]
        jac=[]
        e2=np.array([v[0] for v in ds])
        e3=np.array([v[1] for v in ds])
        j2=np.stack([v[2] for v in ds])
        j3=np.stack([v[3] for v in ds])
        for (a,b),tar in zip(terms,targets):
            p=e2**a*e3**b
            rows.append(np.dot(sizes,p)/n/tar-1)
            j=np.zeros((len(e2),dim))
            if a:
                j+=(a*e2**(a-1)*e3**b)[:,None]*j2
            if b:
                j+=(b*e2**a*e3**(b-1))[:,None]*j3
            jac.append(sizes@j/n/tar)
        return np.array(rows),np.array(jac)
    best=float("inf")
    if not dim:
        f=both([])[0]
        return None,float(np.linalg.norm(f))
    for trial in range(tries):
        if time.monotonic()>deadline:
            break
        start=rng.uniform(lo+.0001,hi-.0001)
        res=least_squares(lambda z:both(z)[0],start,jac=lambda z:both(z)[1],bounds=(lo,hi),max_nfev=100,gtol=1e-13,ftol=1e-13,xtol=1e-13)
        norm=np.max(abs(res.fun))
        best=min(best,norm)
        if norm>threshold:
            continue
        coords,sizes,_=data(layout,res.x)
        arrays=[]
        for sq,expected in zip(coords,sizes):
            x=tuple(math.sqrt(max(0,float(v))) for v in sq)
            points=sorted(set(tuple(s*a for s,a in zip(sign,p)) for p in set(permutations(x)) for sign in product((-1,1),repeat=3)))
            if len(points)!=expected:
                break
            arrays.extend(points)
        if len(arrays)!=n:
            continue
        x=np.array(arrays)
        if min(pdist(x))<1e-5:
            continue
        return x,best
    return None,best

def save(x,q,out,seed,layout,family_choice):
    n=len(x)
    w=np.full(n,4*math.pi/n)
    res=atlas.moment_residual("sphere",q,x,w)
    if res>atlas.RES_TOL or not best_symmetric_rule(dict(domain="sphere",nodes=x.tolist(),weights=w.tolist())):
        print("rejected",q,n,res,flush=True)
        return False
    for family,tag in (("symmetric_equal_weights","SEQW"),("symmetric_theoretical_weights","STW")):
        if family_choice and family != family_choice:
            continue
        rid=f"CA-S2-{q:02d}-{n}-PI-{tag}"
        r=dict(id=rid,domain="sphere",family=family,dimension=3,degree=q,points=n,quality="PI",origin="found",status="proposed",author="ChatGPT",method="Equal point masses on mixed O_h orbit strata, normalized invariant e2/e3 moment fit. Orbit counts "+str(layout)+".",nodes=x.tolist(),weights=w.tolist(),reproduce=dict(script="code/sphere_equal_full_orbits.py",seed=seed,command=f"python code/sphere_equal_full_orbits.py --degree {q} --max-n {n} --seed {seed} --seconds 300 --out results"))
        write_rule(out/(rid+".json"),r)
    print("FOUND",q,n,"layout",layout,"res",res,"sep",min(pdist(x)),flush=True)
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--max-n",type=int,required=True)
    p.add_argument("--min-n",type=int,default=0)
    p.add_argument("--family",choices=("symmetric_equal_weights","symmetric_theoretical_weights"))
    p.add_argument("--seed",type=int,default=3401)
    p.add_argument("--seconds",type=float,default=60)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.degree < 5 or args.max_n < 1 or args.min_n < 0 or args.seconds <= 0:
        p.error("degree must be >=5, with a positive count cap and search budget")
    args.out.mkdir(parents=True,exist_ok=True)
    q=args.degree
    rng=np.random.default_rng(args.seed)
    terms=[(a,b) for a,b in product(range(q//4+1),range(q//6+1)) if 0<4*a+6*b<=q]
    targets=np.array([exact_target(*t) for t in terms])
    deadline=time.monotonic()+args.seconds
    # Spherical design lower bound: (m+1)^2 for even q=2m,
    # (m+1)(m+2) for odd q=2m+1.
    m=q//2
    lower=max(args.min_n,(m+1)*(m+1+(q%2)))
    for n in range(lower+(lower%2),args.max_n+1,2):
        if time.monotonic()>deadline:
            break
        layouts=compositions(n)
        best=float("inf")
        for layout in layouts:
            dim=layout[3]+layout[4]+2*layout[5]
            tries=2 if dim<len(terms) else 12
            x,err=fit(layout,terms,targets,n,rng,deadline,tries)
            best=min(best,err)
            if x is not None and save(x,q,args.out,args.seed,layout,args.family):
                return
        if layouts:
            print("miss",q,n,"best",best,flush=True)
if __name__=="__main__":
    main()
