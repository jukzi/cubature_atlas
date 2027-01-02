"""Full signed-permutation equal-weight cube rules by discrete orbit layouts."""
import argparse
import itertools
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from atlas_kernels import compiled, legendre
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from rule_io import write_rule
import build_atlas as atlas

# B3 orbit strata: zeros (-1) and repeated positive coordinates (same slot).
TYPES = ((-1,-1,-1),(0,-1,-1),(0,0,-1),(0,0,0),
         (0,1,-1),(0,0,1),(0,1,2))
SIZES = (1,6,12,8,24,24,48)
PARAMS = (0,1,1,1,2,2,3)
PERMS = tuple(itertools.permutations(range(3)))


def layouts(cap):
    """Finite distinct orbit-multiplicity vectors with at most cap nodes."""
    def walk(k,left,prefix):
        if k==len(TYPES):
            yield tuple(prefix)
            return
        maximum=min(left//SIZES[k],1) if k==0 else left//SIZES[k]
        for n in range(maximum+1):
            yield from walk(k+1,left-n*SIZES[k],prefix+[n])
    yield from walk(0,cap,[])


def residual_jac(x,slots,weights,terms,degree,perms):
    r=np.zeros(len(terms))
    j=np.zeros((len(terms),len(x)))
    for o in range(len(slots)):
        p=np.zeros((3,degree+1))
        dp=np.zeros_like(p)
        for q in range(3):
            slot=slots[o,q]
            c=x[slot] if slot>=0 else 0.
            p[q,0]=1.
            p[q,1]=c
            dp[q,1]=1.
            for k in range(1,degree):
                p[q,k+1]=((2*k+1)*c*p[q,k]-k*p[q,k-1])/(k+1)
                dp[q,k+1]=((2*k+1)*(p[q,k]+c*dp[q,k])-k*dp[q,k-1])/(k+1)
            for k in range(degree+1):
                scale=np.sqrt(2*k+1.)
                p[q,k]*=scale
                dp[q,k]*=scale
        w=weights[o]/6.
        for m in range(len(terms)):
            for perm in perms:
                a,b,c=terms[m,perm[0]],terms[m,perm[1]],terms[m,perm[2]]
                v0,v1,v2=p[0,a],p[1,b],p[2,c]
                r[m]+=w*v0*v1*v2
                if slots[o,0]>=0:
                    j[m,slots[o,0]]+=w*dp[0,a]*v1*v2
                if slots[o,1]>=0:
                    j[m,slots[o,1]]+=w*v0*dp[1,b]*v2
                if slots[o,2]>=0:
                    j[m,slots[o,2]]+=w*v0*v1*dp[2,c]
    return r,j


residual_fast = compiled(residual_jac)


class System:
    def __init__(self,degree,layout):
        self.degree=degree
        self.terms=np.array([(2*a,2*b,2*c) for a,b,c in itertools.combinations_with_replacement(range(degree//2+1),3) if 0<a+b+c<=degree//2],dtype=int)
        self.perms=np.array(PERMS,dtype=int)
        slots=[]
        sizes=[]
        self.nvar=0
        for k,n in enumerate(layout):
            for _ in range(n):
                slots.append([self.nvar+q if q>=0 else -1 for q in TYPES[k]])
                sizes.append(SIZES[k])
                self.nvar+=PARAMS[k]
        self.size=sum(sizes)
        self.slots=np.array(slots,dtype=int)
        self.weights=np.array(sizes,dtype=float)/self.size
        self.cached=None
        self.assignment=np.zeros((len(slots),3,self.nvar))
        for o,q in zip(*np.where(self.slots>=0)):
            self.assignment[o,q,self.slots[o,q]]=1.

    def evaluate(self,x):
        if self.cached is None or not np.array_equal(self.cached,x):
            if residual_fast is not None:
                self.result=residual_fast(x,self.slots,self.weights,self.terms,self.degree,self.perms)
            else:
                xyz=np.where(self.slots>=0,x[np.maximum(0,self.slots)],0.)
                p,dp=legendre(xyz,self.degree,measure=1.0)
                F=np.zeros((len(self.slots),len(self.terms)))
                G=np.zeros((len(self.slots),len(self.terms),3))
                for perm in self.perms:
                    a,b,c=self.terms[:,perm].T
                    u,v,w=p[a,:,0].T,p[b,:,1].T,p[c,:,2].T
                    F+=u*v*w/6.
                    G[:,:,0]+=dp[a,:,0].T*v*w/6.
                    G[:,:,1]+=u*dp[b,:,1].T*w/6.
                    G[:,:,2]+=u*v*dp[c,:,2].T/6.
                self.result=self.weights@F,np.einsum('omq,oqv,o->mv',G,self.assignment,self.weights)
            self.cached=x.copy()
        return self.result

    def expand(self,x):
        rows=[]
        for slots in self.slots:
            p=[x[q] if q>=0 else 0. for q in slots]
            rows.extend(sorted({tuple(p[k]*s for k,s in zip(perm,signs)) for perm in PERMS for signs in itertools.product((-1,1),repeat=3)}))
        return np.array(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--max-points",type=int,required=True)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    if not 3<=a.degree<=13 or a.max_points<1 or a.seconds<=0:
        parser.error("requires degree 3–13, positive count and budget")
    rng=np.random.default_rng(a.seed)
    nterms=sum(1 for t in itertools.combinations_with_replacement(range(a.degree//2+1),3) if 0<sum(t)<=a.degree//2)
    def count(l):
        return sum(n*k for n,k in zip(l,SIZES))
    def dof(l):
        return sum(n*k for n,k in zip(l,PARAMS))
    def triple(l):
        return l[3]+2*l[5]+3*l[6]
    def double(l):
        return triple(l)+l[2]+2*l[4]
    q=a.degree//2
    double_need=sum(1 for t in itertools.combinations_with_replacement(range(q+1),3) if t[1]>0 and sum(t)<=q)
    triple_need=sum(1 for t in itertools.combinations_with_replacement(range(q+1),3) if t[0]>0 and sum(t)<=q)
    # Few-unknown exceptional structures also attempted (not a degree-of-freedom proof).
    end=time.monotonic()+a.seconds
    candidates=[]
    for l in layouts(a.max_points):
        if time.monotonic()>=end:
            break
        if dof(l)==0 or dof(l)<max(1,nterms-2) or double(l)<max(1,double_need-1) or triple(l)<max(0,triple_need-1):
            continue
        # x^2 y^2 (x^2-y^2)^2 integrates positively, so q>=8
        # requires unequal nonzero coordinates. Multiply by z^2 at q>=10.
        if q>=4 and not (l[4]+l[5]+l[6]):
            continue
        if q>=5 and not (l[5]+l[6]):
            continue
        candidates.append(l)
    candidates.sort(key=lambda l:(count(l),-dof(l),rng.random()))
    print(len(candidates),"layouts",nterms,"moments",flush=True)
    best=a.max_points+1
    stats={}
    rounds=0
    found=False
    while time.monotonic()<end:
        # Start from larger, more flexible configurations, then revisit the
        # smaller structures with randomized starts after obtaining an incumbent.
        live=[l for l in candidates if count(l)<best]
        if not live:
            break
        if q>=3 and not found:
            live.sort(key=lambda l:(-int(dof(l)>=nterms),-min(double(l),double_need),-min(triple(l),triple_need),-min(l[4]+l[5]+2*l[6],max(1,q+1)),-min(l[5]+2*l[6],max(1,q-1)),-min(l[4],2),-min(dof(l),nterms+6),max(0,l[1]-5),-count(l)//8,rng.random()))
            if rounds:
                rng.shuffle(live)
        else:
            rng.shuffle(live)
            if q>=3 and rounds%3!=2:
                live.sort(key=lambda l:(-count(l)//8,-int(dof(l)>=nterms),-min(l[4]+l[5]+l[6],max(1,q-2))))
            else:
                live.sort(key=lambda l:count(l)//8)
        for l in live:
            if time.monotonic()>=end:
                break
            if count(l)>=best:
                continue
            s=System(a.degree,l)
            x=rng.uniform(.09,.95,s.nvar)
            if rounds%2:
                x=np.sin(x*np.pi/2)
            # Very small/random layouts often have parameters on the boundary;
            # retain each stratum by bounded least-squares rather than snapping.
            fit=least_squares(lambda x:s.evaluate(x)[0],x,jac=lambda x:s.evaluate(x)[1],bounds=(1e-6,1-1e-6),max_nfev=100,ftol=1e-11,gtol=1e-13,xtol=1e-12)
            err=float(np.max(np.abs(fit.fun)))
            n=s.size
            stats[n]=min(stats.get(n,float('inf')),err)
            if err>2e-13:
                continue
            # Final undamped residual correction within the same open box;
            # it also helps underdetermined layouts where TRF stopped early.
            point=fit.x.copy()
            for _ in range(5):
                r,j=s.evaluate(point)
                candidate=point-np.linalg.lstsq(j,r,rcond=1e-12)[0]
                if not np.all((candidate>0)&(candidate<1)) or np.linalg.norm(s.evaluate(candidate)[0])>=np.linalg.norm(r):
                    break
                point=candidate
            err=float(np.max(np.abs(s.evaluate(point)[0])))
            X=s.expand(point)
            W=np.full(len(X),8./len(X))
            if len(X)!=n or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-5:
                continue
            stock=atlas.moment_residual('cube',a.degree,X,W)
            if stock>atlas.RES_TOL:
                continue
            best=n
            found=True
            rid=f"CA-C3-{a.degree:02d}-{n}-PI-SEQW"
            rule=dict(id=rid,domain="cube",degree=a.degree,dimension=3,points=n,family="symmetric_equal_weights",quality="PI",symmetry="full",origin="found",status="proposed",method=f"Full B3 equal-weight orbit layout {l}; normalized invariant even Legendre moment fit.",reproduce=dict(script="code/cube_equal_orbit_layout.py",seed=a.seed,command=shlex.join(["python","code/cube_equal_orbit_layout.py",*sys.argv[1:]])),nodes=X.tolist(),weights=W.tolist())
            a.out.mkdir(parents=True,exist_ok=True)
            write_rule(str(a.out/(rid+".json")),rule)
            print("Accepted",rid,"layout",l,"orthogonal",err,"stock",stock,"minsep",cKDTree(X).query(X,k=2)[0][:,1].min(),flush=True)
        rounds+=1
    print("attempt rounds",rounds,"best residual by count",dict(sorted(stats.items())),flush=True)


if __name__=="__main__":
    main()
