"""Full S3 triangle cubature with prescribed sqrt(lambda1 lambda2 lambda3) weights."""
import argparse
import itertools
from pathlib import Path
import math
import sys
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_legendre
from scipy.spatial.distance import pdist
from simplex_fixed_kernels import dubiner_blocks
from triangle_theoretical_polish import polish

def nodes(p, m, g, c):
    """Representatives: mirror orbits, sorted triples, optional barycentre."""
    t=p[:m]/2
    a=np.stack([t,t,1-2*t],1)
    u,v=p[m:].reshape(g,2).T
    b=np.stack([u/3,u/3+(1-u)*v/2,u/3+(1-u)*(1-v/2)],1)
    return np.concatenate([a,b,np.full((c,3),1/3,dtype=p.dtype)])

def invariants(x, powers):
    s=x[:,0]*x[:,1]+x[:,1]*x[:,2]+x[:,0]*x[:,2]
    t=x.prod(1)
    return np.stack([(3*s)**i*(27*t)**j for i,j in powers],1)

PERMUTATIONS = np.array(list(itertools.permutations(range(3))))


def stable_system(q):
    """Project the orthonormal Dubiner system onto its S3-invariant space.

    The monomial-invariant basis loses many digits to cancellation at high
    degrees. The projected orthogonal basis has singular values 1 and 0,
    so its independent rows can be obtained without an ill-conditioned inverse.
    """
    k = sum(0 < 2*i+3*j <= q for i in range(q//2+1)
            for j in range(q//3+1))
    z, w = roots_legendre(q+2)
    u, v = np.meshgrid((z+1)/2, (z+1)/2, indexing="ij")
    x = np.stack([u.ravel(), ((1-u)*v).ravel(), ((1-u)*(1-v)).ravel()], 1)
    weights = (np.outer(w,w)/2*(1-u)).ravel()

    def moments(x, imag=False):
        lam = x[:,PERMUTATIONS].reshape(-1,3)
        return dubiner_blocks(lam, np.ones(len(lam)), q, 6, imag=imag)/6

    values = moments(x)
    weighted = values*np.sqrt(weights)
    _, vectors = np.linalg.eigh(weighted@weighted.T)
    projection = vectors[:,-k:].T

    def residual(p,m,g,c):
        x = nodes(p,m,g,c)
        rho = np.sqrt(x.prod(1))*np.repeat([3,6,1],[m,g,c])
        return projection@(moments(x)@rho)/rho.sum()

    def jac(p,m,g,c):
        x = nodes(p,m,g,c)
        mult = np.repeat([3,6,1],[m,g,c])
        rho = np.sqrt(x.prod(1))*mult
        f = projection@moments(x)
        mean = (f@rho)/rho.sum()
        h = 1e-25
        first = np.r_[np.arange(m), m+2*np.arange(g)]
        second = m+2*np.arange(g)+1
        J = np.empty((k,len(p)))
        for cols, orbit in ((first,np.arange(m+g)), (second,m+np.arange(g))):
            if not len(cols):
                continue
            pc = p.astype(complex)
            pc[cols] += h*1j
            xc = nodes(pc,m,g,c)
            drho = (np.sqrt(xc.prod(1))*mult).imag/h
            derivative = projection@moments(xc, imag=True)/h
            J[:,cols] = ((derivative*rho+(f-mean[:,None])*drho)/rho.sum())[:,orbit]
        return J

    residual.jac = jac
    return residual,k


def system(q):
    if q >= 16:
        return stable_system(q)
    powers=[(i,j) for i in range(q//2+1) for j in range(q//3+1) if 0<2*i+3*j<=q]
    z,w=roots_legendre(q+2)
    u,v=np.meshgrid((z+1)/2,(z+1)/2,indexing="ij")
    x=np.stack([u.ravel(),((1-u)*v).ravel(),((1-u)*(1-v)).ravel()],1)
    weights=(np.outer(w,w)/2*(1-u)).ravel()
    f=invariants(x,powers)
    mean=weights@f
    _,R=np.linalg.qr((f-mean)*np.sqrt(weights[:,None]))
    transform=np.linalg.inv(R)
    def residual(p,m,g,c):
        x=nodes(p,m,g,c)
        rho=np.sqrt(x.prod(1))*np.repeat([3,6,1],[m,g,c])
        return (rho@invariants(x,powers)/rho.sum()-mean)@transform
    return residual,len(powers)

def expand(p,m,g,c):
    x=nodes(p,m,g,c)
    pts=[]
    for i,lam in enumerate(x):
        if i<m:
            pts.extend(np.roll(lam,j) for j in range(3))
        elif i<m+g:
            pts.extend(lam[list(j)] for j in itertools.permutations(range(3)))
        else:
            pts.append(lam)
    lam=np.asarray(pts)
    w=np.sqrt(lam.prod(1))
    w*=.5/w.sum()
    return lam[:,1:],w

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--degree",type=int,required=True)
    a.add_argument("--max-n",type=int,required=True)
    a.add_argument("--seed",type=int,default=42)
    a.add_argument("--seconds",type=float,default=60)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--min-n",type=int,default=3)
    a.add_argument("--deficit",type=int,default=0,help="Also try orbit layouts with fewer parameters than equations.")
    a.add_argument("--mixed-first",action="store_true")
    args=a.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/"tools")]
    import build_atlas as atlas
    from rule_io import write_rule
    res,k=system(args.degree)
    rng=np.random.default_rng(args.seed)
    end=time.monotonic()+args.seconds
    args.out.mkdir(exist_ok=True,parents=True)
    for n in range(args.min_n,args.max_n+1):
        configs=[(m,g,c) for c in range(2) for g in range(n//6+1) for m in range(n//3+1) if 3*m+6*g+c==n and m+2*g>=max(1,k-args.deficit)]
        if args.mixed_first:configs.sort(key=lambda t:abs(t[0]-t[1]))
        for m,g,c in configs:
            best=1e9
            for tr in range(42):
                if time.monotonic()>end:return
                p=rng.uniform(.02,.98,m+2*g)
                f=least_squares(res,p,jac=getattr(res,"jac","cs"),args=(m,g,c),bounds=(1e-5,1-1e-5),max_nfev=240,gtol=1e-13,ftol=1e-13,xtol=1e-13)
                err=float(max(abs(res(f.x,m,g,c))))
                best=min(best,err)
                if err>1e-10:continue
                polished = polish(args.degree,f.x,m,g,c)
                if args.degree >= 16 and max(abs(res(polished,m,g,c))) > 1e-10:
                    continue
                X,W=expand(polished,m,g,c)
                # Recompute density from the precise stored Cartesian coordinates.
                X=np.asarray(X,dtype=float)
                rho=np.sqrt((1-X.sum(1))*X.prod(1))
                W=.5*rho/rho.sum()
                sep=float(min(pdist(X)))
                margin=float(atlas.margin("triangle",X))
                mono=atlas.moment_residual("triangle",args.degree,X,W)
                dev=atlas.theoretical_weight_deviation("triangle",X,W)
                if sep<1e-5 or margin<=1e-6 or mono>atlas.RES_TOL or dev>atlas.THEO_WEIGHT_TOL:continue
                rid=f"CA-T2-{args.degree:02}-{n}-PI-STW"
                d=dict(id=rid,domain="triangle",degree=args.degree,dimension=2,points=n,family="symmetric_theoretical_weights",quality="PI",origin="found",status="proposed",author="Cubature Atlas numerical search",method=("Full S3 barycentric orbit configurations, prescribed theoretical weights sqrt(lambda1 lambda2 lambda3), " + ("symmetrized orthonormal Dubiner moment fit" if args.degree >= 16 else "whitened invariant moment fit") + " and high-precision Newton polish with exact invariant targets; increasing node counts."),reproduce=dict(script="code/triangle_theoretical_orbits.py",seed=args.seed,command=f"python code/triangle_theoretical_orbits.py --degree {args.degree} --max-n {args.max_n} --seed {args.seed} --seconds {args.seconds:g} --min-n {args.min_n} --deficit {args.deficit}{' --mixed-first' if args.mixed_first else ''} --out results"),nodes=X.tolist(),weights=W.tolist())
                write_rule(args.out/(rid+".json"),d)
                print("PASS",rid,(m,g,c),"orthogonal",err,"mono",mono,"density",dev,"sep",sep,"margin",margin,"trial",tr,flush=True)
                return
            print("miss",args.degree,n,(m,g,c),"best",best,flush=True)

if __name__=="__main__":main()
