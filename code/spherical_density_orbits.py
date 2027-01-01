"""Full octahedral theoretical-weight fits on ball and spherical shell."""
import argparse
import itertools
import math
from pathlib import Path
import time
import numpy as np
from atlas_kernels import compiled
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
from shell_boundary_warm import radial, spherical_moment, exponents, directions, shape, counts, PERMS
from rule_io import write_rule
import build_atlas as atlas

# origin, axis, edge-midpoint, diagonal, face-generic, two-equal, generic
SIZES = np.array([1, 6, 12, 8, 24, 24, 48])
NV = np.array([0, 1, 1, 1, 2, 2, 3])

def core(p, ks, E, shell):
    M = len(E)
    F = np.zeros(M)
    J = np.zeros((M,len(p)))
    nw = 0.
    dw = np.zeros(len(p))
    off = 0
    for k in ks:
        n = NV[k]
        s = np.zeros(3)
        ds = np.zeros((3,2))
        if k == 0:
            r = 0.
        else:
            r = p[off]
        if k == 1:
            s[0] = 1.
        elif k == 2:
            s[0] = s[1] = .5
        elif k == 3:
            s[:] = 1./3.
        elif k == 4:
            a = p[off+1]
            s[0],s[1] = a,1-a
            ds[0,0],ds[1,0] = 1.,-1.
        elif k == 5:
            a = p[off+1]
            s[0],s[1],s[2] = a,a,1-2*a
            ds[0,0],ds[1,0],ds[2,0] = 1.,1.,-2.
        elif k == 6:
            a,b = p[off+1],p[off+2]
            s[0],s[1],s[2] = a,b*(1-a),(1-b)*(1-a)
            ds[0,0],ds[1,0],ds[2,0] = 1.,-b,b-1.
            ds[1,1],ds[2,1] = 1-a,a-1
        den2 = (1-r)*(r-.5) if shell else 1-r*r
        w = SIZES[k]*math.sqrt(den2)
        wd = SIZES[k]*(1.5-2*r if shell else -2*r)/(2*math.sqrt(den2))
        nw += w
        if k:
            dw[off] = wd
        for i in range(M):
            e = E[i]
            deg = 2*np.sum(e)
            v = 0.
            dv = np.zeros(2)
            for perm in PERMS:
                a = s[perm[0]]**e[0]
                b = s[perm[1]]**e[1]
                c = s[perm[2]]**e[2]
                v += a*b*c/6.
                if n>1:
                    for m in range(n-1):
                        z=0.
                        if e[0]:
                            z+=e[0]*s[perm[0]]**(e[0]-1)*b*c*ds[perm[0],m]
                        if e[1]:
                            z+=e[1]*a*s[perm[1]]**(e[1]-1)*c*ds[perm[1],m]
                        if e[2]:
                            z+=e[2]*a*b*s[perm[2]]**(e[2]-1)*ds[perm[2],m]
                        dv[m]+=z/6.
            rr=r**deg
            F[i]+=w*v*rr
            if k:
                J[i,off] = v*(wd*rr + (w*deg*r**(deg-1) if deg else 0.))
                for m in range(n-1):
                    J[i,off+1+m]=w*rr*dv[m]
        off += n
    F/=nw
    J=(J-F.reshape(M,1)*dw.reshape(1,len(p)))/nw
    return F,J


_core_fast = compiled(core)

def setup(domain,q):
    E=np.array(exponents(q)[1:],dtype=np.int64)
    def moment(e):
        rad=radial(int(sum(e))) if domain=="shell" else 3/(2*sum(e)+3)
        return float(rad*spherical_moment(e))
    y=np.array([moment(e) for e in E])
    G=np.array([[np.mean([moment(e+f[ix]) for ix in PERMS]) for f in E] for e in E])-y[:,None]*y
    A=np.linalg.solve(np.linalg.cholesky(G),np.eye(len(E)))
    return E,y,A


def configurations(q,domain,cap):
    # At least one type with all three nonzero coordinates for xyz moments.
    # Enumerate small stratified orbit populations, with a variable centre on the ball only.
    M=len(exponents(q))-1
    configs=[]
    def visit(k,seq,N,V):
        if k==7:
            if V>=M and N<=cap and (q<7 or any(t in (3,5,6) for t in seq)):
                configs.append((N,V,tuple(seq)))
            return
        maxcount=(cap-N)//SIZES[k]
        if k==0:
            maxcount=0 if domain=="shell" else min(maxcount,1)
        if k>0:
            maxcount=min(maxcount,M+1)
        for a in range(maxcount+1):
            visit(k+1,seq+[k]*a,int(N+a*SIZES[k]),int(V+a*NV[k]))
    visit(0,[],0,0)
    return sorted(configs,key=lambda x:(x[0],x[1],len(x[2])))


def bounds(ks,domain):
    lo = []
    hi = []
    for k in ks:
        if not k:
            continue
        lo.append(.500001 if domain=="shell" else .00001)
        hi.append(.999999)
        lo.extend([.00001]*(NV[k]-1))
        hi.extend([.49999]*(NV[k]-1))
    return np.array(lo),np.array(hi)


def start(ks,domain,rng):
    p=[]
    n=sum(k!=0 for k in ks)
    # Stratify physical radial shells; permute radial assignment and mix density mass near outer edge.
    rad=np.linspace(.56 if domain=="shell" else .25,.97,n)
    rad=np.clip(rad+rng.normal(0,.04,n),.5001 if domain=="shell" else .01,.999)
    rng.shuffle(rad)
    idx=0
    for k in ks:
        if not k:
            continue
        p.append(rad[idx])
        idx += 1
        p.extend(rng.uniform(.025,.475,NV[k]-1))
    return np.array(p)


def materialize(ks,p,domain):
    X=[]
    off=0
    for k in ks:
        if not k:
            X.append([0.,0.,0.])
            continue
        r = p[off]
        s = shape(k, *p[off+1:off+NV[k]])
        X.extend(r*directions(s))
        off+=NV[k]
    X=np.array(X)
    r=np.linalg.norm(X,axis=1)
    W=np.sqrt((1-r)*(r-.5) if domain=="shell" else 1-r*r)
    W*=atlas.VOL[domain]/W.sum()
    return X,W


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=["shell","ball"],required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--max-points",type=int,required=True)
    parser.add_argument("--min-points", type=int, default=0)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--seed",type=int,default=34051)
    parser.add_argument("--starts",type=int,default=4)
    parser.add_argument("--balanced", action="store_true", help="Prioritize angularly diverse layouts with several off-axis variable shapes.")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    q = args.degree
    domain = args.domain
    E, y, A = setup(domain, q)
    rng=np.random.default_rng(args.seed)
    end=time.monotonic()+args.seconds
    configs=[c for c in configurations(q,domain,args.max_points) if c[0]>=args.min_points]
    if args.balanced:
        configs=[c for c in configs if len(set(c[2]) - {0})>=4 and sum(k>=4 for k in c[2])>=2]
        configs.sort(key=lambda c:(c[0],-len(set(c[2])),-sum(k>=4 for k in c[2]),-c[1]))
    print("moment count",len(E),"config count",len(configs),"minimum",configs[0] if configs else None,flush=True)
    best=args.max_points+1
    for N,V,ks0 in configs:
        if N>=best:
            break
        if time.monotonic()>end:
            break
        ks = np.array(ks0, dtype=np.int64)
        lo, hi = bounds(ks, domain)
        error=np.inf
        # Early rejection of configurations with no anisotropic flexibility.
        if q>=5 and all(k<=1 for k in ks):
            continue
        def ej(p):
            if time.monotonic()>end:
                raise TimeoutError
            f,J=(_core_fast or core)(p,ks,E,domain=="shell")
            return A@(f-y), A@J
        for trial in range(args.starts):
            x0=start(ks,domain,rng)
            try:
                sol=least_squares(lambda p:ej(p)[0],x0,jac=lambda p:ej(p)[1],bounds=(lo,hi),max_nfev=170,xtol=2e-13,ftol=2e-13,gtol=2e-13)
            except TimeoutError:
                return
            err = np.linalg.norm(sol.fun)
            error = min(error,err)
            if err>1e-10:
                continue
            X,W=materialize(ks,sol.x,domain)
            if len(X)!=N or pdist(X).min()<1.e-5:
                continue
            residual=atlas.moment_residual(domain,q,X,W)
            if residual>atlas.RES_TOL:
                continue
            if atlas.quality(W.min(),atlas.margin(domain,X))!="PI":
                continue
            rid=f"CA-{atlas.SYM[domain]}-{q:02d}-{N}-PI-STW"
            cmd=f"python code/spherical_density_orbits.py --domain {domain} --degree {q} --max-points {args.max_points} --seconds {args.seconds:g} --seed {args.seed} --starts {args.starts} --out results"
            if args.min_points:
                cmd=cmd.replace(" --out", f" --min-points {args.min_points} --out")
            if args.balanced:
                cmd=cmd.replace(" --out", " --balanced --out")
            rec=dict(id=rid,domain=domain,dimension=3,degree=q,points=N,family="symmetric_theoretical_weights",quality="PI",origin="found",status="proposed",method="Full octahedral orbit fit with the normalized physical theoretical density; concentric radial shells with independently varied orbit radii and shapes.",reproduce=dict(script="code/spherical_density_orbits.py",seed=args.seed,command=cmd),nodes=X.tolist(),weights=W.tolist())
            args.out.mkdir(parents=True,exist_ok=True)
            write_rule(args.out/(rid+".json"),rec)
            print("FOUND",rid,ks0,err,residual,"sep",pdist(X).min(),flush=True)
            best=N
            break
        print("attempt",N,V,ks0,error,flush=True)

if __name__=="__main__":
    main()
