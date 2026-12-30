"""Degree-nine shell boundary-collocated search with 38-point boundary supports.

Fit positive masses, squared inner radii, and the free squared angular
parameter of planar generic signed-permutation orbits.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import itertools,math,time,sys
import numpy as np
from scipy.optimize import least_squares
from shell_boundary_layers import exponents, radial, spherical_moment, orbit
from rule_io import write_rule
E=np.array(exponents(9)); d=E.sum(1)//2
y=np.array([float(radial(int(sum(a)//2))*spherical_moment(a.tolist())) for a in E])
b=(1-math.sqrt(1/3))/2
def D(k,b=b):
    if k==4:
        return np.array(sorted({tuple(s*v for s,v in zip(sig,p)) for sig in itertools.product((-1,1),repeat=3)
                for p in set(itertools.permutations([math.sqrt(b),math.sqrt(1-b),0]))}))
    return np.array(orbit(k))/math.sqrt(k)
P={k:D(k) for k in (1,2,3,4)}
s={k:len(v) for k,v in P.items()}
C={k:np.prod(v[:,None,:]**E[None,:,:],axis=2).mean(axis=0) for k,v in P.items()}
b0=[(k,t) for t in (0.25,1.) for k in (1,3,4)]
A0=np.column_stack([C[k]*t**d for k,t in b0])
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out",type=Path,required=True)
parser.add_argument("--seed",type=int,default=41309)
parser.add_argument("--seconds",type=float,default=90)
args=parser.parse_args()
rng=np.random.default_rng(args.seed)
start=time.monotonic()
configs=sorted((76+sum(s[k] for k in ks),ks) for m in (2,3,4) for ks in itertools.combinations_with_replacement((1,2,3,4),m) if 4 in ks)
for N,ks in configs:
    if time.monotonic()-start>args.seconds:break
    K=len(ks); n=6+K
    idx=[i for i,k in enumerate(ks) if k==4]
    def co(angles):
        columns=[]
        for i,k in enumerate(ks):
            if k!=4:
                columns.append(C[k])
            else:
                v=D(4,angles[idx.index(i)])
                columns.append(np.prod(v[:,None,:]**E[None,:,:],axis=2).mean(axis=0))
        return np.column_stack(columns)
    def eval(u):
        w=u[:n]; t=u[n:n+K]; angles=u[n+K:]
        A=np.column_stack([A0,co(angles)*t**d[:,None]])
        return (A@w-y)/y
    best=1e99
    for _ in range(10):
        if time.monotonic()-start>args.seconds:break
        u=np.r_[rng.dirichlet(np.ones(n))+1e-4,rng.uniform(.35,.9,K),rng.uniform(.08,.4,len(idx))]
        res=least_squares(eval,u,bounds=(np.r_[np.full(n,1e-5),np.full(K,.2501),np.full(len(idx),.0001)],np.r_[np.ones(n),np.full(K,.9999),np.full(len(idx),.4999)]),max_nfev=160,gtol=1e-13,ftol=1e-13,xtol=1e-13)
        e=np.linalg.norm(res.fun)
        best=min(e,best)
        if e<1e-11:
            X,W=[],[]
            for i,((k,t),w) in enumerate(zip(b0+list(zip(ks,res.x[n:n+K])),res.x[:n])):
                v=D(4,res.x[n+K+idx.index(i-6)]) if i>=6 and k==4 else P[k]
                X.extend(v*math.sqrt(t));W.extend([float(w)*7*math.pi/6/len(v)]*len(v))
            from scipy.spatial.distance import pdist
            if pdist(X).min()<1e-5:continue
            print('FOUND',N,ks,res.x,e,min(W),flush=True)
            rid=f"CA-H3-09-{N}-PI-SBP"
            data=dict(id=rid,domain="shell",dimension=3,degree=9,points=N,
                      quality="PI",family="boundary_collocated",status="proposed",origin="found",
                      author="OpenAI Codex (AI-assisted)",
                      method="Two exact 38-node spherical boundary trace supports and nonlinear fit of four interior orbits.",
                      reproduce=dict(script="code/shell_boundary_layers9.py",seed=args.seed,
                                     command=f"OPENBLAS_NUM_THREADS=1 python code/shell_boundary_layers9.py --seed {args.seed} --out results"),
                      nodes=np.asarray(X).tolist(),weights=np.asarray(W).tolist())
            args.out.mkdir(parents=True,exist_ok=True)
            write_rule(args.out/(rid+".json"),data)
            exit(0)
    print(N,ks,best,flush=True)
