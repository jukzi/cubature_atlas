"""Warm elimination of interior signed permutation orbits from two spherical trace supports."""
import argparse, itertools, math, time, sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from rule_io import load_rule, write_rule

def radial(k):
    return F(3,2*k+3)*(1-F(1,2)**(2*k+3))/(1-F(1,2)**3)
def spherical_moment(a):
    def dfact(k): return math.prod(range(k,0,-2))
    return F(math.prod(dfact(2*i-1) for i in a),dfact(2*sum(a)+1))
def exponents(n):
    return [(a,b,c) for a in range(n//2+1) for b in range(min(a,n//2-a)+1) for c in range(min(b,n//2-a-b)+1)]
PERMS=np.array(list(itertools.permutations(range(3))))
counts={1:6,2:12,3:8,4:24,5:24,6:48}
def shape(k,a=.15,b=.4):
    if k==1:return [1.,0.,0.]
    if k==2:return [.5,.5,0.]
    if k==3:return [1/3]*3
    if k==4:return [a,1-a,0.]
    if k==5:return [a,a,1-2*a]
    return [a,b*(1-a),(1-b)*(1-a)]
def directions(s):
    return np.array(sorted({tuple(sgn*v for sgn,v in zip(sig,p)) for sig in itertools.product((-1,1),repeat=3) for p in set(itertools.permutations(np.sqrt(np.maximum(0,s))))}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--degree",type=int,default=11);p.add_argument("--trace",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seconds",type=float,default=125);p.add_argument("--seed",type=int,default=162511);a=p.parse_args()
    E=np.array(exponents(a.degree)); d=E.sum(1)
    y=np.array([float(radial(int(sum(e)))*spherical_moment(e)) for e in E])
    trace=load_rule(a.trace); unique={}
    vs=np.array(trace["nodes"]); ws=np.array(trace["weights"])/(4*np.pi)
    for i,row in enumerate(vs):
        s=np.sort(row**2); key=tuple(np.round(s,12))
        if key not in unique:unique[key]=[s,0.]
        unique[key][1]+=ws[i]
    fixed=[item[0] for item in unique.values()]
    m=np.array([item[1] for item in unique.values()])
    types=[1 if np.count_nonzero(s)==1 else 2 if np.count_nonzero(s)==2 and abs(s[1]-s[2])<1e-10 else 3 if max(s)-min(s)<1e-10 else 4 if np.count_nonzero(s)==2 else 5 if min(abs(s[0]-s[1]),abs(s[1]-s[2]))<1e-10 else 6 for s in fixed]
    def col(s):return np.prod(np.asarray(s)[PERMS][:,None,:]**E,axis=2).mean(axis=0)
    gram=np.array([[np.mean([float(radial(int(sum(e+f)))*spherical_moment(e+f[ix])) for ix in PERMS]) for f in E] for e in E])
    whitening=np.linalg.solve(np.linalg.cholesky(gram),np.eye(len(E)))
    y0=whitening@y
    B=whitening@np.column_stack([col(s)*t**d for t in (.25,1.) for s in fixed])
    n0=B.shape[1]; bcount=2*trace["points"]; n=a.degree//2; k=n//2  # Lobatto exact to t-degree 2k+1
    mu=np.array([float(radial(j)) for j in range(2*k+3)])
    mod=[-.25*mu[j]+1.25*mu[j+1]-mu[j+2] for j in range(2*k)]
    poly=np.linalg.solve(np.array([[mod[i+j] for j in range(k)] for i in range(k)]),-np.array(mod[k:2*k]))
    grid=np.r_[.25,1.,np.sort(np.polynomial.polynomial.polyroots(np.r_[poly,1.]))]
    masses=np.linalg.solve(grid[None,:]**np.arange(len(grid))[:,None],mu[:len(grid)])
    print("grid",grid,masses,"types",types,"moments",len(E),flush=True)
    bw=np.r_[m*masses[0],m*masses[1]]
    state=[(typ,t,w*mass,s) for t,mass in zip(grid[2:],masses[2:]) for typ,w,s in zip(types,m,fixed)]
    rng=np.random.default_rng(a.seed);start=time.monotonic()
    def fit(bw,state,tries=3):
        ks=[r[0] for r in state];K=len(ks);nw=n0+K
        def angular(u):
            pos=nw+K;out=[]
            for typ in ks:
                if typ<4:s=shape(typ)
                elif typ==6:s=shape(typ,u[pos],u[pos+1]);pos+=2
                else:s=shape(typ,u[pos]);pos+=1
                out.append(s)
            return out
        def calculate(u):
            A=np.column_stack([B,whitening@(np.column_stack([col(s) for s in angular(u)])*u[nw:nw+K]**d[:,None])])
            return A@u[:nw]-y0
        angles=[]
        for typ,t,w,s in state:
            if typ==5:angles.append(sorted(s)[1])
            if typ==4:angles.append(sorted(s)[1])
            if typ==6:angles.extend([s[0],s[1]/(1-s[0])])
        x=np.r_[bw,[r[2] for r in state],[r[1] for r in state],angles];na=len(angles)
        lower=np.r_[np.full(nw,1e-5),np.full(K,.2501),[.0001]*na]
        upper=np.r_[np.ones(nw),np.full(K,.9999),[.4999]*na]
        best=1e99
        for trial in range(tries):
            if time.monotonic()-start>a.seconds:break
            x0=x.copy()
            if trial:
                x0[n0:nw]*=rng.uniform(.8,1.2,K);x0[nw:]+=rng.uniform(-.05,.05,len(x0)-nw)
            x0=np.clip(x0,lower+1e-8,upper-1e-8)
            sol=least_squares(calculate,x0,bounds=(lower,upper),max_nfev=220,xtol=1e-13,gtol=1e-13,ftol=1e-13)
            e=np.linalg.norm(sol.fun);best=min(e,best)
            if e<1e-10:
                u=sol.x;return (u[:n0],[(typ,t,w,s) for typ,t,w,s in zip(ks,u[nw:nw+K],u[n0:nw],angular(u))]),best
        return None,best
    bestN=999999
    def save(bw,state):
        nonlocal bestN
        X=[];W=[]
        for s,t,w in [(s,t,w) for t,ww in zip((.25,1.),[bw[:len(fixed)],bw[len(fixed):]]) for s,w in zip(fixed,ww)]+[(s,t,w) for typ,t,w,s in state]:
            v=directions(s)*math.sqrt(t);X.extend(v);W.extend([float(w)*7*math.pi/6/len(v)]*len(v))
        N=len(X);sep=pdist(X).min()
        if sep<1e-4 or N>=bestN:return False
        rid=f"CA-H3-{a.degree:02}-{N}-PI-SBP"
        data=dict(id=rid,domain="shell",dimension=3,degree=a.degree,points=N,quality="PI",family="boundary_collocated",status="proposed",origin="found",author="OpenAI Codex (AI-assisted)",method=f"Uniform shell warm orbit elimination from two independent positive {trace['points']}-node spherical traces and a radial Lobatto product; constrained invariant moment fit.",reproduce=dict(script="code/shell_boundary_warm.py",seed=a.seed,command=f"python code/shell_boundary_warm.py --degree {a.degree} --seed {a.seed} --trace {a.trace} --out results"),nodes=np.asarray(X).tolist(),weights=np.asarray(W).tolist())
        a.out.mkdir(parents=True,exist_ok=True);write_rule(a.out/(rid+".json"),data)
        print("FOUND",N,[r[0] for r in state],min(W),sep,flush=True);bestN=N;return True
    save(bw,state)
    while time.monotonic()-start<a.seconds:
        candidates=sorted(range(len(state)),key=lambda i:(-counts[state[i][0]],state[i][2]))
        winner=None
        for i in candidates:
            out,e=fit(bw,state[:i]+state[i+1:]);print("drop",counts[state[i][0]],"N",bestN-counts[state[i][0]],e,flush=True)
            if out and save(*out):winner=out;break
        if not winner:break
        bw,state=winner
if __name__=="__main__":main()
