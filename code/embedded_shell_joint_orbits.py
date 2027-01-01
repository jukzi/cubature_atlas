"""Joint positive shell embedded fits in octahedral orbit strata."""
import argparse, itertools, math, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"code")]
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist
from shell_boundary_warm import radial, spherical_moment, exponents, directions, shape, counts, PERMS
from rule_io import load_rule, write_rule
from symmetric_embedding import symmetric_embedding_errors
from embedding import validate
from build_atlas import VOL, moment_residual

def read(path):
    rule=load_rule(path); groups={}
    for x,w in zip(rule["nodes"],rule["weights"]):
        s=np.sort(np.array(x)**2); t=s.sum();s=s/t;key=tuple(np.round(np.r_[t,s],11))
        if key not in groups: groups[key]=[t,s,0.]
        groups[key][2]+=w/VOL["shell"]
    arr=[]
    for t,s,w in groups.values():
        a,b,c=s
        if b<1e-10:k,coords=1,[t]
        elif a<1e-10 and abs(b-c)<1e-10:k,coords=2,[t]
        elif c-a<1e-10:k,coords=3,[t]
        elif a<1e-10:k,coords=4,[t,b]
        elif min(b-a,c-b)<1e-10:k,coords=5,[t,b]
        else:k,coords=6,[t,a,b/(1-a)]
        arr.append((k,np.array(coords),w))
    return rule,arr

def search(upper,lower,seconds,seed,out,q,augment="both"):
    up,A=read(upper);lo,B=read(lower);rng=np.random.default_rng(seed);end=time.monotonic()+seconds
    vol=VOL["shell"]; best=up["points"]+lo["points"]; found=None
    # Add an extra lower axial orbit to permit a radial overlap while
    # retaining the full lower invariant moment constraints.
    if q==9 and augment!="none":
        i=next(i for i,b in enumerate(B) if b[0]==1)
        k,v,w=B[i]
        B[i]=(k,v-.025,w/2); B.append((k,v+.025,w/2))
        lo["points"]+=6
        best+=6
        if augment=="both":
            i=next(i for i,b in enumerate(A) if b[0]==1)
            k,v,w=A[i]
            A[i]=(k,v-.06,w/2); A.append((k,v+.06,w/2))
            up["points"]+=6
            best+=6
    def system(n):
        E=np.array(exponents(n)); d=E.sum(1)
        target=np.array([float(radial(int(sum(e)))*spherical_moment(e)) for e in E])
        gram=np.array([[np.mean([float(radial(int(sum(e+f)))*spherical_moment(e[ix]+f)) for ix in PERMS]) for f in E] for e in E])
        wh=np.linalg.solve(np.linalg.cholesky(gram),np.eye(len(E)))
        return E,d,target,wh
    hi,low=system(q),system(q-2)
    pairs=[(i,j) for i,a in enumerate(A) for j,b in enumerate(B) if a[0]==b[0]]
    combos=[]
    for n in range(1,len(B)+1):
        for c in itertools.combinations(pairs,n):
            if len({i for i,j in c})==len({j for i,j in c})==n:
                saving=sum(counts[A[i][0]] for i,j in c)
                combos.append((saving,c))
    combos.sort(reverse=True)
    if augment=="low":combos.sort(key=lambda s:s[0])
    for saving,c in combos:
        if time.monotonic()>end:break
        if best<=up["points"]+lo["points"]-saving:continue
        order=[i for i,j in c]+[i for i in range(len(A)) if i not in {i for i,j in c}]
        ordlo=[j for i,j in c]+[j for j in range(len(B)) if j not in {j for i,j in c}]
        S=[A[i] for i in order]+[B[j] for j in ordlo[len(c):]]
        H=len(A);L=len(B);nh=len(S);idxL=list(range(len(c)))+list(range(H,nh))
        ks=[s[0] for s in S];nparam=[len(s[1]) for s in S];off=np.r_[0,np.cumsum(nparam)]
        starts=[np.r_[[A[i][2] for i in order],[B[j][2] for j in ordlo],np.concatenate([s[1] for s in S])]]
        lb=np.r_[np.full(H+L,1e-7),np.concatenate([np.r_[.2500001,np.full(k-1,.00001)] for k in nparam])]
        ub=np.r_[np.ones(H+L),np.concatenate([np.r_[.9999999,np.full(k-1,.49999)] for k in nparam])]
        def make(v):
            V=v[H+L:];rows=[]
            for i,k in enumerate(ks):
                t,*ang=V[off[i]:off[i+1]]
                rows.append((t,np.array(shape(k,*ang))))
            return rows
        def eq(v):
            if time.monotonic()>end:raise TimeoutError
            rows=make(v);out=[]
            for (E,d,y,wh),indices,masses in [(hi,range(H),v[:H]),(low,idxL,v[H:H+L])]:
                C=np.column_stack([np.prod(s[PERMS][:,None,:]**E,axis=2).mean(axis=0)*t**d for i in indices for t,s in [rows[i]]])
                out.extend(wh@(C@masses-y))
            return out
        for trial in range(4):
            x0=starts[0].copy()
            if trial:x0[H+L:]+=rng.normal(0,.015,len(x0)-H-L)
            try:
                sol=least_squares(eq,np.clip(x0,lb+1e-10,ub-1e-10),bounds=(lb,ub),max_nfev=300,ftol=3e-13,gtol=3e-13,xtol=3e-13)
            except TimeoutError:return
            e=np.max(np.abs(sol.fun));print(q,saving,c,trial,e,flush=True)
            if e>1e-10:continue
            R=make(sol.x);X=[];W=[];lw=[];extra=[];Sshared=sum(counts[A[i][0]] for i,j in c)
            for i in range(H):
                t,s=R[i];D=directions(s)*math.sqrt(t);X.extend(D);W.extend([vol*sol.x[i]/len(D)]*len(D))
            for j,i in enumerate(idxL):
                t,s=R[i];D=directions(s)*math.sqrt(t);weight=float(vol*sol.x[H+j]/len(D))
                if i<H:lw.extend([weight]*len(D))
                else:extra.extend([list(map(float,x))+[weight] for x in D])
            if pdist(np.array(X+ [np.array(x[:3]) for x in extra])).min()<1.e-5:continue
            N=len(W);K=len(lw)+len(extra);cost=N+len(extra);rid=f"CA-H3-{q:02d}-{N}-PI-SEMB"
            rec=dict(id=rid,family="symmetric_embedded",domain="shell",dimension=3,degree=q,points=N,quality="PI",status="proposed",origin="found",author="Cubature Atlas numerical search",method="Joint full-octahedral moment fit of positive shell orbits with shared orbit radii and shapes.",reproduce=dict(script="code/embedded_shell_joint_orbits.py",seed=seed,command=f"python code/embedded_shell_joint_orbits.py --upper {upper} --lower {lower} --degree {q} --seconds {seconds} --seed {seed} --augment {augment} --out results"),nodes=np.array(X).tolist(),weights=list(map(float,W)),embedding=dict(degree=q-2,points=K,status="found",quality="PI",weights=list(enumerate(lw)),extra_nodes=extra))
            rec["method"]+=" Lower start: "+lo["method"]+" Upper start: "+up["method"]
            rec["reproduce"]["command"]=up["reproduce"]["command"]+" && "+lo["reproduce"]["command"]+" && "+rec["reproduce"]["command"]
            rec["reproduce"]["seed"]=[*np.atleast_1d(up["reproduce"]["seed"]).tolist(),*np.atleast_1d(lo["reproduce"]["seed"]).tolist(),seed]
            rec["embedding"]["weights"]=[list(x) for x in rec["embedding"]["weights"]]
            if not extra:rec["embedding"].pop("extra_nodes")
            err=validate(rec)+symmetric_embedding_errors(rec);res=moment_residual("shell",q,np.array(X),W)
            if err or res>1e-11:print("rejected",err,res,flush=True);continue
            if cost<best:
                best=cost;out.mkdir(parents=True,exist_ok=True);write_rule(out/(rid+".json"),rec);print("FOUND",rid,N,K,Sshared,cost,res,flush=True)
            break

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--upper",type=Path,required=True);p.add_argument("--lower",type=Path,required=True)
    p.add_argument("--degree",type=int,required=True);p.add_argument("--seconds",type=int,default=80);p.add_argument("--seed",type=int,default=3309);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--augment",choices=["none","low","both"],default="both")
    a=p.parse_args();search(a.upper,a.lower,a.seconds,a.seed,a.out,a.degree,a.augment)
