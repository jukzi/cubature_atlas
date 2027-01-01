"""Small full-symmetry surface embedded pairs, by exact orbit geometry."""
import argparse
import itertools
from pathlib import Path
import math
import sys
import numpy as np
from scipy.optimize import least_squares
from scipy.special import poch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from rule_io import load_rule, write_rule
from embedding import validate
from symmetric_embedding import symmetric_embedding_errors
import build_atlas as atlas

def orb(v):
    return np.array(sorted(set(tuple(s*a for s,a in zip(sign,p)) for p in set(itertools.permutations(v)) for sign in itertools.product((-1,1),repeat=len(v)))))

def special(d,k):
    return orb((1/math.sqrt(k),)*k+(0.,)*(d-k))

def moments(orbits,q):
    # All even monomial partitions of fixed total degree floor(q/2);
    # radial identity supplies lower degrees.
    d=orbits[0].shape[1]
    exps=[e for e in itertools.combinations_with_replacement(range(q//2+1),d) if sum(e)==q//2]
    targets=np.array([np.prod([poch(.5,a) for a in e])/poch(d/2,sum(e)) for e in exps])
    matrix=np.array([[np.mean(np.prod(x**(2*np.array(e)),axis=1)) for x in orbits] for e in exps])
    return matrix/targets[:,None],np.ones(len(exps))

def masses(orbits,q):
    a,b=moments(orbits,q)
    w=np.linalg.lstsq(a,b,rcond=None)[0]
    return w,np.max(abs(a@w-b))

def record(domain,q,high,hm,low,lm,out):
    vol=atlas.VOL[domain]
    x=np.vstack(high)
    w=np.concatenate([np.full(len(o),m*vol/len(o)) for o,m in zip(high,hm)])
    ids=[]
    extra=[]
    for o,m in zip(low,lm):
        for p in o:
            match=np.flatnonzero(np.max(abs(x-p),axis=1)<1e-14)
            v=float(m*vol/len(o))
            if len(match):
                ids.append([int(match[0]),v])
            else:
                extra.append(p.tolist()+[v])
    ids.sort()
    rid=f"CA-{atlas.SYM[domain]}-{q:02d}-{len(x)}-PI-SEMB"
    info=dict(degree=q-2,points=sum(map(len,low)),status="found",quality="PI",weights=ids)
    if extra:
        info["extra_nodes"]=extra
    r=dict(id=rid,domain=domain,family="symmetric_embedded",dimension=len(x[0]),degree=q,points=len(x),quality="PI",status="proposed",origin="found",author="ChatGPT",method="Positive signed-permutation orbit mass fits with separate lower weights on a smaller shared orbit support.",reproduce=dict(script="code/surface_embedded_orbits.py",seed=0,command="python code/surface_embedded_orbits.py --out results"),nodes=x.tolist(),weights=w.tolist(),embedding=info)
    errors=validate(r)+symmetric_embedding_errors(r)
    res=atlas.moment_residual(domain,q,x,w)
    if errors or res>atlas.RES_TOL or min(w)<=0:
        print("FAIL",rid,errors,res);return
    p=out/(rid+".json")
    write_rule(p,r)
    print("PASS",rid,"K",info["points"],"U",len(x)+len(extra),"res",res,"wmin",min(w))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--domain",choices=("sphere","sphere3"))
    p.add_argument("--degree",type=int)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.domain in (None, "sphere3") and args.degree in (None, 5):
        a,d=special(4,1),special(4,4)
        hm,err=masses([a,d],5)
        record("sphere3",5,[a,d],hm,[a],[1.],args.out)
    if args.domain == "sphere3":
        return
    a,b,c=special(3,1),special(3,3),special(3,2)
    if args.degree in (None, 9):
        lm,err=masses([a,b,c],7)
        best=None
        for t in np.linspace(.015,.485,951):
            o=orb((0.,math.sqrt(t),math.sqrt(1-t)))
            h=[a,b,c,o]
            hm,err=masses(h,9)
            if err<1e-12 and min(hm)>1e-5:
                key=min(hm[i]/len(h[i]) for i in range(len(h)))
                if best is None or key>best[0]:
                    best=(key,h,hm)
        if best:
            _,h,hm=best
            record("sphere",9,h,hm,[a,b,c],lm,args.out)
    if args.degree == 9:
        return
    # Try a common 38-node lower with an additional 24-node orbit.
    r=load_rule(ROOT/"rules/atlas/sym/PI/sphere/CA-S2-09-38-PI-MSYM.json")
    reps={}
    for x in r["nodes"]:
        k=tuple(sorted(round(abs(v),11) for v in x))
        reps.setdefault(k,x)
    low=[orb(tuple(sorted(abs(v) for v in rep))) for rep in reps.values()]
    lm,err=masses(low,9)
    print("lower q9",list(map(len,low)),lm,err)
    best=None
    for typ in (0,1):
        for t in np.linspace(.01,.49,29):
            def orbit(s):
                if typ==0:
                    return orb((0.,math.sqrt(float(s)),math.sqrt(1-float(s))))
                return orb((math.sqrt(float(s)),math.sqrt(float(s)),math.sqrt(1-2*float(s))))
            def f(z):
                mat,target=moments(low+[orbit(z[0])],11)
                return mat@z[1:]-target
            z=least_squares(f,np.r_[t,np.full(len(low)+1,1/(len(low)+1))],bounds=(np.r_[.0001,np.full(len(low)+1,1e-7)],np.r_[.4999,np.ones(len(low)+1)]),max_nfev=100,gtol=1e-13,ftol=1e-13,xtol=1e-13)
            res=np.max(abs(f(z.x)))
            union=np.vstack(low+[orbit(z.x[0])])
            if res<1e-12 and len(np.unique(np.round(union,12),axis=0))==len(union):
                if best is None or min(z.x[1:])>best[0]:
                    best=(min(z.x[1:]),low+[orbit(z.x[0])],z.x[1:])
    if best:
        _,h,hm=best
        record("sphere",11,h,hm,low,lm,args.out)
    else:
        print("No positive q11 H62 fit")
        # Fall back to the compact 50-node upper orbit layout with 24 lower-only
        # nodes from the existing 38-node degree-nine fully symmetric layout.
        upper=load_rule(ROOT/"rules/atlas/sym/PI/sphere/CA-S2-11-50-PI-MSYM.json")
        reps={}
        for x in upper["nodes"]:
            key=tuple(sorted(round(abs(v),11) for v in x))
            reps.setdefault(key,x)
        high=[orb(tuple(sorted(abs(v) for v in rep))) for rep in reps.values()]
        hm,err=masses(high,11)
        if err<1e-12 and min(hm)>0:
            record("sphere",11,high,hm,low,lm,args.out)
if __name__=="__main__":
    main()
