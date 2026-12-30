"""Reduce a positive prism boundary-collocated triangle x Lobatto product in D3h orbit space."""
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import prism_sbp_collocated as p
from rule_io import load_rule

def start(n):
    b,face=p.boundary_orbits(n)
    t=load_rule(p.ROOT/'rules/atlas/sym/boundary_collocated/triangle'/f'{face}.json')
    T,W=np.array(t['nodes']),np.array(t['weights'])
    z=p.lobatto(n)
    l=np.polynomial.legendre.legval(z,[0]*(len(z)-1)+[1]); w=2/(len(z)*(len(z)-1)*l*l)
    orbits={}
    for i,xy in enumerate(T):
        for j,h in enumerate(z):
            v=np.r_[xy,h];key=p.orbit_key(v)
            if key not in orbits: orbits[key]=[v,0.]
            orbits[key][1]+=W[i]*w[j]
    bm={p.orbit_key(v):v for v in b}
    types=[];z0=[];bp=[];bw=[]
    for key,(v,w) in orbits.items():
        if key in bm:
            bp.append(bm[key]);bw.append(w);continue
        l=np.r_[v[:2],1-v[:2].sum()];l=np.sort(l)
        zz='0' if abs(v[2])<1e-8 else 'z'
        if max(l)-min(l)<1e-8:tri='c';q=[]
        elif min(l[1]-l[0],l[2]-l[1])<1e-8:
            if l[2]-l[1]<l[1]-l[0]:l=l[[1,2,0]]
            tri='m';q=[np.log(l[0]/l[2])]
        else:tri='g';q=list(np.log(l[:2]/l[2]))
        if zz=='z':q.append(np.arcsin(abs(v[2])))
        types.append((tri,zz));z0.extend([w,*q])
    return bp,types,np.r_[bw,z0],face

def fit(s,b,t,x,deadline):
    bv=s.values(np.array(b))[0];widx=np.r_[np.arange(len(b)),[sl.start for sl in p.blocks(t,len(b))]].astype(int)
    lo=np.full(len(x),-np.inf);hi=np.full(len(x),np.inf);lo[widx]=1e-5
    x=x.copy(); x[widx]=np.maximum(x[widx],1.01e-5)
    # Bound one fit by residual-call deadline.
    def fun(z):
        if time.monotonic()>deadline:raise TimeoutError
        return p.residual(s,t,bv,z)[0]
    try:
        f=least_squares(fun,x,jac=lambda z:p.residual(s,t,bv,z)[1],bounds=(lo,hi),ftol=1e-12,gtol=1e-12,xtol=1e-12,max_nfev=100)
    except TimeoutError:return None,1e3
    err=np.max(abs(f.fun));X=p.expand(s,t,b,f.x) if err<1e-12 else None
    if X is None or not p.collocated(X,s.n):return None,err
    return (t,b,f.x,X),err

def run(n,seconds,out):
    deadline=time.monotonic()+seconds
    s=p.System(n);b,t,x,face=start(n)
    X=p.expand(s,t,b,x)
    assert X is not None and p.collocated(X,n)
    command=f'python code/prism_sbp_warm.py --degree {n} --seconds {seconds} --out results'
    print('start',n,len(X),flush=True)
    initial_count = len(X)
    while True:
        # Never publish an unchanged product warm start.
        if len(X) < initial_count:
            p.save(n,out,X,face,t,0,command)
            import json
            dest=out/f"CA-W3-{n:02d}-{len(X)}-PI-SBP.json"
            rule=json.loads(dest.read_text());rule["method"]=f"D3h boundary-collocated positive rule via {face} x Gauss–Lobatto product, bounded trust-region orbit deletion and demotion with independently positive facet checks";rule["reproduce"]["script"]="code/prism_sbp_warm.py";rule["author"]="Cubature Atlas numerical search";rule["status"]="proposed";dest.write_text(json.dumps(rule,indent=1)+"\n")
            print(n,len(X),flush=True)
        cand=[(t,b[:i]+b[i+1:],np.delete(x,i)) for i in sorted(range(len(b)),key=lambda i:x[i])]
        cand += [(tt,b,xx) for tt,xx in p.moves(t,x,len(b))]
        # Reject invalid trace support before any fitting.
        changed=False
        for tt,bb,xx in cand:
            if time.monotonic()>deadline:break
            rows=np.array([[*q,1.] for v in bb for q in p.images(v)])
            if not p.collocated(rows,n):continue
            hit,err=fit(s,bb,tt,xx,min(deadline,time.monotonic()+5))
            print('try',sum(len(p.images(v)) for v in bb)+sum(p.size(k) for k in tt),err,flush=True)
            if hit is not None:
                t,b,x,X=hit;changed=True;break
        if not changed:break

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--degree',type=int,required=True);ap.add_argument('--seconds',type=int,default=80);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();run(a.degree,a.seconds,a.out)
