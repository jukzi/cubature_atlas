"""Joint Oh cube fit with exact orbit types, union initialization and high-only orbit elimination."""
import argparse, itertools, time, sys, shlex
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from cube_oh_freeweights import System
from rule_io import load_rule,write_rule
import embedded_search as es

def extract(path):
    r=path if isinstance(path,dict) else load_rule(path)
    x=np.array(r['nodes']); w=np.array(r['weights']); keys=np.round(np.sort(np.abs(x),axis=1),10)
    groups={}
    for i,k in enumerate(keys):groups.setdefault(tuple(k),[]).append(i)
    a=[]
    for k,ix in groups.items():
        p=np.mean(np.sort(np.abs(x[ix]),axis=1),axis=0)
        tags=[]; vals=[]
        for v in p:
            if v<1e-8: tags.append(-1)
            elif vals and abs(v-vals[-1])<1e-8:tags.append(len(vals)-1)
            else:tags.append(len(vals));vals.append(v)
        a.append((tuple(tags),np.arccos(vals),w[ix].sum()/8,len(ix)))
    return r,a

def xyz(orb):
    t,p,*_=orb
    return np.array([0 if j<0 else np.cos(p[j]) for j in t])
def nodes(orb):
    return np.array(sorted({tuple(v*s for v,s in zip(p,sg)) for p in itertools.permutations(xyz(orb)) for sg in itertools.product((-1,1),repeat=3)}))

def fit(orb,wh,wl,shared,q,deadline,fade=None):
    H=System(q);L=System(q-2)
    n,k=len(wh),len(wl)
    inds=np.r_[np.arange(shared),np.arange(n,len(orb))]
    slices=[];ids=[];s=0
    for t,p,*_ in orb:
        slices.append(slice(s,s+len(p)));ids.append([s+j if j>=0 else -1 for j in t]);s+=len(p)
    pos=np.array(ids);ncoord=s
    z=np.r_[np.concatenate([p for t,p,*_ in orb]),wh*n,wl*k];m=H.K;l=L.K
    lo=np.r_[np.full(ncoord,2e-6),np.full(n+k,1e-6)];hi=np.r_[np.full(ncoord,np.pi/2-2e-6),np.full(n+k,np.inf)]
    best=(np.inf,None)
    def calc(z,jac=False):
        nonlocal best
        if time.monotonic()>deadline:raise TimeoutError()
        a=np.full(pos.shape,np.pi/2);mask=pos>=0;a[mask]=z[pos[mask]]
        w=z[s:s+n]/n;v=z[s+n:]/k
        b,db=H.eval(a[:n],w,jac); c,dc=L.eval(a[inds],v,jac)
        b/=48*H.target[0]/8;c/=48*L.target[0]/8
        if not jac:
            r=np.r_[b@w,c@v];r[[0,m]]-=1
            if fade is not None:r=np.r_[r,(w[fade[0]]-fade[1])*10]
            err=max(abs(r))
            if err<best[0]:best=(err,z.copy())
            return r
        db/=48*H.target[0]/8;dc/=48*L.target[0]/8
        J=np.zeros((m+l,len(z)));J[:m,s:s+n]=b/n;J[m:,s+n:]=c/k
        for i in range(n):
            for j in range(3):
                if pos[i,j]>=0:J[:m,pos[i,j]]+=db[j,:,i]*w[i]
        for i,ix in enumerate(inds):
            for j in range(3):
                if pos[ix,j]>=0:J[m:,pos[ix,j]]+=dc[j,:,i]*v[i]
        if fade is not None:
            row=np.zeros(len(z));row[s+fade[0]]=10/n;J=np.vstack([J,row])
        return J
    try:
        least_squares(calc,np.clip(z,lo+1e-9,hi-1e-9),jac=lambda z:calc(z,True),bounds=(lo,hi),max_nfev=1000,ftol=1e-14,xtol=1e-14,gtol=1e-14)
    except TimeoutError:pass
    e,z=best
    N=sum(o[3] for o in orb[:n]);K=sum(orb[i][3] for i in inds);U=sum(o[3] for o in orb)
    print(f'q{q-2}/{q} K{K}/H{N} U{U} ({m+l} equations {ncoord+n+k} unknowns) res {e:.6g}',flush=True)
    if e>1e-11:return None
    o=[(t,z[sl].copy(),mw,mul) for (t,p,mw,mul),sl in zip(orb,slices)]
    return o,z[s:s+n]/n,z[s+n:]/k,shared

def result(o,w,v,s):
    X=np.concatenate([nodes(p) for p in o]); W=np.concatenate([np.full(len(nodes(p)),t*8/len(nodes(p))) for p,t in zip(o,w)])
    low=[*o[:s],*o[len(w):]]
    V=np.concatenate([np.full(len(nodes(p)),t*8/len(nodes(p))) for p,t in zip(low,v)])
    return es.pair_result(X,W,V,sum(len(nodes(p)) for p in o[:s]))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--upper',type=Path,required=True);a.add_argument('--lower',type=Path,required=True);a.add_argument('--degree',type=int,required=True);a.add_argument('--seed',type=int,required=True);a.add_argument('--seconds',type=int,default=80);a.add_argument('--out',type=Path,required=True);a.add_argument('--mass',type=float,default=.02);a.add_argument('--resume',type=Path);args=a.parse_args()
    up,h=extract(args.upper);low,l=extract(args.lower);rng=np.random.default_rng(args.seed);end=time.monotonic()+args.seconds
    args.out.mkdir(exist_ok=True,parents=True)
    cmd='python code/embedded_cube_oh_union.py '+shlex.join(sys.argv[1:])
    # All low orbits promoted to shared; add the original high orbits with their normal mass.
    # Shared center already present in both rules must not be duplicated.
    Hn=[]; Wl=np.array([o[2] for o in l]);Wh=np.array([o[2]*args.mass for o in l])
    for p in h:
        ds=[np.linalg.norm(xyz(p)-xyz(o)) for o in l]
        if min(ds)<1e-9:Wh[np.argmin(ds)]+=p[2]*(1-args.mass)
        else:Hn.append(p)
    orb=l+Hn;wh=np.r_[Wh,[(1-args.mass)*o[2] for o in Hn]]
    if args.resume:
        rr=load_rule(args.resume)
        rlo=dict(rr,nodes=[rr['nodes'][i] for i,v in rr['embedding']['weights']],weights=[v for i,v in rr['embedding']['weights']])
        _,l=extract(rlo);_,hh=extract(rr)
        indices=[np.argmin([np.linalg.norm(xyz(p)-xyz(h)) for h in hh]) for p in l]
        orb=[hh[i] for i in indices]+[h for i,h in enumerate(hh) if i not in indices]
        base=(orb,np.array([o[2] for o in orb]),np.array([o[2] for o in l]),len(l))
    else:base=fit(orb,wh/wh.sum(),Wl/Wl.sum(),len(l),args.degree,min(end,time.monotonic()+20))
    if base is None:return
    while time.monotonic()<end:
        o,w,v,s=base;r=result(o,w,v,s)
        if es.valid_pair('cube',args.degree,*r):
            rec=es.candidate_record('cube',args.degree,r,(args.upper,up),cmd,args.seed);rec['method']='Joint octahedral orbit fit with high-only elimination; lower source '+low['id']+'. '+rec['method'];rec['reproduce']['script']='code/embedded_cube_oh_union.py'
            write_rule(args.out/(rec['id']+'.json'),rec);print("FOUND",rec['id'],es.pair_cost(r),'shared',sum(z[3] for z in o[:s]),flush=True)
        cand=list(range(s,len(w)));cand.sort(key=(lambda i:(w[i]/o[i][3],-o[i][3])) if args.resume else (lambda i:(-o[i][3],w[i])))
        found=False
        for i in cand:
            if time.monotonic()>=end:break
            if args.resume:
                reduced=base
                for frac in (.8,.6,.4,.2,.05,.002):
                    z,ww,vv,ss=reduced
                    b=fit(z,ww,vv,ss,args.degree,min(end,time.monotonic()+3),fade=(i,w[i]*frac))
                    if b is None:break
                    reduced=b
                if b is None:continue
                z,ww,vv,ss=reduced
                oo=z[:i]+z[i+1:];ww=np.delete(ww,i)
            else:oo=o[:i]+o[i+1:];ww=np.delete(w,i)
            near=min(range(len(ww)),key=lambda j:np.linalg.norm(xyz(oo[j])-xyz(o[i])))
            ww[near]+=1-ww.sum()
            b=fit(oo,ww/ww.sum(),v,s,args.degree,min(end,time.monotonic()+5))
            if b is not None:
                base=b;found=True;break
        if not found:break
if __name__=='__main__':main()
