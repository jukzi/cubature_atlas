"""Positive spherical harmonic fits from four equal-area starts and warm rules.

Antipodal fits use positive log weights, or exactly fixed equal weights. The
solver removes actual pairs and writes every independently validated result.
"""
import argparse
import json
import math
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import sph_harm_y
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import build_atlas as atlas
from rule_io import _Number,dumps_rule,load_rule,unpack_rule,write_rule
from prepare_pr_rules import canonical_rule_path,copy_rule_text,is_proven_and_ready
from sphere_starts import STARTS
from sphere_free_search import angles
from sphere_harmonic_kernels import real_rows as native_rows,real_rows_fast
TAGS={'minimal_pointcount_for_degree_n_PI':'MPC','equal_weights':'EQW','theoretical_weights':'TW','minimal_fully_symmetric':'MSYM','fully_symmetric':'SYM'}
MAX_ELEMENTS=5_000_000
MAX_EXPLICIT_ELEMENTS=16_000_000
V=4*math.pi


def real_rows(n,central,th,ph,derivative=False):
    if real_rows_fast is not None:
        return native_rows(n,central,th,ph,derivative,orthonormal=True)
    rows=[]
    dt=[]
    dp=[]
    for l in range(0,n+1,2 if central else 1):
        m=np.arange(l+1)[:,None]
        if derivative:
            y,d=sph_harm_y(l,m,th[None,:],ph[None,:],diff_n=1)
        else:
            y=sph_harm_y(l,m,th[None,:],ph[None,:])
        for k in range(l+1):
            fac=1. if not k else math.sqrt(2)
            rows.append(fac*y[k].real)
            if k:
                rows.append(fac*y[k].imag)
            if derivative:
                dt.append(fac*d[k,:,0].real)
                dp.append(fac*d[k,:,1].real)
                if k:
                    dt.append(fac*d[k,:,0].imag)
                    dp.append(fac*d[k,:,1].imag)
    return np.array(rows),np.array(dt),np.array(dp)


class System:
    def __init__(self,n,central=True,fixed=False,max_elements=None):
        self.max_elements=MAX_ELEMENTS if max_elements is None else max_elements
        self.n=n
        self.central=central
        self.fixed=fixed
        self.factor=2 if central else 1
        self.K=sum(2*l+1 for l in range(0,n+1,2 if central else 1))
        # Avoid the physical poles without changing the solved moment problem.
        self.rot=Rotation.from_rotvec(np.array([.037,.053,.019]))

    def pack(self,X,W):
        th,ph=angles(self.rot.apply(X))
        return np.r_[th,ph] if self.fixed else np.r_[np.log(W),th,ph]

    def unpack(self,v):
        if self.fixed:
            th,ph=np.split(v,2)
            w=np.full(len(th),V/(len(th)*self.factor))
        else:
            a,th,ph=np.split(v,3)
            w=np.exp(a)
        return w,th,ph

    def nodes(self,v):
        w,t,p=self.unpack(v)
        X=self.rot.inv().apply(np.c_[np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
        return (np.r_[X,-X],np.r_[w,w]) if self.central else (X,w)

    def residual(self,v,jac=False):
        w,th,ph=self.unpack(v)
        if self.K*(self.K+len(v)+3*len(w))>self.max_elements:
            raise ValueError('spherical harmonic system exceeds dense budget')
        Y,Dt,Dp=real_rows(self.n,self.central,th,ph,jac)
        f=self.factor*Y@w
        f[0]-=math.sqrt(V)
        if not jac:
            return f
        cols=[Dt*w,Dp*w]
        if not self.fixed:
            cols.insert(0,Y*w)
        return f,self.factor*np.hstack(cols)

    def solve(self,v,deadline,maxeval=100):
        v=v.copy()
        f=self.residual(v)
        cost=f@f
        lam=1e-3
        for _ in range(maxeval):
            if np.max(abs(f))<=1e-14 or time.monotonic()>deadline:
                break
            f,J=self.residual(v,True)
            sc=1/np.maximum(np.linalg.norm(J,axis=0),.02)
            A=J*sc
            H=A@A.T
            diag=np.trace(H)/len(H)
            ok=False
            for _ in range(12):
                if time.monotonic()>deadline:
                    break
                try:
                    dv=-sc*(A.T@cho_solve(cho_factor(H+lam*diag*np.eye(len(H)),lower=True),f))
                except np.linalg.LinAlgError:
                    lam*=10
                    continue
                v1=v+dv
                w,t,p=self.unpack(v1)
                if not np.all(np.isfinite(w)) or np.min(w)<=1e-12 or np.max(t)>=math.pi-1e-9 or np.min(t)<=1e-9:
                    lam*=5
                    continue
                f1=self.residual(v1)
                c=f1@f1
                if np.isfinite(c) and c<cost:
                    v,f,cost=v1,f1,c
                    lam=max(lam/4,1e-13)
                    ok=True
                    break
                lam*=5
            if not ok:
                break
        return v if np.max(abs(f))<=2e-13 else None


def representatives(X,W,central):
    if not central:
        return X,W
    dist,ix=cKDTree(X).query(-X)
    if np.max(dist)>1e-9 or np.any(ix[ix]!=np.arange(len(X))) or not np.allclose(W,W[ix],rtol=1e-9,atol=1e-13):
        raise ValueError('warm sphere source is not weighted antipodal')
    keep=np.arange(len(X))<ix
    return X[keep],W[keep]


def valid(n,X,W,fixed):
    if np.min(W)<=0 or np.max(abs(np.linalg.norm(X,axis=1)-1))>1e-10 or len(np.unique(X,axis=0))!=len(W):
        return False
    if len(W)>1 and cKDTree(X).query(X,k=2)[0][:,1].min()<1e-5:
        return False
    if fixed and not np.allclose(W,V/len(W),atol=1e-14,rtol=1e-13):
        return False
    if abs(W.sum()-V)>1e-11 or atlas.moment_residual('sphere',n,X,W)>atlas.RES_TOL:
        return False
    # Evaluate ALL harmonics by degree, without allocating a dense full Jacobian.
    th,ph=angles(X)
    for l in range(n+1):
        Y=sph_harm_y(l,np.arange(l+1)[:,None],th[None,:],ph[None,:]);F=Y@W
        if l==0:
            F[0]-=math.sqrt(V)
        if np.max(abs(F))/math.sqrt(V)>1e-12:
            return False
    return True


def source_label(path):
    """Use a stable repository-relative source name where possible."""
    try:
        return canonical_rule_path(path.resolve().relative_to(ROOT).as_posix())
    except ValueError:
        return str(path)


def unchanged_warm_text(path, target_id, family, degree, replay, seed):
    """Keep the original numeric tokens and literal source attribution."""
    raw=path.read_text(encoding="utf8")
    original=load_rule(path,parse_float=_Number,parse_int=_Number)
    label=source_label(path)
    try:
        canonical=canonical_rule_path(path.resolve().relative_to(ROOT).as_posix())
    except ValueError:
        canonical=None
    # CI can inherit a copy proof only for an identical core (including
    # degree) from a canonical, already proven rule.
    target=f"rules/{family}/sphere/{target_id}.json"
    if (canonical and canonical!=target and original["family"]!=family
            and degree==int(original["degree"]) and is_proven_and_ready(path)):
        data=unpack_rule(json.loads(
            copy_rule_text(raw,canonical,target_id,family),
            parse_float=_Number,parse_int=_Number))
    else:
        data=original
        data.pop("copied_from",None)
        data.update(id=target_id,family=family,degree=degree,status="proposed")
        data["method"]=(f"Unchanged nodes and weights from {label}; "
                        f"independently validated at degree {degree}. "
                        +data.get("method",""))
    if data.get("reproduce",{}).get("command"):
        data["reproduce"]["command"]+=" && "+replay
    else:
        data["reproduce"]=dict(script="code/sphere_grid_search.py",seed=seed,command=replay)
    return dumps_rule(data)


def initial_source_attribution(rule, source, label):
    """A refit is a new numerical rule, not a literal literature copy."""
    if source is None:
        return
    original_author=source.get("author")
    citation=source.get("source") or label
    rule["source"]="Numerical warm start from "+(str(original_author)+"; " if original_author else "")+str(citation)+"; nodes or weights refitted."
    for key in ("reference","references","license","title","citation","doi","copyright","url"):
        if key in source:
            rule[key]=source[key]


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--degree',type=int,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--family',choices=tuple(TAGS),default='minimal_pointcount_for_degree_n_PI')
    ap.add_argument('--grid',choices=('auto',*STARTS),default='auto')
    ap.add_argument('--points',type=int,required=True)
    ap.add_argument('--from-rule',type=Path)
    ap.add_argument('--mode',choices=('central','free','full'),default='central')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--tries',type=int,default=4)
    ap.add_argument('--seconds',type=float,default=180)
    ap.add_argument('--max-elements',type=int,default=MAX_ELEMENTS,
                    help='explicit dense search budget (default 5,000,000; max 16,000,000)')
    args=ap.parse_args(argv)
    if not 1<=args.max_elements<=MAX_EXPLICIT_ELEMENTS:
        ap.error('--max-elements exceeds bounded search budget')
    if min(args.degree,args.points,args.tries)<1 or args.seconds<=0:
        ap.error('positive degree, count and budget required')
    if args.mode=='full':
        from sphere_full_harmonic_search import run
        run(args)
        return
    if args.family in ('minimal_fully_symmetric','fully_symmetric'):
        ap.error('full symmetric family requires --mode full')
    fixed=args.family in ('equal_weights','theoretical_weights')
    central=args.mode=='central'
    s=System(args.degree,central,fixed,max_elements=args.max_elements)
    end=time.monotonic()+args.seconds
    best=None
    best_count=10**9
    method=''
    source=load_rule(args.from_rule) if args.from_rule else None
    args.out.mkdir(parents=True,exist_ok=True)
    command=['python','code/sphere_grid_search.py','--degree',str(args.degree),'--family',args.family,'--mode',args.mode,'--grid',args.grid,'--points',str(args.points),'--seed',str(args.seed),'--tries',str(args.tries),'--seconds',str(args.seconds),'--out','DIR']
    if args.max_elements!=MAX_ELEMENTS:
        command+=['--max-elements',str(args.max_elements)]
    if args.from_rule:
        command+=['--from-rule',source_label(args.from_rule)]
    def accept(z,why,unchanged=False):
        nonlocal best,best_count,method
        if unchanged:
            X,W=np.asarray(source["nodes"],float),np.asarray(source["weights"],float)
        else:
            X,W=s.nodes(z)
        if len(W)>=best_count or not valid(args.degree,X,W,fixed):
            return False
        rid=f'CA-S2-{args.degree:02d}-{len(W)}-PI-{TAGS[args.family]}'
        replay=shlex.join(command)
        note=why+'; analytical harmonic derivatives, column-scaled damped Newton, '+('exact fixed uniform weights' if fixed else 'positive logarithmic weights')+'; validated incumbent, with node/pair deletion tried separately.'
        tmp=args.out/(rid+'.tmp')
        if unchanged:
            tmp.write_text(unchanged_warm_text(args.from_rule,rid,args.family,args.degree,replay,args.seed),encoding="utf8")
        else:
            if source and source.get('method'):
                note+=' Original warm-start method: '+source['method']
            if source and source.get('reproduce',{}).get('command'):
                replay=source['reproduce']['command']+' && '+replay
            rule=dict(id=rid,family=args.family,domain='sphere',dimension=3,degree=args.degree,points=len(W),quality='PI',origin='found',status='proposed',author='Cubature Atlas numerical search',method=note,reproduce=dict(script='code/sphere_grid_search.py',seed=(source.get('reproduce',{}).get('seed') if source and source.get('reproduce',{}).get('seed') is not None else args.seed),command=replay),nodes=X.tolist(),weights=W.tolist())
            initial_source_attribution(rule,source,source_label(args.from_rule) if args.from_rule else "")
            write_rule(tmp,rule)
        tmp.replace(args.out/(rid+'.json'))
        best,best_count,method=z,len(W),why
        print('Accepted',rid,flush=True)
        return True
    def attempt(v,why):
        # The constant moment is identically satisfied for exact uniform
        # weights and therefore contributes no independent equation.
        if time.monotonic()>=end or len(v)<s.K-int(fixed):
            return False
        try:
            z=s.solve(v,min(end,time.monotonic()+max(8,args.seconds*.3)))
        except (ValueError,np.linalg.LinAlgError):
            return False
        return z is not None and accept(z,why)
    if source and source['domain']=='sphere' and source['quality']=='PI':
        try:
            X,W=representatives(np.asarray(source['nodes']),np.asarray(source['weights']),central)
            v=s.pack(X,W)
            # A higher-degree start is already a valid incumbent when
            # its family constraint also holds after packing. Save it
            # before attempting reductions, even if not one deletion succeeds.
            why='Warm rule '+source_label(args.from_rule)
            if source['degree']<args.degree or (
                    not accept(v,why,unchanged=True) and not accept(v,why)):
                attempt(v,why)
        except ValueError:
            pass
    if best is None:
        keys=list(STARTS) if args.grid=='auto' else [args.grid]
        p=max(1,math.ceil((s.K-int(fixed))/(2 if fixed else 3)),math.ceil(args.points/s.factor))
        for j,k in enumerate(keys[:args.tries]):
            if time.monotonic()>end:
                break
            try:
                X,geo=STARTS[k](p if central else math.ceil(p/2),args.seed+j)
            except ValueError:
                continue
            if not central:
                X=np.r_[X,-X][:p]
            v=s.pack(X,np.full(len(X),V/(len(X)*s.factor)))
            attempt(v,str(geo))
    while best is not None and time.monotonic()<end:
        old=best_count
        w,t,p=s.unpack(best)
        if len(w)<=1:
            break
        # Equal weights rank by closest pair; free by lowest weight first.
        X=np.c_[np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)]
        dist,_=cKDTree(X).query(X,k=2)
        order=np.argsort(dist[:,1] if fixed else w)
        for j in order[:max(args.tries,3)]:
            t1,p1=np.delete(t,j),np.delete(p,j)
            w1=np.delete(w,j)
            v=np.r_[t1,p1] if fixed else np.r_[np.log(w1*V/(s.factor*w1.sum())),t1,p1]
            if attempt(v,method+f'; deleted {s.factor} nodes {old}→{old-s.factor}'):
                break
            if time.monotonic()>=end:
                break
        if best_count==old:
            break

if __name__=='__main__':
    main()
