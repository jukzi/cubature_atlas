"""Full-symmetry polynomial-unisolvent pyramid/prism orbit search."""
import argparse
import sys
import time
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import add_interpolation as interp
import build_atlas as atlas
import atlas_symmetry as sym
from rule_io import write_rule
from search_memory import dense_element_budget

def shapes(dom):
    return [(t,s) for t in range(3) for s in range(2)] if dom=='prism' else [(t,0) for t in range(4)]
def rep(dom,typ,z):
    t,s=typ
    a=expit(z)
    if dom=='pyramid':
        h=a[-1]
        uv=0 if t==0 else .03+.94*a[0]
        v=0 if t<=1 else uv if t==2 else uv*(.03+.94*a[1])
        return np.array([uv*(1-h),v*(1-h),h])
    h=(.01+.98*a[-1]) if s else 0
    if t==0: b=[1/3]*3
    elif t==1:
        f=.01+.98*a[0]
        b=[f,(1-f)/2,(1-f)/2]
    else:
        f=.01+.98*a[0]
        g=.01+.98*a[1]
        b=[f,(1-f)*g,(1-f)*(1-g)]
    return np.array([b[1],b[2],h])
def npar(dom,typ):
    t,s=typ
    return (0 if t==0 else 1 if t<=2 else 2)+1 if dom=='pyramid' else t+s
def orbit(dom,typ,z):
    r=rep(dom,typ,z)
    arr=np.array([sym.map_nodes(dom,g,r[None])[0] for g in sym.domain_maps(dom)])
    _,ix=np.unique(arr.round(12),axis=0,return_index=True)
    return arr[np.sort(ix)]
def chars(dom,q):
    maps=sym.domain_maps(dom)
    target=[]
    for g in maps:
        y=sym.map_nodes(dom,g,np.vstack([np.zeros(3),np.eye(3)]))
        # The centered linear actions have integral matrices. Newton's identity
        # for complete homogeneous characters gives exact integer traces of
        # each homogeneous polynomial degree.
        linear=np.rint((y[1:]-y[0]).T).astype(np.int64).astype(object)
        traces=[int(np.trace(np.linalg.matrix_power(linear,i))) for i in range(1,q+1)]
        h=[1]
        for n in range(1,q+1):
            total=sum(traces[j-1]*h[n-j] for j in range(1,n+1))
            if total % n:
                raise ArithmeticError("nonintegral character")
            h.append(total//n)
        target.append(sum(h))
    typ=shapes(dom)
    F=[]
    for t in typ:
        x=orbit(dom,t,np.linspace(-.8,.7,npar(dom,t)))
        F.append([np.sum(np.max(abs(sym.map_nodes(dom,g,x)-x),axis=1)<1e-10) for g in maps])
    return np.array(F).T,np.array(target)
def layouts(dom,q):
    F,b=chars(dom,q)
    if np.any(b < 0):
        return []
    if dom == 'prism':
        # The six prism orbit characters are linearly independent. Solve
        # their tiny integer system exactly rather than enumerate an
        # increasingly large Cartesian product at higher degrees.
        rows = [[Fraction(int(v)) for v in row] for row in np.column_stack((F, b))]
        for j in range(F.shape[1]):
            pivot = next(i for i in range(j, len(rows)) if rows[i][j])
            rows[j], rows[pivot] = rows[pivot], rows[j]
            scale = rows[j][j]
            rows[j] = [v / scale for v in rows[j]]
            for i, row in enumerate(rows):
                if i != j and row[j]:
                    rows[i] = [a - row[j]*c for a, c in zip(row, rows[j])]
        counts = [row[-1] for row in rows[:F.shape[1]]]
        if any(v < 0 or v.denominator != 1 for v in counts):
            return []
        counts = [int(v) for v in counts]
        return [counts] if np.array_equal(F @ counts, b) else []
    out=[]
    def visit(i,left,counts):
        if i==F.shape[1]:
            if np.all(left==0):out.append(counts)
            return
        col=F[:,i]
        pos=col>0
        for n in range(int(np.min(left[pos]//col[pos]))+1):
            visit(i+1,left-n*col,counts+[n])
    visit(0,b,[])
    return out

def search(dom,q,seed,seconds,out):
    rng=np.random.default_rng(seed)
    end=time.monotonic()+seconds
    M=interp.space_dimension(dom,q)
    # Evaluation matrices, finite-difference Jacobian and its factorization
    # share the dense workspace. Budget for simultaneous temporaries, not
    # an arbitrary degree limit, and refresh before each fit.
    if M*M > dense_element_budget(copies=12):
        print('Axial interpolation exceeds available dense workspace.', flush=True)
        return
    pats=layouts(dom,q)
    print(dom,q,'layouts',pats,flush=True)
    best=np.inf
    if not pats:return
    types=shapes(dom)
    vol=atlas.VOL[dom]
    while time.monotonic()<end:
        for pat in pats:
            if time.monotonic()>=end: return
            if M*M > dense_element_budget(copies=12):
                print('Axial interpolation exceeds available dense workspace.', flush=True)
                return
            ts=[t for t,n in zip(types,pat) for _ in range(n)]
            nps=[npar(dom,t) for t in ts]
            offsets=np.r_[0,np.cumsum(nps)]
            P=offsets[-1]
            def nodes(z):
                return [orbit(dom,t,z[a:b]) for t,a,b in zip(ts,offsets[:-1],offsets[1:])]
            # Evaluation matrices are node rows; average over orbit points.
            def mat(groups):
                return np.column_stack([interp.evaluation_matrix(dom,q,x).mean(axis=0) for x in groups])
            z=rng.uniform(-2.2,2.2,P)
            groups=nodes(z)
            if sum(map(len,groups))!=M: continue
            target=np.zeros(M)
            target[0]=1/np.sqrt(vol)
            # fit normalized masses; full orthogonal residual and soft positive exponentials.
            try:
                def res(v):
                    if time.monotonic()>=end: raise TimeoutError
                    g=nodes(v[:P])
                    return (mat(g)@np.exp(v[P:])-target)*np.sqrt(vol)
                fit=least_squares(res,np.r_[z,np.log(np.array(list(map(len,groups)))/M)],bounds=(-12,12),max_nfev=220,xtol=3e-13,ftol=3e-13,gtol=3e-13)
            except (TimeoutError,ValueError,np.linalg.LinAlgError):continue
            err=max(abs(fit.fun))
            if err>1e-11:continue
            groups=nodes(fit.x[:P])
            x=np.vstack(groups)
            w=np.concatenate([np.full(len(g),m*vol/len(g)) for g,m in zip(groups,np.exp(fit.x[P:]))])
            if len(x)!=M or min(w)<=1e-10 or atlas.margin(dom,x)<1e-6 or cKDTree(x).query(x,k=2)[0][:,1].min()<1e-5:continue
            if atlas.moment_residual(dom,q,x,w)>atlas.RES_TOL or not atlas.best_symmetric_rule(dict(domain=dom,nodes=x,weights=w)):continue
            metric=interp.interpolation_metrics(dom,x,interp.memory_budget())
            if metric['degree']!=q or metric['condition']>=best:continue
            best=metric['condition']
            script='code/symmetric_axial_interpolation.py'
            rule=dict(id=f'CA-{atlas.SYM[dom]}-{q:02d}-{M}-PI-SINTP',family='symmetric_interpolation',domain=dom,degree=q,dimension=3,points=M,quality='PI',symmetry='full',origin='found',status='proposed',author='Cubature Atlas numerical search',method='Full group character-matched orbit layouts; positive orbit mass fitting in normalized polynomial basis; full rank checked.',reproduce=dict(script=script,seed=seed,command=f'python {script} --domain {dom} --degree {q} --seed {seed} --seconds {seconds} --out results'),interpolation=metric,nodes=x.tolist(),weights=w.tolist())
            write_rule(out/(rule['id']+'.json'),rule)
            print('FOUND',dom,q,M,'condition',best,'res',err,'minw',min(w),'margin',atlas.margin(dom,x),flush=True)
            if best<100:return

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',choices=['pyramid','prism'],required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--seed',type=int,default=3301)
    p.add_argument('--seconds',type=int,default=30)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    search(a.domain,a.degree,a.seed,a.seconds,a.out)
