"""Bounded positive interior cubature search on [-1,1]^4 using B4 or C4 orbits."""
import argparse
import itertools as it
import time
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from numba import njit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from rule_io import write_rule
from atlas_symmetry import rule_symmetry_key

VOLUME=16.

def templates():
    out=[]
    for t in it.combinations_with_replacement(range(5),4):
        ids=sorted(set(t)-{0})
        if ids!=list(range(1,len(ids)+1)): continue
        p=np.array(sorted(set(it.permutations(t))))
        size=len(p)*2**sum(i>0 for i in t)
        out.append((size,len(ids),tuple(t),p))
    return sorted(out,key=lambda a:(a[0],a[1],a[2]))


def basis(degree,quarter=False):
    e=[]
    for t in it.product(range(degree+1),repeat=4):
        if sum(t)>degree or sum(t)%2: continue
        if quarter:
            r=(t[1],t[0],t[3],t[2])
            if t>r or (t==r and (t[0]+t[2])%2):continue
        elif any(v%2 for v in t) or t!=tuple(sorted(t,reverse=True)):continue
        e.append(t)
    return np.array(e)


def full_configs(degree, cap, target, max_configs=2000, prune=True):
    T=templates(); neq=len(basis(degree)); valid=[]; visited=0
    def walk(prefix, i, N, D):
        nonlocal visited
        visited+=1
        if visited>200000 or len(valid)>=max_configs:return
        if D>=neq:
            max_support=max(sum(k!=0 for k in T[j][2]) for j in prefix)
            if not prune or max_support>=min(4,degree//2):valid.append((N,D,tuple(prefix)))
            if D>=neq+4 and (not prune or max_support>=min(4,degree//2)):return
        if len(prefix)>=neq or len(valid)>=max_configs:return
        for j in range(i,len(T)):
            sz,k,*_=T[j]
            if N+sz>cap or visited>200000:break
            if sz==1 and prefix and prefix[-1]==j:continue
            walk(prefix+[j],j,N+sz,D+k+1)
    walk([],0,0,0)
    return [tuple(T[i] for i in cfg) for _,_,cfg in sorted(valid,key=lambda a:(a[0],abs(a[1]-neq),a[2]))]


def expansion(cfg,v,quarter=False):
    X=[];W=[];idx=0
    for sz,k,t,p in cfg:
        m=v[idx]; coords=v[idx+1:idx+1+k]; idx+=1+k
        if quarter:
            a,b,c,d=coords; xx=np.array([[a,b,c,d],[-b,a,-d,c],[-a,-b,-c,-d],[b,-a,d,-c]])
        else:
            pp=np.r_[0.,coords][p];xx=np.array([row*np.array(s) for row in pp for s in it.product(*[(-1,1) if z else (1,) for z in row])])
        X.extend(xx.tolist()); W.extend([m*VOLUME/sz]*len(xx))
    return np.array(X),np.array(W)


@njit(cache=True)
def orbit_moments_jac(E, target, scale, rows, offsets, sizes, v):
    """Analytic derivatives of every invariant orbit moment, in normalized mass coordinates."""
    m=len(E); q=len(v); res=-target.copy(); J=np.zeros((m,q))
    for i in range(len(offsets)-1):
        start=offsets[i]; weight=v[start]; sz=sizes[i]
        for t in range(sz):
            x=np.zeros(4)
            for c in range(4):
                k=rows[i,t,c]
                if k: x[c]=v[start+abs(k)]*(1 if k>0 else -1)
            for j in range(m):
                value=1.
                for c in range(4):value*=x[c]**E[j,c]
                res[j]+=weight*value/sz;J[j,start]+=value/sz
                for c in range(4):
                    k=rows[i,t,c];e=E[j,c]
                    if k==0 or e==0:continue
                    d=e*x[c]**(e-1)
                    for d2 in range(4):
                        if d2!=c:d*=x[d2]**E[j,d2]
                    J[j,start+abs(k)]+=weight*d*(1 if k>0 else -1)/sz
    for j in range(m):
        res[j]*=scale[j]
        for k in range(q):J[j,k]*=scale[j]
    return res,J


def solve(degree,cfg,rng,quarter=False,jacobian='analytic'):
    E=basis(degree,quarter); target=np.array([0 if any(e%2) else np.prod(1./(e+1)) for e in E]); scale=np.prod(np.sqrt(2*E+1),axis=1)
    offs=np.cumsum([0]+[k+1 for _,k,_,_ in cfg]); x0=[]; low=[];high=[]
    # moments use powers, with exact analytic chain via complex step on orbit reps
    for sz,k,t,p in cfg:
        x0.extend([1/len(cfg),*rng.uniform(-.85 if quarter else .04,.95,k)])
        low.extend([1e-10,*([-0.999999 if quarter else 1e-6]*k)]);high.extend([1.0,*([.999999]*k)])
    def f(v):
        res=np.zeros(len(E),dtype=v.dtype)
        for i,(sz,k,t,p) in enumerate(cfg):
            m=v[offs[i]]; z=v[offs[i]+1:offs[i+1]]
            if quarter:
                a,b,c,d=z; xx=np.array([[a,b,c,d],[-b,a,-d,c],[-a,-b,-c,-d],[b,-a,d,-c]])
            else:xx=np.r_[np.zeros(1,dtype=v.dtype),z][p]
            res+=m*np.prod(xx[:,None,:]**E[None,:,:],axis=2).mean(axis=0)
        return (res-target)*scale
    if jacobian=='analytic':
        patterns=[np.array([[1,2,3,4],[-2,1,-4,3],[-1,-2,-3,-4],[2,-1,4,-3]]) if quarter else p for _,_,_,p in cfg]
        sizes=np.array([len(p) for p in patterns]); rows=np.zeros((len(patterns),max(sizes),4),dtype=np.int64)
        for i,p in enumerate(patterns):rows[i,:len(p)]=p
        def f_analytic(v):return orbit_moments_jac(E,target,scale,rows,offs,sizes,v)[0]
        def jac(v):return orbit_moments_jac(E,target,scale,rows,offs,sizes,v)[1]
        if np.linalg.matrix_rank(jac(np.asarray(x0)),tol=1e-10)<len(E):return None
        sol=least_squares(f_analytic,x0,jac=jac,bounds=(low,high),gtol=1e-13,ftol=1e-13,xtol=1e-13,max_nfev=200)
    else:
        sol=least_squares(f,x0,jac='cs',bounds=(low,high),gtol=1e-13,ftol=1e-13,xtol=1e-13,max_nfev=200)
    if max(abs(f(sol.x)))>1e-12:return None
    X,W=expansion(cfg,sol.x,quarter)
    if len(set(map(tuple,np.round(X,10)))) != len(X) or min(W)<1e-9 or np.max(abs(X))>=.9999999:return None
    return X,W


def save(out,degree,family,X,W,method,seed,seconds=60,cap=None,jacobian='complex',strategy='small'):
    tag='MSYM' if family=='minimal_fully_symmetric' else 'MPC'; rid=f'CA-C4-{degree:02d}-{len(W)}-PI-{tag}'
    out.mkdir(parents=True,exist_ok=True)
    path=out/(rid+'.json')
    write_rule(path,dict(id=rid,domain='tesseract',dimension=4,degree=degree,points=len(W),quality='PI',family=family,symmetry=rule_symmetry_key(dict(domain='tesseract',nodes=X,weights=W)),origin='found',status='proposed',author='Cubature Atlas numerical search',method=method,reproduce=dict(script='code/tesseract_search.py',seed=seed,command=f'python code/tesseract_search.py --degree {degree} --family {family} --seed {seed} --max-nodes {cap or len(W)} --seconds {seconds} --jacobian {jacobian} --strategy {strategy} --out results'),nodes=X.tolist(),weights=W.tolist()))
    print('Accepted',rid,flush=True)
    return path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--degree',type=int,required=True);p.add_argument('--family',choices=('minimal_fully_symmetric','minimal_pointcount_for_degree_n_PI'),default='minimal_fully_symmetric');p.add_argument('--max-nodes',type=int,required=True);p.add_argument('--seconds',type=float,default=30);p.add_argument('--jacobian',choices=('analytic','complex'),default='analytic');p.add_argument('--strategy',choices=('small','diverse'),default='small');p.add_argument('--seed',type=int,default=42);p.add_argument('--out',type=Path,required=True);a=p.parse_args(argv);
    if a.degree<1 or a.max_nodes<1 or a.seconds<=0:p.error('positive degree, count and time required')
    if a.degree>15:print('Use four_d_warm_search.py with a proved source for higher degrees; this is the small cold-enumeration route.',flush=True);return
    rng=np.random.default_rng(a.seed);end=time.monotonic()+a.seconds;best=a.max_nodes+1
    if a.degree==1 and a.max_nodes>=1:save(a.out,a.degree,a.family,np.zeros((1,4)),np.array([16.]),'B4 centroid rule',a.seed);return
    if a.degree==3 and a.family=='minimal_fully_symmetric' and a.max_nodes>=16:
        X=np.array(list(it.product((-1/np.sqrt(3),1/np.sqrt(3)),repeat=4))); save(a.out,a.degree,a.family,X,np.ones(16),'B4 tensor product of the exact 2-point Gauss-Legendre rule (classical degree 3)',a.seed);return
    if a.degree==3 and a.family!='minimal_fully_symmetric' and a.max_nodes>=8:
        # Two orthogonal quarter-turn orbits: rotated cross polytope, exact covariance I/3.
        z=1/np.sqrt(3); cfg=[(4,4,None,None)]*2;X,W=expansion(cfg,[.5,z,z,z,z,.5,z,z,-z,-z],True);save(a.out,a.degree,a.family,X,W,'C4 rotated cross-polytope construction, exact covariance I/3 and central symmetry',a.seed);return
    modes=[False] if a.family=='minimal_fully_symmetric' else ([False,True] if a.strategy=='diverse' else [True,False])
    for quarter in modes:
        if quarter: cfgs=[[(4,4,None,None)]*k for k in range((len(basis(a.degree,True))+4)//5,(best-1)//4+1)]
        else:
            cfgs=full_configs(a.degree,best-1,best-1,max_configs=20000 if a.strategy=='diverse' else 2000,prune=a.jacobian=="analytic")
            if a.strategy=='diverse':cfgs.sort(key=lambda c:(-len(set(x[2] for x in c)),sum(x[0] for x in c)))
        for cfg in cfgs:
            n=sum(c[0] for c in cfg)
            if n>=best:continue
            for _ in range(2 if a.strategy=="diverse" else 5):
                if time.monotonic()>=end:return
                fit=solve(a.degree,cfg,rng,quarter,a.jacobian)
                if fit is not None:
                    save(a.out,a.degree,a.family,*fit,'C4 simultaneous quarter-turn moment fit' if quarter else 'B4 fully symmetric invariant moment fit',a.seed,a.seconds,a.max_nodes,a.jacobian,a.strategy);best=n;break
if __name__=='__main__':main()
