"""Positive unisolvent 4D rules by reducing a mixture of proven compact rules and exact Duffy grids."""
import argparse
import itertools
from pathlib import Path
import shlex
import sys
import time
import numpy as np
from scipy.linalg import solve
from scipy.linalg.lapack import dgeqp3
from scipy.special import roots_jacobi
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import load_rule, write_rule


def duffy(order):
    factors=[roots_jacobi(order,3-i,0) for i in range(4)]
    X=np.stack(np.meshgrid(*[x for x,w in factors],indexing='ij'),axis=-1).reshape(-1,4)
    W=np.prod(np.stack(np.meshgrid(*[w for x,w in factors],indexing='ij'),axis=-1),axis=-1).ravel()
    X=(X+1)/2
    X=X*np.cumprod(np.c_[np.ones(len(X)),1-X[:,:-1]],axis=1)
    return X,W/W.sum()


def pool(domain, degree, rules, copies, grid, rng):
    X=[];W=[]
    for r in rules:
        x=np.asarray(r['nodes']);w=np.asarray(r['weights']);w=w/w.sum()
        if domain=='tesseract':
            transforms=list(itertools.product(itertools.permutations(range(4)),itertools.product((-1,1),repeat=4)))
            transforms=[transforms[i] for i in rng.permutation(len(transforms))[:copies]]
            for perm,sgn in transforms:
                X.append(x[:,perm]*sgn);W.append(w)
        else:
            X.append(x);W.append(w)
    if grid:
        x,w=duffy((degree+2)//2)
        X.append(x);W.append(w)
    xx,ids=np.unique(np.vstack(X),axis=0,return_inverse=True)
    ww=np.bincount(ids,weights=np.concatenate(W))/len(W)
    return xx,ww


def reduce(A,m,rng):
    M,N=A.shape
    scale=np.maximum(1,np.max(np.abs(A),axis=0))
    # Column scaling reduces the growth of the elimination basis.
    V=np.asfortranarray(A/scale)
    R,piv,tau,work,info=dgeqp3(V,overwrite_a=1)
    piv=piv-1
    print('QR diag min',abs(R[M-1,M-1]) if min(R.shape)>=M else -1,flush=True)
    if info != 0 or min(R.shape)<M or abs(R[M-1,M-1])<1e-12:
        return None
    del V,R,tau,work
    ids=piv[:M].copy()
    rest=piv[M:].copy()
    rng.shuffle(rest)
    b=m[ids]*scale[ids]
    c=m[rest]*scale[rest]
    T=solve(A[:,ids]/scale[ids],A[:,rest]/scale[rest],check_finite=False,overwrite_a=True,overwrite_b=True)
    for j in range(len(rest)):
        v=T[:,j].copy()
        ratios=np.divide(b,-v,out=np.full(M,np.inf),where=v < -1e-15)
        k=int(np.argmin(ratios))
        step=min(c[j],ratios[k])
        if step < -1e-10:
            print('negative pivot',j,step,flush=True)
            return None
        b+=step*v
        if step==c[j]:
            continue
        b[k]=c[j]-step
        ids[k]=rest[j]
        if j+1<len(rest):
            z=T[k,j+1:].copy()/v[k]
            T[:,j+1:]-=v[:,None]*z[None,:]
            T[k,j+1:]=z
    return ids


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',choices=('tesseract','pentatope'),required=True)
    p.add_argument('--degree',type=int,required=True)
    p.add_argument('--source',type=Path,nargs='+',required=True)
    p.add_argument('--copies',type=int,default=5)
    p.add_argument('--grid',action='store_true')
    p.add_argument('--seed',type=int,default=1501)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rng=np.random.default_rng(a.seed)
    rules=[load_rule(x) for x in a.source]
    assert all(r['domain']==a.domain and r['degree']>=a.degree and r['quality']=='PI' for r in rules)
    M=interp.space_dimension(a.domain,a.degree)
    X,m=pool(a.domain,a.degree,rules,a.copies,a.grid,rng)
    print(a.domain,a.degree,'Npool',len(m),'M',M,flush=True)
    estimate=8*max(2*len(m)*M+M*M, len(m)*M+2*M*M+2*M*(len(m)-M), 4*M*M)
    if estimate>610*1024**2:
        print('memory guard',flush=True)
        return
    A=interp.evaluation_matrix(a.domain,a.degree,X).T
    rhs=np.zeros(M);rhs[0]=A[0,0]
    print('pool error',np.max(abs(A@m-rhs)),flush=True)
    ids=reduce(A,m,rng)
    if ids is None:
        print('no full-rank positive support',flush=True)
        return
    B=A[:,ids]
    vol=atlas.VOL[a.domain]
    w=np.linalg.solve(B,rhs)*vol
    x=X[ids]
    del A,B
    print('minw',w.min(),flush=True)
    if w.min()<=0:return
    info=interp.interpolation_metrics(a.domain,x,interp.memory_budget())
    err=atlas.moment_residual(a.domain,a.degree,x,w)
    mar=atlas.margin(a.domain,x)
    sep=cKDTree(x).query(x,k=2)[0][:,1].min()
    print('stock',err,'condition',info,'margin',mar,'sep',sep,flush=True)
    if info['degree']!=a.degree or err>atlas.RES_TOL or mar<=0 or sep<1e-7:return
    rid=f'CA-{atlas.SYM[a.domain]}-{a.degree:02d}-{len(w)}-PI-INTP'
    labels=[f'rules/atlas/asym/PI/{a.domain}/{r["id"]}.json' for r in rules]
    cmd=shlex.join(['python','code/four_interp_compact_mix.py','--domain',a.domain,'--degree',str(a.degree),'--source',*labels,'--copies',str(a.copies),'--seed',str(a.seed),*(['--grid'] if a.grid else []),'--out','results'])
    old=rules[0].get('reproduce',{})
    method='Positive support reduction from a mixture of exact compact PI rules '+', '.join(r['id'] for r in rules)+(', including a Duffy Gauss-Jacobi product' if a.grid else ', including signed coordinate permutations')+'. QR basis selection and simplex pivots with independent square orthogonal moment solve. '+rules[0].get('method','')
    r=dict(id=rid,domain=a.domain,family='interpolation',degree=a.degree,dimension=4,points=len(w),quality='PI',status='proposed',origin='found',author='OpenAI (AI-assisted)',method=method,reproduce=dict(script='code/four_interp_compact_mix.py',seed=[old.get('seed'),a.seed],command=(old.get('command','')+' && ' if old.get('command') else '')+cmd),interpolation=info,nodes=x.tolist(),weights=w.tolist())
    a.out.mkdir(parents=True,exist_ok=True)
    write_rule(a.out/(rid+'.json'),r)
    print('FOUND',rid,flush=True)


if __name__=='__main__':
    main()
