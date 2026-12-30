"""Remove individual nodes from a C5 pentatope EQW8 rule with affine inward penalties."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'code')]
from equal_lm_4d import Model
from build_atlas import moment_residual,margin
from rule_io import dumps_rule,with_symmetry
p=argparse.ArgumentParser()
p.add_argument('--degree',type=int,default=9)
p.add_argument('--ramp',action='store_true')
p.add_argument('--spread',type=float,default=0.)
p.add_argument('--seed',type=int,default=944)
p.add_argument('--seconds',type=int,default=60)
p.add_argument('--source',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
rng=np.random.default_rng(a.seed)
start=time.monotonic()
m=Model('pentatope',a.degree,'none')
# For no symmetry the basis contains all nonconstant orthogonal polynomials;
# retain its normalization, avoiding a dense orthogonal change of basis.
F=np.diag(m.ortho)[1:]
offset=1e-4
penalty=3.
def calc(x,jac=False,w=None):
    v,g=m.raw(x,jac)
    if w is None:w=np.full(len(x),1/len(x))
    f=(w@v[:,1:])*F
    b=np.c_[x,1-x.sum(1)]
    active=np.nonzero(b<offset)
    pp=(b[active]-offset)*penalty
    pairs=cKDTree(x).query_pairs(a.spread,output_type='ndarray') if a.spread else np.empty((0,2),dtype=int)
    dv=x[pairs[:,0]]-x[pairs[:,1]]
    d=np.linalg.norm(dv,axis=1)
    f=np.r_[f,pp,penalty*(d-a.spread)]
    if not jac:return f
    j=(g[:,1:,:]*w[:,None,None]).transpose(1,0,2).reshape(len(F),-1)*F[:,None]
    jp=np.zeros((len(pp),4*len(x)))
    i,k=active
    z=np.flatnonzero(k<4)
    jp[z,i[z]*4+k[z]]=penalty
    z=np.flatnonzero(k==4)
    for h in range(4):jp[z,i[z]*4+h]=-penalty
    js=np.zeros((len(pairs),4*len(x)))
    rows=np.arange(len(pairs))
    for h in range(4):
        js[rows,4*pairs[:,0]+h]=penalty*dv[:,h]/np.maximum(d,1e-15)
        js[rows,4*pairs[:,1]+h]=-penalty*dv[:,h]/np.maximum(d,1e-15)
    return f,np.vstack((j,jp,js))
def fit(x,maxit=80,w=None):
    lam=1e-5
    f,j=calc(x,True,w)
    cost=f@f
    for it in range(maxit):
        if np.max(abs(f))<1e-13:break
        if time.monotonic()-start>a.seconds:break
        A=j@j.T
        for _ in range(18):
            B=A.copy()
            B[np.diag_indices_from(B)]+=lam
            s=-j.T@cho_solve(cho_factor(B,check_finite=False),f,check_finite=False)
            y=x+s.reshape(x.shape)
            g=calc(y,w=w)
            c=g@g
            if c<cost:
                x=y
                lam=max(lam/4,1e-13)
                break
            lam*=5
        else:break
        f,j=calc(x,True,w)
        cost=f@f
    return x,np.max(abs(f)),it
raw=json.loads(a.source.read_text())
best=np.array(raw['nodes'])[:,:4]
print('setup',round(time.monotonic()-start,1),len(best),flush=True)
attempt=0
while time.monotonic()-start<a.seconds:
    n=len(best)
    if a.spread and attempt==0 and not getattr(a,'spread_done',False):
        a.spread_done=True
        idx=None
    elif attempt%4==0:
        d,i=cKDTree(best).query(best,k=2)
        idx=np.argmin(d[:,1])
    else:idx=rng.integers(n)
    x=best.copy() if idx is None else np.delete(best,idx,axis=0)
    if idx is None:x+=rng.normal(0,a.spread/4,x.shape)
    if a.ramp and idx is not None:
        y=best.copy()
        for t in [.7,.4,.15,0.]:
            w=np.ones(n);w[idx]=t;w/=w.sum()
            y,err,it=fit(y,40,w)
            if err>1e-8:break
        x=np.delete(y,idx,axis=0)
    x,err,it=fit(x,80)
    mar=margin('pentatope',x)
    sep=cKDTree(x).query(x,k=2)[0][:,1].min()
    print('attempt',attempt,'N',len(x),'err',err,'margin',mar,'sep',sep,'it',it,'secs',round(time.monotonic()-start,1),flush=True)
    attempt+=1
    if err>1e-11 or mar<1e-5 or sep<1e-5:continue
    n=len(x)+1
    W=np.full(n-1,1/(24*(n-1)))
    res=moment_residual('pentatope',a.degree,x,W)
    if res>1e-11:continue
    ID=f'CA-T4-{a.degree:02d}-{n-1}-PI-EQW'
    r=dict(id=ID,domain='pentatope',family='equal_weights',dimension=4,degree=a.degree,points=n-1,quality='PI',origin='found',status='proposed',symmetry='none',author='OpenAI (AI-assisted)',method='Asymmetric single-node removal with affine positivity penalties and orthogonal moments. '+raw['method'],reproduce=dict(script='code/pentatope_equal_release.py',seed=[41,a.seed],command=raw['reproduce']['command']+' && '+f"python code/pentatope_equal_release.py --degree {a.degree} --seed {a.seed} --seconds {a.seconds} --spread {a.spread:g} {'--ramp' if a.ramp else ''} --source results/{a.source.name} --out results"),nodes=x.tolist(),weights=W.tolist())
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/(ID+'.json')).write_text(dumps_rule(with_symmetry(r)))
    print('FOUND',n-1,'res',res,'margin',mar,'sep',sep,flush=True)
    best=x
    attempt=0
