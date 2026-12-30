"""C5-invariant equal weight search via free affine variables and inward penalties."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'),str(ROOT/'code')]
from equal_reduce_4d import orbit_reps,Fast
from build_atlas import moment_residual,margin
from rule_io import dumps_rule,with_symmetry
p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,required=True)
p.add_argument('--seed',type=int,default=944)
p.add_argument('--seconds',type=int,default=90)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
rng=np.random.default_rng(a.seed)
start=time.monotonic()
m=Fast('pentatope',8,'c5')
path=a.source
X=np.array(json.loads(path.read_text())['nodes'])[:,:4]
best=orbit_reps(m,X)[0]
n=len(best)
I=np.eye(4)
offset=1e-4
penalty=3.
def fit(x,nfev=100):
    n=len(x)
    Im=np.tile(np.vstack((I,-np.ones((1,4)))),(n,1))
    Jp=np.zeros((n,5,n,4))
    Jp[np.arange(n),:,np.arange(n),:] = np.vstack((I,-np.ones((1,4))))
    Jp=Jp.reshape(5*n,4*n)
    last=f=j=None
    def ev(z):
        nonlocal last,f,j
        if last is not None and np.array_equal(last,z):return f,j
        last=z.copy()
        q=z.reshape(n,4)
        v,g=m.m.raw(q,True)
        y=v.mean(axis=0)@m.m.full
        grad=np.tensordot(m.m.full.T,g,axes=(1,1)).reshape(len(y),-1)/n
        bary=np.c_[q,1-q.sum(1)].ravel()
        d=np.minimum(bary-offset,0.)
        f=np.r_[y,penalty*d]
        j=np.vstack((grad,penalty*(bary<offset)[:,None]*Jp))
        return f,j
    s=least_squares(lambda z:ev(z)[0],x.ravel(),jac=lambda z:ev(z)[1],method='lm',max_nfev=nfev,ftol=1e-12,gtol=1e-12,xtol=1e-12)
    return s.x.reshape(n,4),np.max(abs(s.fun))
def check(x,err,style):
    n=len(x)*5
    x=np.vstack([x@a.T+b for a,b in m.m.group])
    sep=cKDTree(x).query(x,k=2)[0][:,1].min()
    mar=margin('pentatope',x)
    W=np.full(n,1/(24*n))
    res=moment_residual('pentatope',8,x,W)
    if err>1e-11 or sep<1e-4 or mar<1e-5 or res>1e-11:return False
    ID=f'CA-T4-08-{n}-PI-EQW'
    r=dict(id=ID,domain='pentatope',family='equal_weights',dimension=4,degree=8,points=n,quality='PI',origin='found',status='proposed',symmetry='none',author='OpenAI (AI-assisted)',method=f'Equal-weight C5 orbit fit, {style}, orthonormal basis with inward affine-coordinate penalties. '+json.loads(path.read_text())['method'],reproduce=dict(script='code/pentatope_equal_c5.py',seed=[41,a.seed],command=json.loads(path.read_text())['reproduce']['command']+' && '+f'python code/pentatope_equal_c5.py --seed {a.seed} --seconds {a.seconds} --source results/{path.name} --out results'),nodes=x.tolist(),weights=W.tolist())
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/(ID+'.json')).write_text(dumps_rule(with_symmetry(r)))
    print('FOUND',n,'res',res,'margin',mar,'sep',sep,'style',style,flush=True)
    return True
best,err=fit(best,100)
print('start',n*5,'err',err,'margin',margin('pentatope',best),flush=True)
check(best,err,'pull-inward')
attempt=0
while time.monotonic()-start<a.seconds and len(best)>31:
    n=len(best)
    if attempt%4==0:
        q=best
        d=np.linalg.norm(q[:,None]-q[None],axis=-1)+np.eye(n)*1e3
        j=np.argmin(d.min(axis=1))
    else:j=int(rng.integers(n))
    k=1 if attempt%5!=4 else 2
    ij=[j] if k==1 else rng.choice(n,2,replace=False)
    x=np.delete(best,ij,axis=0)
    x+=rng.normal(0,[0.,.002,.01,.03][attempt%4],x.shape)
    x,err=fit(x,125)
    print('attempt',attempt,'N',len(x)*5,'err',err,'margin',margin('pentatope',x),'sec',round(time.monotonic()-start,1),flush=True)
    if check(x,err,'orbit removal and inward penalty'):
        best=x
        attempt=0
    else:attempt+=1
