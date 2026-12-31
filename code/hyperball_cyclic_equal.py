"""Equal-weight 4-ball rules using a cyclic rotation in two complex planes."""
import argparse, itertools, math, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, solve_triangular, lstsq
from scipy.spatial.distance import pdist
from numba import njit
from rule_io import write_rule

def moment(a):
    i,j,k,l=a
    return 2*math.factorial(i)*math.factorial(k)/math.factorial(i+k+2) if i==j and k==l else 0.

def basis(q,g,f):
    es=[]; terms=[]
    for a in itertools.product(range(q+1),repeat=4):
        if sum(a)>q or (a[0]-a[1]+f*(a[2]-a[3]))%g: continue
        b=(a[1],a[0],a[3],a[2])
        if a>b: continue
        es.append(a)
        terms.append([(a,1.)] if a==b else [(a,.5),(b,.5)])
        if a!=b:
            es.append(a)
            terms.append([(a,-.5j),(b,.5j)])
    imag=np.array([any(complex(c).imag for _,c in t) for t in terms])
    tar=np.array([sum(c*moment(a) for a,c in t).real for t in terms])
    G=np.array([[sum((c*d*moment(tuple(i+j for i,j in zip(a,b))) for a,c in t for b,d in s),0).real for s in terms] for t in terms])
    return np.array(es),imag,tar,solve_triangular(cholesky(G,lower=True),np.eye(len(G)),lower=True)[1:]

@njit(cache=True)
def polys(x,e,im):
    M,N=len(e),len(x)
    Q=np.max(e)
    vs=np.zeros((M,N)); js=np.zeros((M,N,4))
    for i in range(N):
        z=np.array([complex(x[i,0],x[i,1]),complex(x[i,0],-x[i,1]),complex(x[i,2],x[i,3]),complex(x[i,2],-x[i,3])])
        p=np.ones((4,Q+1),np.complex128)
        for h in range(4):
            for k in range(1,Q+1):
                p[h,k]=p[h,k-1]*z[h]
        for m in range(M):
            a,b,c,d=e[m]
            v=p[0,a]*p[1,b]*p[2,c]*p[3,d]
            vs[m,i]=v.imag if im[m] else v.real
            for h in range(4):
                if not e[m,h]:continue
                dv=complex(e[m,h],0)
                for j in range(4):dv*=p[j,e[m,j]-(1 if j==h else 0)]
                js[m,i,2*(h//2)]+=dv.imag if im[m] else dv.real
                dv*=1j if h%2==0 else -1j
                js[m,i,2*(h//2)+1]+=dv.imag if im[m] else dv.real
    return vs,js

def solve(args):
    q,g,f=args.degree,args.group,args.frequency
    e,im,tar,wh=basis(q,g,f); print("equations",len(wh),flush=True)
    rng=np.random.default_rng(args.seed); deadline=time.monotonic()+args.seconds
    def fun(x,c,center,jac=False):
        v,j=polys(x,e,im)
        t=tar.copy()
        t[0]-=center/c
        r=wh@(v.sum(1)*g/c-t)
        return (r,wh@j.reshape(len(e),-1)*g/c) if jac else r
    best=1e9
    for m in range(args.orbits,args.min_orbits-1,-1):
        for c0 in (0,1):
            c=m*g+c0
            for tr in range(args.tries):
                x=rng.normal(size=(m,4)); r=((rng.permutation(m)+rng.random(m))/m)**.25
                x*=r[:,None]/np.linalg.norm(x,axis=1)[:,None]
                if 'prev' in locals():
                    sel=rng.choice(len(prev),m,replace=False)
                    x=prev[sel].copy()+rng.normal(0,.01, size=(m,4))
                x/=np.maximum(1,np.linalg.norm(x,axis=1)[:,None]/.9999)
                last=1e9
                for it in range(160):
                    if time.monotonic()>deadline:return
                    r,j=fun(x,c,c0,True); norm=np.linalg.norm(r)
                    if norm<1e-12:break
                    step=lstsq(j,-r,cond=1e-10,lapack_driver='gelsy')[0].reshape(x.shape)
                    step*=min(1.,.5/max(1e-15,np.linalg.norm(step,axis=1).max()))
                    for a in (1.,.5,.25,.125,.0625,.03125,.015625):
                        y=x+a*step; y/=np.maximum(1,np.linalg.norm(y,axis=1)[:,None]/.9999)
                        if np.linalg.norm(fun(y,c,c0))<norm:
                            x=y;break
                    else:break
                    if it%20==0:print(c,tr,it,norm,flush=True)
                err=np.linalg.norm(fun(x,c,c0))
                print(c,tr,'final',err,flush=True)
                if err<1e-11:
                    z=x[:,0]+1j*x[:,1];w=x[:,2]+1j*x[:,3];ang=2*np.pi*np.arange(g)/g
                    z=(z[:,None]*np.exp(1j*ang)).ravel();w=(w[:,None]*np.exp(1j*f*ang)).ravel()
                    pts=np.c_[z.real,z.imag,w.real,w.imag]
                    if c0:pts=np.vstack([pts,np.zeros((1,4))])
                    if pdist(pts).min()<1e-6:continue
                    ident=f'CA-B4-{q:02d}-{c}-PI-EQW';script='code/hyperball_cyclic_equal.py'
                    record=dict(id=ident,domain='hyperball',family='equal_weights',dimension=4,degree=q,points=c,quality='PI',origin='found',status='proposed',symmetry='none',method='Equal weights with cyclic complex-plane rotation orbits, invariant complex moments, projected minimum-norm Newton and stratified volume starts.',reproduce=dict(script=script,seed=args.seed,command=f'python {script} --degree {q} --group {g} --frequency {f} --orbits {args.orbits} --min-orbits {args.min_orbits} --seed {args.seed} --tries {args.tries} --seconds {args.seconds} --out results'),nodes=pts.tolist(),weights=[np.pi**2/(2*c)]*c)
                    write_rule(args.out/(ident+'.json'),record);print('FOUND',ident,flush=True);prev=x;break
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key,default in [('degree',11),('group',10),('frequency',3),('orbits',40),('min-orbits',30),('seed',412),('tries',2),('seconds',130)]:p.add_argument('--'+key,type=int,default=default)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);solve(a)
