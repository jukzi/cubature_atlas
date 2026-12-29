import os,itertools,math,json,sys,time
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import softmax
from scipy.optimize import least_squares
from fractions import Fraction
from numba import njit
def exps(q):return np.array([a for a in itertools.product(range(q+1),repeat=4) if sum(a)<=q],dtype=np.int64)
def moment(a,dom):
    if dom=='pentatope':return Fraction(math.prod(math.factorial(int(x)) for x in a)*24,math.factorial(int(sum(a))+4))
    return math.prod(Fraction(1,int(x)+1) if x%2==0 else Fraction(0) for x in a)
@njit(cache=True)
def polys(x,e):
    n,d=x.shape
    f=np.empty((len(e),n));j=np.empty((len(e),n,d))
    for k in range(len(e)):
        for i in range(n):
            p=1.
            for c in range(d):p*=x[i,c]**e[k,c]
            f[k,i]=p
            for c in range(d):
                p=float(e[k,c])
                if p!=0.:
                    for h in range(d):p*=x[i,h]**(e[k,h]-(1 if h==c else 0))
                j[k,i,c]=p
    return f,j
def model(dom,q,n):
    e=exps(q)
    G=np.array([[float(moment(a+b,dom)) for b in e] for a in e])
    L=np.linalg.cholesky(G)
    wh=solve_triangular(L,np.eye(len(e)),lower=True)[1:]
    m=np.array([float(moment(a,dom)) for a in e])
    def decode(u):
        z=u.reshape(n,4)
        return softmax(np.c_[z,np.zeros(n)],axis=1)[:,:4] if dom=='pentatope' else np.tanh(z)
    def calc(u,jac=False):
        x=decode(u)
        f,j=polys(x,e)
        if not jac:return wh@(f.mean(axis=1)-m)
        if dom=='pentatope':
            d=x[:,:,None]*(np.eye(4)[None,:,:]-x[:,None,:])
            j=np.einsum('mic,ich->mih',j,d)
        else:j*= (1-x*x)[None,:,:]
        return wh@j.reshape(len(e),-1)/n
    return decode,calc
def main():
    out=Path("results")
    if "--out" in sys.argv:
        i=sys.argv.index("--out")
        out=Path(sys.argv[i+1])
        del sys.argv[i:i+2]
    dom=sys.argv[1]; q=int(sys.argv[2]); n=int(sys.argv[3]); sec=float(sys.argv[4]); seed=int(sys.argv[5]); maxtrial=int(sys.argv[6]) if len(sys.argv)>6 else 2**31
    start=time.monotonic();rng=np.random.default_rng(seed); decode,calc=model(dom,q,n)
    best=1; trial=0
    while time.monotonic()-start<sec and trial<maxtrial:
        if dom=='pentatope':
            b=rng.dirichlet(np.ones(5)*.8,n);u=np.log(b[:,:4]/b[:,4:]).ravel()
        else:u=np.arctanh(rng.uniform(-.95,.95,(n,4))).ravel()
        # custom min norm Newton using least square and line search
        for step in range(150):
            f=calc(u);norm=np.linalg.norm(f)
            if np.max(abs(f))<2e-13:break
            j=calc(u,True)
            s=np.linalg.lstsq(j,-f,rcond=1e-10)[0]
            sn=np.linalg.norm(s)
            if sn>4:s*=4/sn
            accepted=False
            for a in (1.,.5,.25,.125,.0625,.03125,.015625):
                v=u+a*s
                if np.linalg.norm(calc(v))<norm:
                    u=v;accepted=True;break
            if not accepted:break
        x=decode(u); err=np.max(abs(calc(u)))
        if err<best:
            best=err;print(trial,step,err,flush=True)
        inside = min(x.min(),(1-x.sum(axis=1)).min())>0 if dom=='pentatope' else np.max(np.abs(x))<1
        if err<2e-12 and inside:
            ID=f'CA-{"T4" if dom=="pentatope" else "C4"}-{q:02d}-{n}-PI-EQW'
            V=1/24 if dom=='pentatope' else 16
            data=dict(id=ID,domain=dom,family='equal_weights',dimension=4,degree=q,points=n,quality='PI',origin='found',status='proposed',symmetry='none',method='Equal weights with whitened monomial residual, min norm Newton, positive interior parametrization.',reproduce=dict(script='code/equal_recover_4d.py',seed=seed,command=f'python code/equal_recover_4d.py {dom} {q} {n} 3600 {seed} {trial+1}'),nodes=[[float(v) for v in row]+[V/n] for row in x])
            out.mkdir(parents=True,exist_ok=True);(out/(ID+'.json')).write_text(json.dumps(data,indent=1)+'\n');print('FOUND',ID,trial,flush=True);return
        trial+=1
if __name__=='__main__':main()
