"""Continue a pentatope equal-weight rule to higher exactness with C5 orbit fits."""
import argparse,sys,time,json
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'code')]
from equal_lm_4d import Model
from rule_io import load_rule,write_rule,with_symmetry
from build_atlas import moment_residual,margin

def solve(m,x,target,end,maxit=100):
    n=len(x);F=m.full;P=np.vstack((np.eye(4),-np.ones((1,4))))
    def calc(y,jac):
        v,g=m.raw(y,jac);f=v.mean(0)@F-target
        b=np.c_[y,1-y.sum(1)]
        rows,cols=np.nonzero(b<1e-4);f=np.r_[f,3*(b[rows,cols]-1e-4)]
        if not jac:return f
        G=np.tensordot(F.T,g,axes=(1,1)).reshape(len(target),-1)/n
        J=np.zeros((len(rows),4*n))
        for k,r,c in zip(range(len(rows)),rows,cols):J[k,4*r:4*r+4]=3*P[c]
        return f,np.vstack((G,J))
    f,j=calc(x,True);lam=1e-4
    for it in range(maxit):
        if np.max(abs(f))<1e-13 or time.monotonic()>end:break
        A=j@j.T;old=f@f
        for k in range(14):
            B=A.copy();B.flat[::len(B)+1]+=lam
            d=-j.T@cho_solve(cho_factor(B,check_finite=False),f,check_finite=False)
            y=x+d.reshape(x.shape);h=calc(y,False)
            if h@h<old:
                x=y;lam=max(lam/4,1e-13);break
            lam*=5
        else:break
        f,j=calc(x,True)
    return x,np.max(abs(f))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--degree',type=int,default=9);p.add_argument('--seed',type=int,default=9449);p.add_argument('--seconds',type=int,default=180);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rng=np.random.default_rng(a.seed);end=time.monotonic()+a.seconds
    m=Model('pentatope',a.degree,'c5');raw=load_rule(a.source);x=np.array(raw['nodes'])
    # Restore a single representative of each approximate cyclic orbit.
    src=np.array(x[:(len(x)+4)//5]);print('basis',m.full.shape,'source',len(src),flush=True)
    best=None
    def save(z):
        X=np.vstack([z@A.T+b for A,b in m.group]);N=len(X);W=np.full(N,1/(24*N))
        res=moment_residual('pentatope',a.degree,X,W);mar=margin('pentatope',X);sep=cKDTree(X).query(X,k=2)[0][:,1].min()
        print('check',N,res,mar,sep,flush=True)
        if res>1e-11 or mar<1e-5 or sep<1e-5:return False
        rid=f'CA-T4-{a.degree:02d}-{N}-PI-EQW';r=dict(id=rid,domain='pentatope',degree=a.degree,dimension=4,points=N,quality='PI',family='equal_weights',origin='found',status='proposed',author='OpenAI (AI-assisted)',symmetry='none',method='C5 affine inward degree continuation and orbit removal. '+raw['method'],reproduce=dict(script='code/pentatope_equal_continue.py',seed=[a.seed],command=raw['reproduce']['command']+' && '+f'python code/pentatope_equal_continue.py --source {a.source} --degree {a.degree} --seed {a.seed} --seconds {a.seconds} --out results'),nodes=X.tolist(),weights=W.tolist());a.out.mkdir(parents=True,exist_ok=True);write_rule(a.out/(rid+'.json'),with_symmetry(r));return True
    for N in [65,70,75,80,85,90]:
        if time.monotonic()>end:break
        x=np.vstack((src,rng.dirichlet(np.ones(5),N-len(src))[:,:4]));target=m.raw(x)[0].mean(0)@m.full
        # Fade all moment discrepancies gradually, with orthogonal constraints.
        for t in [.2,.45,.7,1.]:
            x,e=solve(m,x,target*(1-t),min(end,time.monotonic()+18),80)
            print('stage',N*5,t,e,flush=True)
            if e>1e-5:break
        if e<1e-11 and save(x):best=x;break
    if best is None:return
    while time.monotonic()<end:
        N=len(best);i=rng.integers(N);x,e=solve(m,np.delete(best,i,axis=0),np.zeros(m.full.shape[1]),min(end,time.monotonic()+14),100)
        print('drop',N*5-5,e,flush=True)
        if e<1e-11 and save(x):best=x
if __name__=='__main__':main()
