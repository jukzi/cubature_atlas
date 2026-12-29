"""One-node elimination of positive interior 4D cubature rules with analytic gradients."""
import argparse, json, os, sys, time
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
sys.path.insert(0,str(ROOT/'tools'))
from cubature_generic import SimplexBasis,CubeBasis
from rule_io import unpack_rule,write_rule
from build_atlas import moment_residual,margin
from atlas_symmetry import rule_symmetry_key

def decompose(domain,q):
    """Log weights and logit coordinates enforce positive interior points."""
    q=q.reshape(-1,5);w=np.exp(q[:,0])
    if domain=='pentatope':
        x=softmax(np.c_[q[:,1:], np.zeros(len(q))],axis=1)[:,:4]
    else:
        x=np.tanh(q[:,1:])
    return x,w


def evaluate_parameters(B,domain,q):
    """Normalized orthonormal moment residual and analytic logit Jacobian."""
    x,w=decompose(domain,q)
    f,g=B.evaluate_values_and_gradients(x)
    r=f@w
    r[0]-=1
    if domain=='pentatope':
        gg=g*x.T[:,None,:]-np.sum(g*x.T[:,None,:],axis=0)[None,:,:]*x.T[:,None,:]
    else:
        gg=g*(1-x.T[:,None,:]**2)
    J=np.concatenate([f[None,:,:],gg],axis=0)*w[None,None,:]
    return r,J.transpose(1,2,0).reshape(B.num_basis,len(q))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=412)
    p.add_argument('--starts',type=int,default=20)
    p.add_argument('--nfev',type=int,default=300)
    p.add_argument('--seconds',type=int,default=60)
    p.add_argument('--degree',type=int)
    args=p.parse_args()
    source=unpack_rule(json.loads(args.source.read_text()))
    d=args.degree or source['degree']; dom=source['domain']
    assert d<=source['degree'] and dom in ('pentatope','tesseract')
    B=(SimplexBasis if dom=='pentatope' else CubeBasis)(4,d)
    X=np.asarray(source['nodes']); W=np.asarray(source['weights'])/B.volume
    start=time.monotonic(); rng=np.random.default_rng(args.seed)
    for i in range(args.starts):
        if time.monotonic()-start>args.seconds:break
        n=len(W)-1; removed=np.argsort(W)[i%len(W)]
        keep=np.arange(len(W))!=removed; x=X[keep].copy();w=W[keep].copy()
        near=np.argsort(np.linalg.norm(x-X[removed],axis=1))[:min(5,n)]
        w[near]+=W[removed]/len(near)
        if dom=='pentatope':
            u=np.log(x/(1-x.sum(1))[:,None])
        else:u=np.arctanh(x)
        if i>=len(W):u+=rng.normal(0,.05,u.shape)
        q=np.c_[np.log(w),u].ravel()
        last=None
        def both(q):
            nonlocal last
            if last is not None and np.array_equal(last[0],q): return last[1:]
            r,J=evaluate_parameters(B,dom,q)
            last=(q.copy(),r,J)
            return r,J
        fit=least_squares(lambda q:both(q)[0],q,jac=lambda q:both(q)[1],method='trf',
             x_scale='jac',max_nfev=args.nfev,ftol=1e-12,gtol=1e-12,xtol=1e-12,
             bounds=(-40.,40.))
        x,w=decompose(dom,fit.x); w*=B.volume
        residual=np.linalg.norm(fit.fun,np.inf)
        print(d,n,'drop',removed,'res',residual,'steps',fit.nfev,'margin',margin(dom,x),'minw',min(w),flush=True)
        if residual>1e-11 or margin(dom,x)<=1e-9 or min(w)<=1e-11 or cKDTree(x).query(x,k=2)[0][:,1].min()<1e-8:continue
        mr=moment_residual(dom,d,x,w)
        if mr>1e-11:continue
        rid=f"CA-{'T4' if dom=='pentatope' else 'C4'}-{d:02d}-{n}-PI-MPC"
        rule=dict(id=rid, family='minimal_pointcount_for_degree_n_PI',domain=dom,dimension=4,degree=d,points=n,quality='PI',origin='found',symmetry='none',status='proposed',author='OpenAI (AI-assisted)',
            method=f"One-node elimination from {source['id']} with mass redistribution, interior coordinate parameterization, orthonormal moments and analytic Jacobian using trust-region least squares.",
            reproduce=dict(script='code/refit4d.py',seed=args.seed,command=f"python code/refit4d.py --source {args.source} --degree {d} --seed {args.seed} --starts {i+1} --nfev {args.nfev} --seconds {args.seconds} --out results"), nodes=x.tolist(),weights=w.tolist())
        rule['symmetry']=rule_symmetry_key(rule)
        args.out.mkdir(parents=True,exist_ok=True)
        write_rule(args.out/(rid+'.json'),rule)
        print("FOUND",rid,'monomial residual',mr,flush=True)
        return
if __name__=='__main__':main()
