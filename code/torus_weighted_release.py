"""Weighted Fourier moment fit on the torus, with warm point deletion."""
import argparse
import time
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import qr, cho_factor, cho_solve
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import build_atlas as atlas
from rule_io import load_rule, write_rule

def basis(q):
    L = 8*q+16
    v = 2*np.pi*np.arange(L)/L
    rho = 2+np.cos(v)
    weight = rho/(2*L)
    blocks = []
    for m in range(q+1):
        for parity in (0,1):
            K = (q-m-parity)//2
            if K < 0:
                continue
            B = ((rho/3)**m*np.sin(v)**parity)[:,None]*np.polynomial.chebyshev.chebvander(np.cos(v),2*K)
            Q,R = qr(B*np.sqrt(weight[:,None]),mode='economic')
            if np.min(np.abs(np.diag(R))) < 1e-13:
                raise ValueError('rank loss')
            vals = Q/np.sqrt(weight[:,None])
            F = np.fft.rfft(vals,axis=0)[:q+1]/L
            blocks.append((m,np.vstack([F[0].real,2*F[1:].real]),np.vstack([np.zeros(F.shape[1]),-2*F[1:].imag]),vals.T@weight if m==0 else np.zeros(F.shape[1])))
    return blocks

def features(p,q,blocks,jac=False):
    u,v,lw = p.T
    orders = np.arange(q+1)
    co,si = np.cos(v[:,None]*orders),np.sin(v[:,None]*orders)
    vals,du,dv,rhs = [],[],[],[]
    for m,C,S,r in blocks:
        F = co@C+si@S
        D = (-si*orders)@C+(co*orders)@S if jac else None
        if m==0:
            vals.append(F.T)
            rhs.extend(r)
            if jac:
                du.append(np.zeros_like(F.T))
                dv.append(D.T)
        else:
            c,s = np.sqrt(2)*np.cos(m*u),np.sqrt(2)*np.sin(m*u)
            vals.extend([(F*c[:,None]).T,(F*s[:,None]).T])
            rhs.extend(r)
            rhs.extend(r)
            if jac:
                du.extend([(-m*s[:,None]*F).T,(m*c[:,None]*F).T])
                dv.extend([(D*c[:,None]).T,(D*s[:,None]).T])
    B = np.vstack(vals)
    w = np.exp(lw)
    res = B@w-np.asarray(rhs)
    if not jac:
        return res
    J = np.stack([np.vstack(du)*w,np.vstack(dv)*w,B*w],axis=-1).reshape(len(res),-1)
    return res,J

def xyz(p):
    u,v,lw = p.T
    r = 2+np.cos(v)
    return np.c_[r*np.cos(u),r*np.sin(u),np.sin(v)],np.exp(lw)*atlas.VOL['torus']

def fit(p,q,blocks,deadline):
    best = p.copy()
    low = np.inf
    damp = 1e-5
    for i in range(1200):
        if time.monotonic()>deadline:
            break
        r,J = features(p,q,blocks,True)
        e = np.linalg.norm(r)
        if e < low:
            best,low = p.copy(),e
        if i%50==0:
            print('step',len(p),i,e,flush=True)
        if e<3e-13:
            break
        H = J@J.T
        for _ in range(8):
            A=H.copy()
            A.flat[::len(H)+1]+=damp
            try:
                d=J.T@cho_solve(cho_factor(A,check_finite=False),r,check_finite=False)
                t=p-d.reshape(p.shape)
                if np.max(np.abs(t[:,2]))>35:
                    raise ValueError('weight step')
                err=np.linalg.norm(features(t,q,blocks))
            except (ValueError,np.linalg.LinAlgError):
                err=np.inf
            if err<e:
                p=t
                damp=max(1e-15,damp*.3)
                break
            damp*=5
        else:
            break
    return best,low

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-rule',type=Path,required=True)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--counts',nargs='+',type=int,required=True)
    parser.add_argument('--seed',type=int,default=2026123108)
    parser.add_argument('--seconds',type=int,default=220)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    src=load_rule(args.from_rule)
    X=np.asarray(src['nodes'])
    q=args.degree
    rng=np.random.default_rng(args.seed)
    p=np.c_[np.arctan2(X[:,1],X[:,0]),np.arctan2(X[:,2],np.hypot(X[:,0],X[:,1])-2),np.log(np.asarray(src['weights'])/atlas.VOL['torus'])]
    blocks=basis(q)
    print('start',src['id'],np.linalg.norm(features(p,q,blocks)),flush=True)
    stop=time.monotonic()+args.seconds
    for N in args.counts:
        if N>=len(p) or time.monotonic()>stop:
            continue
        t=p.copy()
        while len(t)>N:
            pts,w=xyz(t)
            d,j=cKDTree(pts).query(pts,k=2)
            score=w*d[:,1]*(1+.2*rng.random(len(t)))
            i=int(score.argmin())
            t[j[i,1],2]=np.logaddexp(t[i,2],t[j[i,1],2])
            t=np.delete(t,i,axis=0)
        t,e=fit(t,q,blocks,min(stop,time.monotonic()+55))
        pts,w=xyz(t)
        sep=cKDTree(pts).query(pts,k=2)[0][:,1].min()
        raw=atlas.moment_residual('torus',q,pts,w)
        print('result',N,e,raw,sep,w.min(),flush=True)
        if e>1e-10 or raw>atlas.RES_TOL*.2 or sep<1e-5:
            continue
        p=t
        rid=f'CA-Q3-{q:02d}-{N}-PI-MPC'
        cmd=src['reproduce']['command']+' && python code/torus_weighted_release.py --from-rule rules/atlas/asym/PI/torus/'+src['id']+'.json --degree '+str(q)+' --counts '+' '.join(map(str,args.counts))+' --seed '+str(args.seed)+' --seconds '+str(args.seconds)+' --out results'
        rec=dict(id=rid,domain='torus',family='minimal_pointcount_for_degree_n_PI',dimension=3,degree=q,points=N,quality='PI',origin='found',status='proposed',author='OpenAI Codex (AI-assisted)',method='Weighted unrestricted Fourier moment warm deletion; '+src['method'],reproduce=dict(script='code/torus_weighted_release.py',seed=src['reproduce'].get('seed',args.seed),command=cmd),nodes=pts.tolist(),weights=w.tolist())
        args.out.mkdir(exist_ok=True,parents=True)
        write_rule(args.out/(rid+'.json'),rec)
if __name__=='__main__':
    main()
