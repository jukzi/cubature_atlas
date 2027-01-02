"""Warm cyclic cone equal-mass orbit continuation and deletion."""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from cone_equal_mixed import expand
from cone_eqw_gap import jacobi
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from cone_eqw_gap import evaluate, project, collapsed, physical, start
from round_volume_warm import modes, verify
from rule_io import load_rule, write_rule


@njit(cache=False)
def evaluate_weighted(p,n,mode,want_jac,counts):
    N=len(p);E=len(mode);total=counts.sum()
    R=np.zeros(E)
    J=np.zeros((E,3*N if want_jac else 0))
    for i in range(N):
        x,y,z=p[i]
        t=2*(x*x+y*y)-1
        q=2*z-1
        pw=np.ones(n+1);cp=np.ones(n+1,np.complex128)
        for m in range(1,n+1):
            pw[m]=pw[m-1]*z
            cp[m]=cp[m-1]*complex(x,y)
        P=np.zeros((n+1,n+1));D=P.copy();H=P.copy();G=P.copy()
        for m in range(n+1):
            jacobi((n-m)//2,0,m,t,P[m],D[m])
            jacobi(n-m,0,2*m+2,q,H[m],G[m])
        for e in range(E):
            m,j,k,d,s=mode[e]
            f=math.sqrt((d+1)*(2 if m else 1)*(2*k+2*d+3)/3.)
            angular=cp[m].imag if s else cp[m].real
            radial=P[m,j]*angular
            height=pw[d]*H[d,k]
            R[e]+=f*radial*height*counts[i]/total
            if want_jac:
                dcp=m*cp[max(m-1,0)]
                dx=dcp.imag if s else dcp.real
                dy=dcp.real if s else -dcp.imag
                J[e,3*i]=f*(dx*P[m,j]+4*x*D[m,j]*angular)*height*counts[i]/total
                J[e,3*i+1]=f*(dy*P[m,j]+4*y*D[m,j]*angular)*height*counts[i]/total
                J[e,3*i+2]=f*radial*(d*pw[max(d-1,0)]*H[d,k]+2*pw[d]*G[d,k])*counts[i]/total
    return R,J


def fit(p,degree,k,seconds,ax,maxit=1500,min_damping=1e-11):
    mode=modes(degree,'none')[1:]
    mode=mode[mode[:,0]%k==0]
    counts=np.r_[np.full(len(p)-ax,k),np.ones(ax,dtype=int)]
    cols=np.array([i for i in range(3*len(p)) if i//3<len(p)-ax or i%3==2])
    p=project(p.copy(),3e-6)
    p[-ax:,:2]=0
    end=time.monotonic()+seconds
    R,J=evaluate_weighted(p,degree,mode,True,counts)
    J=J[:,cols]
    err=np.linalg.norm(R)
    lam=.001
    for it in range(maxit):
        if time.monotonic()>=end or err<8e-14:break
        H=J@J.T
        diag=max(np.mean(np.diag(H)),1e-12)
        for _ in range(14):
            try:
                delta=J.T@cho_solve(cho_factor(H+lam*diag*np.eye(len(R))),R)
            except np.linalg.LinAlgError:
                lam*=5
                continue
            step=np.zeros(p.size)
            step[cols]=delta
            u=project(p-step.reshape(p.shape),3e-6)
            T,_=evaluate_weighted(u,degree,mode,False,counts)
            et=np.linalg.norm(T)
            if et<err:
                p,R,err=u,T,et
                lam=max(lam*.3,min_damping)
                break
            lam*=4
        else:break
        R,J=evaluate_weighted(p,degree,mode,True,counts)
        J=J[:,cols]
        if it%100==99:print('step',it,err,flush=True)
    return p,err


def representatives(X, order):
    tree = cKDTree(X)
    angle = 2*np.pi/order
    c,s = np.cos(angle),np.sin(angle)
    Q = X.copy()
    Q[:,:2] = X[:,:2] @ np.array([[c,s],[-s,c]])
    d,idx = tree.query(Q)
    if d.max() > 1e-8:
        raise ValueError('not a cyclic rule')
    seen = set()
    regular = []
    axis = []
    for i in range(len(X)):
        if i in seen:
            continue
        j = i
        orb = []
        while j not in orb:
            orb.append(j)
            j = idx[j]
        seen.update(orb)
        if len(orb)==1:
            if np.linalg.norm(X[i,:2]) > 1e-10:
                raise ValueError('nonaxial singleton')
            axis.append(X[i])
        elif len(orb)==order:
            regular.append(X[i])
        else:
            raise ValueError('non-generic cyclic orbit')
    if not axis:
        raise ValueError('no axial singleton')
    return collapsed(np.vstack([regular,axis])),len(axis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degree',type=int,required=True)
    parser.add_argument('--group',type=int,default=3)
    parser.add_argument('--source',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--seconds',type=int,default=120)
    parser.add_argument('--batch',type=int,default=10)
    parser.add_argument('--max-iterations',type=int,default=1500)
    parser.add_argument('--lift-seconds',type=float,default=100)
    parser.add_argument('--fit-seconds',type=float,default=20)
    parser.add_argument('--min-damping',type=float,default=1e-11)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--add-orbits',type=int,default=0)
    parser.add_argument('--out',type=Path,required=True)
    a = parser.parse_args()
    src = load_rule(a.source)
    k = a.group
    P,ax = representatives(np.asarray(src['nodes']),k)
    rng = np.random.default_rng(a.seed)
    if a.add_orbits:
        Q = start(2048,rng)
        for _ in range(a.add_orbits):
            X = expand(P,k,ax)
            d = cKDTree(X).query(physical(Q))[0]
            idx = np.argmax(d)
            P = np.vstack((P[:-ax],Q[idx],P[-ax:]))
    mode = modes(a.degree,'none')[1:]
    evaluate_weighted(start(2,rng),a.degree,mode[:2],True,np.ones(2,dtype=np.int64))
    stop = time.monotonic()+a.seconds
    a.out.mkdir(parents=True,exist_ok=True)

    def save(p,err):
        X = expand(p,k,ax)
        W = np.full(len(X),math.pi/3/len(X))
        ok,mono,margin = verify('cone',a.degree,X,W)
        sep = cKDTree(X).query(X,k=2)[0][:,1].min()
        if not (ok and mono<1e-13 and sep>1e-5 and margin>1e-7):
            print('stock reject',len(X),err,mono,margin,sep,flush=True)
            return False
        rid=f'CA-K3-{a.degree:02d}-{len(X)}-PI-EQW'
        old=src.get('reproduce',{})
        chain=old.get('command','')
        cmd='python code/cone_eqw_cyclic_compact.py '+shlex.join(sys.argv[1:])
        rec=dict(id=rid,domain='cone',dimension=3,degree=a.degree,points=len(X),family='equal_weights',quality='PI',origin='found',status='proposed',author='ChatGPT (AI-assisted)',method='Warm cyclic cone equal-mass orbit continuation and nearest-neighbour orbit deletion, with axial singleton heights refitted. '+src.get('method',''),reproduce=dict(script='code/cone_eqw_cyclic_compact.py',seed=old.get('seed') if old.get('seed') is not None else a.seed,command=chain+' && '+cmd if chain else cmd),nodes=X.tolist(),weights=W.tolist())
        write_rule(a.out/(rid+'.json'),rec)
        print('ACCEPT',rid,err,mono,margin,sep,flush=True)
        return True

    if a.degree>src['degree'] or a.add_orbits:
        q,err=fit(P,a.degree,k,min(stop-time.monotonic(),a.lift_seconds),ax,a.max_iterations,a.min_damping)
        if a.checkpoint:
            np.savez(a.checkpoint,p=q,ax=ax,err=err)
        print('lift',len(expand(q,k,ax)),err,flush=True)
        if err>1e-11 or not save(q,err):
            return
        P=q
    batch=a.batch
    while time.monotonic()<stop:
        X=expand(P,k,ax)
        m=len(P)-ax
        sep=cKDTree(X).query(X[:m],k=2)[0][:,1]
        good=False
        for order in (np.argsort(sep),rng.permutation(m),np.argsort(np.linalg.norm(P[:m,:2],axis=1))):
            if time.monotonic()>=stop:
                break
            q,err=fit(np.delete(P,order[:batch],axis=0),a.degree,k,min(stop-time.monotonic(),a.fit_seconds),ax,a.max_iterations,a.min_damping)
            print('attempt',len(expand(q,k,ax)),'batch',batch,'norm',err,flush=True)
            if err<1e-11 and save(q,err):
                P=q
                good=True
                break
        if not good:
            if batch==1:
                break
            batch=max(1,batch//2)


if __name__=='__main__':
    main()
