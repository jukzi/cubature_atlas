"""Cone fixed equal-weight cubature from stratified and continued starts."""
import argparse, math, shlex, sys,time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
from numba import njit
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial import cKDTree
from scipy.stats import qmc
from round_volume_warm import modes,verify
from rule_io import load_rule,dumps_rule

@njit(cache=False)
def jacobi(n,a,b,t,P,D):
    P[0]=1.
    D[0]=0.
    if n==0:return
    P[1]=.5*(a-b+(a+b+2)*t)
    D[1]=.5*(a+b+2)
    for k in range(2,n+1):
        c=2*k+a+b
        A=(c-1)*(c*(c-2)*t+a*a-b*b)
        B=2*(k+a-1)*(k+b-1)*c
        Q=2*k*(k+a+b)*(c-2)
        P[k]=(A*P[k-1]-B*P[k-2])/Q
        D[k]=((c-1)*c*(c-2)*P[k-1]+A*D[k-1]-B*D[k-2])/Q

@njit(cache=False)
def evaluate(p,n,mode,want_jac):
    N=len(p);E=len(mode)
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
            R[e]+=f*radial*height/N
            if want_jac:
                dcp=m*cp[max(m-1,0)]
                dx=dcp.imag if s else dcp.real
                dy=dcp.real if s else -dcp.imag
                J[e,3*i]=f*(dx*P[m,j]+4*x*D[m,j]*angular)*height/N
                J[e,3*i+1]=f*(dy*P[m,j]+4*y*D[m,j]*angular)*height/N
                J[e,3*i+2]=f*radial*(d*pw[max(d-1,0)]*H[d,k]+2*pw[d]*G[d,k])/N
    return R,J

def project(p,margin):
    p[:,2]=np.clip(p[:,2],margin,1-margin)
    cap=1-margin/p[:,2]
    rr=np.linalg.norm(p[:,:2],axis=1)
    p[:,:2]*=np.minimum(1,cap/np.maximum(rr,1e-300))[:,None]
    return p

def fit(p,degree,seconds,margin=3e-6):
    mode=modes(degree,'none')[1:]
    p=project(p.copy(),margin);stop=time.monotonic()+seconds
    R,J=evaluate(p,degree,mode,True)
    err=np.linalg.norm(R);lam=.01
    history=[]
    for it in range(1000):
        if time.monotonic()>stop or err<1e-13:break
        H=J@J.T
        diag=max(np.mean(np.diag(H)),1e-12)
        for q in range(14):
            try:delta=J.T@cho_solve(cho_factor(H+lam*diag*np.eye(len(R))),R)
            except np.linalg.LinAlgError:lam*=5;continue
            u=project(p-delta.reshape(p.shape),margin)
            T,_=evaluate(u,degree,mode,False)
            et=np.linalg.norm(T)
            if et<err:
                p,R,err=u,T,et;lam=max(lam*.3,1e-11);break
            lam*=4
        else:break
        R,J=evaluate(p,degree,mode,True)
        history.append(err)
        if len(history)>130 and history[-1]>.8*history[-130] and err>1e-11:break
    return p,err,it

def physical(p):
    x=p.copy();x[:,:2]*=x[:,2:];return x

def collapsed(X):
    p=X.copy();p[:,:2]/=p[:,2:];return p

def start(N,rng,source=None):
    if source is not None:
        X,W=source
        P=collapsed(X)
        # Allocate equal-mass multiplicities by balanced rounding.
        target=N*W/W.sum()
        m=np.floor(target).astype(int)
        order=np.argsort(-(target-m+rng.uniform(0,.35,len(m))))
        m[order[:N-m.sum()]]+=1
        q=np.repeat(P,m,axis=0)
        q+=rng.normal(0,.025,q.shape)
        return project(q,3e-6)
    u=qmc.LatinHypercube(d=3,seed=rng).random(N)
    r=np.sqrt(u[:,0]);th=2*math.pi*u[:,1];z=np.cbrt(u[:,2])
    return np.c_[r*np.cos(th),r*np.sin(th),z]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--degree',type=int);p.add_argument('--counts',nargs='+',type=int)
    p.add_argument('--seed',type=int);p.add_argument('--seconds',type=int,default=150)
    p.add_argument('--source');p.add_argument('--weighted-source');p.add_argument('--out')
    a=p.parse_args(); rng=np.random.default_rng(a.seed);out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    src=load_rule(a.source) if a.source else None
    weighted=load_rule(a.weighted_source) if a.weighted_source else None
    sources=[(np.array(s['nodes']),np.array(s['weights'])) for s in (src,weighted) if s]
    mode=modes(a.degree,'none')[1:]
    # Compile before starting the bounded campaign.
    evaluate(start(2,rng),a.degree,mode,True)
    deadline=time.monotonic()+a.seconds
    def save(p,err,source):
        X=physical(p);W=np.full(len(p),math.pi/3/len(p))
        ok,mono,margin=verify('cone',a.degree,X,W)
        sep=float(cKDTree(X).query(X,k=2)[0][:,1].min())
        if not (ok and mono<1e-13 and sep>1e-5 and margin>1e-7):return False
        rid=f'CA-K3-{a.degree:02d}-{len(p)}-PI-EQW'
        chain=source.get('reproduce',{}).get('command','')+' && ' if source else ''
        d=dict(id=rid,family='equal_weights',domain='cone',dimension=3,degree=a.degree,points=len(p),quality='PI',origin='found',status='numerical',author='ChatGPT (AI-assisted)',method='Equal-weight cone collapsed-coordinate orthonormal Zernike-Jacobi damped Newton fit with positive physical margin, using stratified/continued starts and node deletion. '+(source.get('method','') if source else ''),reproduce=dict(script='code/cone_eqw_gap.py',seed=source.get('reproduce',{}).get('seed',a.seed) if source else a.seed,command=chain+'python code/cone_eqw_gap.py '+shlex.join(sys.argv[1:])),nodes=X.tolist(),weights=W.tolist(),residual_reported=mono)
        (out/(rid+'.json')).write_text(dumps_rule(d));print('accepted',rid,err,mono,margin,sep,flush=True)
        return True
    best=None
    for N in a.counts:
        for i,so in enumerate(sources+[None]):
            if time.monotonic()>deadline:break
            q=start(N,rng,so)
            q,err,it=fit(q,a.degree,min(20,deadline-time.monotonic()))
            print('fit',N,'start',i,'residual',err,'iterations',it,flush=True)
            if err<1e-11 and save(q,err,[src,weighted,None][i]):
                best=q;break
        if best is not None:break
    if best is None:return
    while time.monotonic()<deadline:
        found=False
        X=physical(best);nbr=cKDTree(X).query(X,k=2)[0][:,1]
        for i in list(np.argsort(nbr)[:8])+list(rng.choice(len(best),6,replace=False)):
            if time.monotonic()>deadline:break
            p=np.delete(best,i,axis=0)
            q,err,it=fit(p,a.degree,min(8,deadline-time.monotonic()))
            print('delete',len(best),'->',len(q),'index',i,'residual',err,'iterations',it,flush=True)
            if err<1e-11 and save(q,err,src):
                best=q;found=True;break
        if not found:break

if __name__=='__main__':main()
