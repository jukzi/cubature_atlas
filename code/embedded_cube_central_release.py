"""Release an embedded Oh cube rule to inversion pairs and remove high-only pairs."""
import sys,time,argparse,shlex
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from embedded_cube_central import basis
from rule_io import load_rule,write_rule
import embedded_search as es

def reps(rule):
    x=np.array(rule['nodes']);w=np.array(rule['weights'])/8
    low=dict(rule['embedding']['weights']);low={i:v/8 for i,v in low.items()}
    d=cdist(x,-x);j=d.argmin(axis=1)
    ids=[i for i in range(len(x)) if i<j[i]]
    ids.sort(key=lambda i:i not in low)
    p=x[ids];a=w[ids]*2;b=np.array([low[i]*2 for i in ids if i in low])
    c=np.argmin(np.linalg.norm(x,axis=1));return p,a,b,w[c],low[c]

def fit(q,p,w,v,c,d,end):
    n,k=len(w),len(v);s=3*n;h=n+1;l=k+1
    z=np.r_[p.ravel(),np.r_[w,c]*h,np.r_[v,d]*l]
    lo=np.r_[np.full(s,-.999999),np.full(h+l,1e-6)];hi=np.r_[np.full(s,.999999),np.full(h+l,np.inf)]
    def f(z,jac=False):
        x=z[:s].reshape(n,3);xx=np.vstack((x,np.zeros(3)));yy=np.vstack((x[:k],np.zeros(3)))
        W=z[s:s+h]/h;V=z[s+h:]/l
        B,dB=basis(q,xx);C,dC=basis(q-2,yy);m=len(B)
        r=np.r_[B@W,C@V];r[[0,m]]-=1
        if not jac:return r
        J=np.zeros((len(r),len(z)));J[:m,:s]=(dB[:,:n]*W[None,:n,None]).reshape(m,s);J[:m,s:s+h]=B/h
        J[m:,:3*k]=(dC[:,:k]*V[None,:k,None]).reshape(len(C),3*k);J[m:,s+h:]=C/l
        return r,J
    b=(np.inf,z.copy());lam=1e-6
    while time.monotonic()<end:
        r,J=f(z,True);e=np.max(abs(r))
        if e<b[0]:b=(e,z.copy())
        if e<3e-14:break
        scale=1/np.maximum(np.linalg.norm(J,axis=0),.1);grad=J.T@r
        scale[((z<=lo+1e-9)&(grad>0))|((z>=hi-1e-9)&(grad<0))]=0
        A=J*scale;Gram=A@A.T;success=False
        for trial in range(5):
            G=Gram.copy();G.flat[::len(r)+1]+=lam
            dz=-(A.T@solve(G,r,assume_a='pos'))*scale
            f0=r@r
            for t in (1,.5,.25,.125):
                zz=np.clip(z+t*dz,lo,hi);rr=f(zz)
                if rr@rr<f0:
                    z=zz;success=True;lam=max(1e-13,lam*.3);break
            if success:break
            lam*=10
        if not success:break
    e,z=b;print(f'K{2*k+1}/H{2*n+1} {e:.6g}',flush=True)
    if e>1e-11:return None
    W=z[s:s+h]/h;V=z[s+h:]/l;return z[:s].reshape(n,3),W[:-1],V[:-1],W[-1],V[-1]
def main():
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);a.add_argument('--seconds',type=int,required=True);a.add_argument('--from-rule',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args();r=load_rule(v.from_rule);q=r['degree'];end=time.monotonic()+v.seconds
    start=reps(r);v.out.mkdir(exist_ok=True,parents=True)
    best=start
    while time.monotonic()<end:
        p,w,b,c,d=best;k=len(b)
        rank=np.argsort(w[k:])+k
        for i in rank:
            p1=np.delete(p,i,axis=0);w1=np.delete(w,i);j=np.argmin(np.minimum(np.linalg.norm(p1-p[i],axis=1),np.linalg.norm(p1+p[i],axis=1)));w1[j]+=w[i]
            b1=fit(q,p1,w1,b,c,d,min(end,time.monotonic()+12))
            if b1 is not None:
                best=b1;p,w,b,c,d=best;x=np.stack((p,-p),axis=1).reshape(-1,3)
                x=np.insert(x,2*k,np.zeros(3),axis=0);wh=np.insert(np.repeat(w*4,2),2*k,c*8);wl=np.r_[np.repeat(b*4,2),d*8]
                rr=es.pair_result(x,wh,wl,len(wl))
                if es.valid_pair('cube',q,*rr):
                    rec=es.candidate_record('cube',q,rr,(v.from_rule,r),'python code/embedded_cube_central_release.py '+shlex.join(sys.argv[1:]),v.seed);rec['reproduce']['script']='code/embedded_cube_central_release.py';rec['method']='Release octahedral orbits to inversion pairs, dual Newton high-only deletion. '+rec['method'];write_rule(v.out/(rec['id']+'.json'),rec);print('FOUND',rec['id'],flush=True)
                break
            if time.monotonic()>=end:return
        else:return
if __name__=='__main__':main()
