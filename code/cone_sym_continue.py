"""Make a fully symmetric cone rule from a higher-degree rotational rule."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import eval_jacobi
from scipy.spatial import cKDTree
import math,sys,time,argparse,shlex
from pathlib import Path
import rotsolve as r
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule
from rule_io import load_rule,dumps_rule

class Basis:
    def __init__(self,n,k):
        self.n=n
        self.modes=np.array([(m,j,l,m+2*j) for m in range(0,n+1,k) for j in range((n-m)//2+1) for l in range(n-m-2*j+1)])
        self.E=len(self.modes)
    def __call__(self,r,z,th,with_derivatives):
        m,j,k,d=self.modes.T[:,:,None]
        # r is physical radius; a = r/z for the collapsed-coordinate cone basis.
        zsafe=np.maximum(z,1e-100); a=r/zsafe
        arg=2*a*a-1; q=2*z-1
        Rj=eval_jacobi(j,0,m,arg); R=a**m*Rj
        Hk=eval_jacobi(k,0,2*d+2,q)
        H=z**d*Hk
        ca=np.cos(m*th)
        norm=np.sqrt((d+1)*np.where(m>0,2,1)*(2*k+2*d+3)/3)
        V=norm*R*ca*H
        if not with_derivatives:return V,None,None,None
        da=m*a**np.maximum(m-1,0)*Rj+2*a**(m+1)*(j+m+1)*(j>0)*eval_jacobi(np.maximum(j-1,0),1,m+1,arg)
        dz=d*z**np.maximum(d-1,0)*Hk+z**d*(k+2*d+3)*(k>0)*eval_jacobi(np.maximum(k-1,0),1,2*d+3,q)
        Rda=norm*da*ca*H/zsafe
        Z=norm*R*ca*dz-a*Rda
        T=-norm*R*H*m*np.sin(m*th)
        return V,Rda,Z,T


def main():
    p=argparse.ArgumentParser();p.add_argument('--degree',type=int);p.add_argument('--from-rule');p.add_argument('--seed',type=int,default=20261230);p.add_argument('--seconds',type=int,default=100);p.add_argument('--out');p.add_argument('--target',type=int,default=160);p.add_argument('--k',type=int,choices=(2,4),default=4);p.add_argument('--bound',type=float,default=2e-6);p.add_argument('--demote-first',action='store_true');a=p.parse_args()
    src=load_rule(a.from_rule); rng=np.random.default_rng(a.seed); deadline=time.monotonic()+a.seconds
    X,W=np.asarray(src['nodes']),np.asarray(src['weights'])/(math.pi/3); groups={}
    for (x,y,z),w in zip(X,W):
        rad=math.hypot(x,y); th=math.atan2(abs(y),abs(x));th=min(th,math.pi/2-th) if a.k==4 else th
        if rad<1e-10:th=0
        key=tuple(np.round([rad,z,th],8));groups.setdefault(key,[]).append((rad,z,th,w))
    orig=[]
    for v in groups.values():
        rad,z,th,w=np.mean(v,axis=0);m=w*len(v);orig.append([rad,z,th,m])
    k=a.k; angle=math.pi/k; B=Basis(a.degree,k)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    print('folded',len(orig),'equations',B.E,flush=True)
    def fit(P,types,tlim):
        O=len(P);S=r.Structure('cone',k,True,False,[(t,types.count(t)) for t in ('gen','ringA','ringB','axis')])
        ids=np.argsort(np.array([('gen','ringA','ringB','axis').index(t) for t in types]),kind='stable')
        P=P[ids]
        # a = radial fraction, z = physical height, th = angle, m = orbit total mass.
        A=P[:,0]/P[:,1]; z=P[:,1];th=P[:,2];M=P[:,3]
        ir,iz,it=S.ir,S.iz,S.it
        nr,nz,nt=map(len,(ir,iz,it)); ns=nr+nz+nt
        x0=np.r_[A[ir],z[iz],th[it],M]
        lo=np.r_[np.full(nr,a0.bound),np.full(nz,a0.bound),np.full(nt,2e-6),np.full(O,1e-9)]
        hi=np.r_[np.full(nr,1-a0.bound),np.full(nz,1-a0.bound),np.full(nt,angle-2e-6),np.ones(O)]
        target=np.zeros(B.E);target[0]=1
        def decode(q):
            a=np.zeros(O);z=np.zeros(O);th=np.zeros(O);a[ir]=q[:nr];z[iz]=q[nr:nr+nz];th[it]=q[nr+nz:ns]
            th[np.asarray([t=='ringB' for t in S.orbits])]=angle
            return a,z,th,q[ns:]
        class Budget(Exception):pass
        def ev(q,jac=False):
            if time.monotonic()>tlim:raise Budget
            a,z,th,m=decode(q);V,R,Z,T=B(a*z,z,th,jac)
            if jac:return np.hstack((R[:,ir]*z[ir]*m[ir],(Z[:,iz]+R[:,iz]*a[iz])*m[iz],T[:,it]*m[it],V))
            return V@m-target
        try: q=least_squares(ev,np.clip(x0,lo+1e-10,hi-1e-10),jac=lambda q:ev(q,True),bounds=(lo,hi),x_scale='jac',gtol=1e-14,xtol=1e-14,ftol=1e-14,max_nfev=500)
        except Budget:return None
        nr0=float(np.max(abs(q.fun)));print('fit',S.N,nr0,q.nfev,flush=True)
        if nr0>1e-12:return None
        a,z,th,m=decode(q.x);U=np.r_[np.arcsin(a[ir]),np.arcsin(np.sqrt(z[iz])),th[it],np.sqrt(m/S.size)]
        X,idx=S.nodes(U); X=np.asarray(X);W=(m/S.size)[idx]*math.pi/3
        ok,mono,margin=verify('cone',a0.degree,X,W)
        d=dict(family='minimal_fully_symmetric',domain='cone',dimension=3,degree=a0.degree,points=S.N,quality='PI',origin='found',status='numerical',author='ChatGPT (AI-assisted)',method=f'D{k} degree continuation of {src["id"]} followed by mass-preserving orbit splitting and weighted centroid merging and bounded orthonormal collapsed Jacobi refit. '+src.get('method',''),reproduce=dict(script='code/cone_sym_continue.py',seed=src.get('reproduce',{}).get('seed',a0.seed),command=src.get('reproduce',{}).get('command','')+' && python code/cone_sym_continue.py '+shlex.join(sys.argv[1:])),nodes=X.tolist(),weights=W.tolist(),residual_reported=mono)
        if not (ok and margin>1e-7 and min(W)>1e-9 and best_symmetric_rule(d)):print('reject',S.N,mono,margin,min(W),flush=True);return None
        rid=f'CA-K3-{a0.degree:02d}-{S.N}-PI-MSYM';d['id']=rid
        (out/(rid+'.json')).write_text(dumps_rule(d));print('accepted',rid,'invariant',nr0,'monomial',mono,'margin',margin,'minw',min(W),'layout',S.counts,flush=True)
        return np.c_[a*z,z,th,m], S.orbits
    a0=a
    # Merge closest representative centroids in the reflected quarter-octant.
    def merge(P,types,i,j):
        M=P[i,3]+P[j,3];u=P[i,:3]*P[i,3]/M+P[j,:3]*P[j,3]/M
        Q=np.delete(P,j,axis=0);Q[i-int(j<i)]=np.r_[u,M];tts=types.copy();tts.pop(j);return Q,tts
    for attempt in range(10):
        if time.monotonic()>deadline:break
        P=np.array(orig);types=['axis' if row[0]<1e-9 else 'ringA' if row[2]<1e-8 else 'ringB' if abs(row[2]-angle)<1e-8 else 'gen' for row in P]
        size=lambda t:1 if t=='axis' else 2*k if t=='gen' else k
        if a.demote_first:
            options=[]
            for i,t in enumerate(types):
                R,z,th,m=P[i]
                if t=='gen':options.append((R*min(th,angle-th),i,'ringA' if th<angle/2 else 'ringB'))
                elif t in ('ringA','ringB'):options.append((R,i,'axis'))
            _,i,t=sorted(options)[attempt%min(8,len(options))]
            types[i]=t
            P[i,2]=0 if t!='ringB' else angle
            if t=='axis':P[i,0]=0
        # Split D4 orbit masses at nearby interior representatives.
        while sum(map(size,types))<a.target:
            options=[i for i,t in enumerate(types) if sum(map(size,types))+size(t)<=a.target]
            if not options:break
            score=np.asarray([P[i,3] for i in options]);score/=sum(score)
            i=rng.choice(options,p=score);t=types[i]
            v=P[i].copy();v[3]/=2
            R,z,th,m=v
            step=rng.uniform(-.06,.06,3)
            if t=='axis':step[0]=0
            if t!='gen':step[2]=0
            V1=v.copy();V2=v.copy()
            for row,sgn in ((V1,1),(V2,-1)):
                row[1]=np.clip(z+sgn*step[1],.005,.995)
                row[0]=0 if t=='axis' else np.clip(R+sgn*step[0],.001,row[1]*.995)
                if t=='gen':row[2]=np.clip(th+sgn*step[2],.001,angle-.001)
            P[i]=V1;P=np.vstack((P,V2));types.append(t)
        while sum(map(size,types))>a.target:
            options=[]
            for i,t in enumerate(types):
                for j in range(i):
                    if types[j]!=t:continue
                    dist=(P[i,0]-P[j,0])**2+(P[i,1]-P[j,1])**2+(.5*(P[i,2]-P[j,2]))**2
                    cost=dist*P[i,3]*P[j,3]/(P[i,3]+P[j,3])*(.75+.5*rng.random())
                    options.append((cost,i,j))
            if not options:break
            _,i,j=min(options);P,types=merge(P,types,i,j)
        f=fit(P,types,min(deadline,time.monotonic()+30))
        if f:
            P,types=f
            while time.monotonic()<deadline:
                found=False
                for i in np.argsort(P[:,3])[:12]:
                    if time.monotonic()>deadline:break
                    Q=np.delete(P,i,axis=0);tt=types.copy();tt.pop(i);Q[:,3]/=sum(Q[:,3])
                    print('reduce',sum(map(size,types)),'->',sum(map(size,tt)),flush=True)
                    f2=fit(Q,tt,min(deadline,time.monotonic()+10))
                    if f2:P,types=f2;found=True;break
                if not found:
                    options=[]
                    for i,t in enumerate(types):
                        R,z,th,m=P[i]
                        if t=='gen':options.append((R*min(th,angle-th),i,'ringA' if th<angle/2 else 'ringB'))
                        elif t in ('ringA','ringB'):options.append((R,i,'axis'))
                    for _,i,t in sorted(options)[:8]:
                        if time.monotonic()>deadline:break
                        Q=P.copy();tt=types.copy();tt[i]=t
                        Q[i,2]=0 if t!='ringB' else angle
                        if t=='axis':Q[i,0]=0
                        print('demote',sum(map(size,types)),'->',sum(map(size,tt)),flush=True)
                        f2=fit(Q,tt,min(deadline,time.monotonic()+12))
                        if f2:P,types=f2;found=True;break
                if not found:break
            return
if __name__=='__main__':main()
