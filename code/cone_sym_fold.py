"""Make a fully symmetric cone rule from a higher-degree rotational rule."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import math,sys,time,argparse,shlex
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from cone_sym_gap import Basis
import rotsolve as r
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule
from rule_io import load_rule,dumps_rule

def main():
    p=argparse.ArgumentParser();p.add_argument('--degree',type=int);p.add_argument('--from-rule');p.add_argument('--seed',type=int,default=20261230);p.add_argument('--seconds',type=int,default=100);p.add_argument('--out');p.add_argument('--target',type=int,default=160);a=p.parse_args()
    src=load_rule(a.from_rule); rng=np.random.default_rng(a.seed); deadline=time.monotonic()+a.seconds
    X,W=np.asarray(src['nodes']),np.asarray(src['weights'])/(math.pi/3); groups={}
    for (x,y,z),w in zip(X,W):
        rad=math.hypot(x,y); th=math.atan2(abs(y),abs(x));th=min(th,math.pi/2-th)
        if rad<1e-10:th=0
        key=tuple(np.round([rad,z,th],8));groups.setdefault(key,[]).append((rad,z,th,w))
    orig=[]
    for v in groups.values():
        rad,z,th,w=np.mean(v,axis=0);m=w*len(v);orig.append([rad,z,th,m])
    B=Basis(a.degree,4)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    print('folded',len(orig),'equations',B.E,flush=True)
    def fit(P,types,tlim):
        O=len(P);S=r.Structure('cone',4,True,False,[(t,types.count(t)) for t in ('gen','ringA','ringB','axis')])
        ids=np.argsort(np.array([('gen','ringA','ringB','axis').index(t) for t in types]),kind='stable')
        P=P[ids]
        # a = radial fraction, z = physical height, th = angle, m = orbit total mass.
        A=P[:,0]/P[:,1]; z=P[:,1];th=P[:,2];M=P[:,3]
        ir,iz,it=S.ir,S.iz,S.it
        nr,nz,nt=map(len,(ir,iz,it)); ns=nr+nz+nt
        x0=np.r_[A[ir],z[iz],th[it],M]
        lo=np.r_[np.full(nr,2e-6),np.full(nz,2e-6),np.full(nt,2e-6),np.full(O,1e-9)]
        hi=np.r_[np.full(nr,1-2e-6),np.full(nz,1-2e-6),np.full(nt,math.pi/4-2e-6),np.ones(O)]
        target=np.zeros(B.E);target[0]=1
        def decode(q):
            a=np.zeros(O);z=np.zeros(O);th=np.zeros(O);a[ir]=q[:nr];z[iz]=q[nr:nr+nz];th[it]=q[nr+nz:ns]
            th[np.asarray([t=='ringB' for t in S.orbits])]=math.pi/4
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
        d=dict(family='minimal_fully_symmetric',domain='cone',dimension=3,degree=a0.degree,points=S.N,quality='PI',origin='found',status='numerical',author='ChatGPT (AI-assisted)',method=f'D4 reflection folding of {src["id"]} followed by weighted orbit centroid merging and bounded orthonormal collapsed Jacobi refit. '+src.get('method',''),reproduce=dict(script='code/cone_sym_fold.py',seed=src.get('reproduce',{}).get('seed',a0.seed),command=src.get('reproduce',{}).get('command','')+' && python code/cone_sym_fold.py '+shlex.join(sys.argv[1:])),nodes=X.tolist(),weights=W.tolist(),residual_reported=mono)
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
        P=np.array(orig);types=['axis' if row[0]<1e-9 else 'ringA' if row[2]<1e-8 else 'ringB' if abs(row[2]-math.pi/4)<1e-8 else 'gen' for row in P]
        size=lambda t:1 if t=='axis' else 8 if t=='gen' else 4
        # Demote to special orbits nearest the corresponding symmetry boundaries.
        for demotion in range(12):
            options=[]
            for i,t in enumerate(types):
                if t=='gen':
                    R,z,th,m=P[i];options.append((m*min(R*th,R*(math.pi/4-th))**2,i,'ringA' if th<math.pi/8 else 'ringB'))
            if not options:break
            _,i,t=min(options);P[i,2]=0 if t=='ringA' else math.pi/4;types[i]=t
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
        f=fit(P,types,min(deadline,time.monotonic()+25))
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
                if not found:break
            return
if __name__=='__main__':main()
