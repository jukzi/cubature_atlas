"""Cone Dk direct Jacobi basis search with axial and vertical reflection orbits."""
import math, time, itertools, argparse, shlex, sys
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
from scipy.special import eval_jacobi
from scipy.spatial import cKDTree
import rotsolve as r
from round_volume_warm import verify
from rule_io import dumps_rule
from atlas_symmetry import best_symmetric_rule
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
    p=argparse.ArgumentParser();p.add_argument('--degree',type=int,required=True);p.add_argument('--seed',type=int,default=20261230);p.add_argument('--seconds',type=int,default=150);p.add_argument('--out',required=True);a=p.parse_args()
    rng=np.random.default_rng(a.seed); deadline=time.monotonic()+a.seconds
    n=a.degree
    b={k:Basis(n,k) for k in (2,4,6,8,10,12,14)}
    for k,basis in b.items():print(k,basis.E,flush=True)
    records=[]
    # Prioritize near economical but solve overdetermined moment structures by starting a little larger.
    for k,basis in b.items():
        for ca,cb,cz in itertools.product(range(1,11),range(1,11),range(0,8)):
            for cg in range(0,60):
                U=4*cg+3*(ca+cb)+2*cz
                N=2*k*cg+k*(ca+cb)+cz
                if U < basis.E+3 or U>basis.E+24 or N>175 or N<100:continue
                if k*2<=n and cg==0:continue
                # Balanced reflection-axis orbits, useful axis centers; prefer moderate overdetermination.
                score=abs(N-144)*0.8+abs(U-basis.E-9)*0.8+abs(ca-cb)*0.6
                if k==2:score+=3
                if k>6:score+=5
                records.append((score+rng.random()*4,k,cg,ca,cb,cz))
    records.sort()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    best=None
    def save(s,u,w,res):
        X,idx=s.nodes(u);X=np.asarray(X);W=w[idx]*math.pi/3
        ok,mono,margin=verify('cone',n,X,W)
        sep=float(cKDTree(X).query(X,k=2)[0][:,1].min())
        d=dict(family='minimal_fully_symmetric',domain='cone',dimension=3,degree=n,points=s.N,quality='PI',origin='found',status='numerical',author='ChatGPT (AI-assisted)',method=f'D{s.k} reflection and axial rotation orbit search with stable direct collapsed Zernike-Jacobi moments and analytic Jacobian. Orbits {s.counts}.',reproduce=dict(script='code/cone_sym_gap.py',seed=a.seed,command='python code/cone_sym_gap.py '+shlex.join(sys.argv[1:])),nodes=X.tolist(),weights=W.tolist(),residual_reported=mono)
        if not (ok and margin>1e-7 and sep>1e-6 and min(W)>1e-9 and best_symmetric_rule(d)):print('reject',s.N,mono,margin,sep,min(W),flush=True);return False
        rid=f'CA-K3-{n:02d}-{s.N}-PI-MSYM';d['id']=rid
        (out/(rid+'.json')).write_text(dumps_rule(d));print('accepted',rid,'invariant',res,'monomial',mono,'margin',margin,'sep',sep,'minw',min(W),'layout',s.counts,flush=True);return True
    for i,(_,k,cg,ca,cb,cz) in enumerate(records):
        if time.monotonic()>deadline:break
        s=r.Structure('cone',k,True,False,[('gen',cg),('ringA',ca),('ringB',cb),('axis',cz)])
        basis=b[k]
        print('try',i,k,s.N,s.counts,basis.E,flush=True)
        sol=r.solve(s,basis,False,min(5,deadline-time.monotonic()))
        if sol and save(s,*sol):
            best=(s,sol[0],basis)
            break
    if best:
        s,u,basis=best
        while time.monotonic()<deadline:
            Q=r.split(s,u,False)
            R,Z,T,_=s.geometry(u)
            xy=np.c_[R*np.cos(T),R*np.sin(T),Z]
            near=cKDTree(xy).query(xy,k=2)[0][:,1]
            cand=list(np.argsort(s.size*Q[:,3]**2)[:10])+list(np.argsort(near)[:8])
            found=False
            for i in dict.fromkeys(cand):
                if time.monotonic()>deadline:break
                cnt=[(t,c-int(t==s.orbits[i])) for t,c in s.counts]
                ns=r.Structure('cone',s.k,True,False,cnt)
                q=np.delete(Q,i,axis=0)
                q[:,3]/=math.sqrt(float(ns.size@q[:,3]**2))
                warm=np.r_[q[ns.ir,0],q[ns.iz,1],q[ns.it,2],q[:,3]]
                print('reduce',s.N,'->',ns.N,'drop',i,flush=True)
                sol=r.solve(ns,basis,False,min(5,deadline-time.monotonic()),warm)
                if sol and save(ns,*sol):s,u=ns,sol[0];found=True;break
            if not found:break
if __name__=='__main__':main()
