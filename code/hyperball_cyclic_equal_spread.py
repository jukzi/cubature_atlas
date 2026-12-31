"""Continue normalized radial theoretical weights to equal weights on cyclic 4-ball orbits."""
import argparse
import time
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from hyperball_cyclic_equal import basis, polys
from rule_io import load_rule, write_rule
import build_atlas as atlas

def search(args):
    src=load_rule(args.source)
    q,g,f=args.degree,args.group,args.frequency
    e,im,tar,A=basis(q,g,f)
    X=np.asarray(src["nodes"])
    x=X[::g].copy()
    if len(X)%g:
        raise ValueError("Expected complete consecutive cyclic orbits")
    rng=np.random.default_rng(args.seed)
    end=time.monotonic()+args.seconds
    def unpack(z):
        z=z.reshape(-1,4)
        R=np.sqrt(1+(z*z).sum(1))
        return z/R[:,None],R
    def fun(z,alpha,jac=False):
        z=z.reshape(-1,4)
        x,R=unpack(z)
        rho=R**(-alpha)
        w=rho/rho.sum()
        v,j=polys(x,e,im)
        b=v@w
        residual=A@(b-tar)
        if not jac:
            return residual
        J=(j-(j*x[None]).sum(2,keepdims=True)*x[None])/R[None,:,None]
        J*=w[None,:,None]
        J-=alpha*((v-b[:,None])*w[None])[:,:,None]*(z/R[:,None]**2)[None]
        return residual,A@J.reshape(len(e),-1)
    def fit(x,alpha,seconds):
        z=(x/np.sqrt(1-(x*x).sum(1))[:,None]).ravel()
        stop=min(end,time.monotonic()+seconds)
        damp=1e-5
        for _ in range(220):
            if time.monotonic()>stop:
                break
            r,J=fun(z,alpha,True)
            err=np.linalg.norm(r)
            if err<args.fit_tolerance:
                break
            G=J@J.T
            s=np.diag(G).max()
            for h in range(10):
                dz=J.T@cho_solve(cho_factor(G+np.eye(len(G))*s*damp),r)
                u=z-dz*min(1,1/max(1,np.linalg.norm(dz.reshape(-1,4),axis=1).max()))
                if np.linalg.norm(fun(u,alpha))<err:
                    z=u
                    damp=max(1e-14,damp*.3)
                    break
                damp*=5
            else:
                break
        return unpack(z)[0],np.linalg.norm(fun(z,alpha))
    def spread(x):
        ang=2*np.pi*np.arange(g)/g
        R=np.zeros((g,4,4))
        for k,a in enumerate(ang):
            for i,b in enumerate((a,f*a)):
                c,s=np.cos(b),np.sin(b)
                R[k,2*i:2*i+2,2*i:2*i+2]=[[c,-s],[s,c]]
        nr=len(x)
        x=x.copy()
        for iteration in range(7):
            if time.monotonic()>end:
                break
            pts=np.einsum("kij,mj->mki",R,x).reshape(-1,4)
            tree=cKDTree(pts)
            d,j=tree.query(x,k=2)
            step=np.zeros_like(x)
            pairs=set()
            for a in range(nr):
                for b in tree.query_ball_point(x[a],args.separation):
                    m,k=divmod(b,g)
                    if a==m and k==0:
                        continue
                    if a>m:
                        key=(m,a,(-k)%g)
                    elif a==m:
                        key=(a,m,min(k,(-k)%g))
                    else:
                        key=(a,m,k)
                    if key in pairs:
                        continue
                    pairs.add(key)
                    delta=x[a]-R[k]@x[m]
                    length=np.linalg.norm(delta)
                    if length<1.e-10:
                        delta=rng.normal(size=4)
                        length=np.linalg.norm(delta)
                    direction=.65*args.separation*delta/length
                    step[a]+=direction
                    step[m]-=R[k].T@direction
            if not pairs:
                break
            y=x+step
            y/=np.maximum(1,np.linalg.norm(y,axis=1)/.995)[:,None]
            y,err=fit(y,0,10)
            yp=np.einsum("kij,mj->mki",R,y).reshape(-1,4)
            sep=cKDTree(yp).query(yp,k=2)[0][:,1].min()
            print("spread",iteration,sep,err,flush=True)
            if err<1e-10 and sep>d[:,1].min():
                x=y
        return x
    def save(x):
        ang=2*np.pi*np.arange(g)/g
        z=((x[:,0]+1j*x[:,1])[:,None]*np.exp(1j*ang)).ravel()
        w=((x[:,2]+1j*x[:,3])[:,None]*np.exp(1j*f*ang)).ravel()
        pts=np.c_[z.real,z.imag,w.real,w.imag]
        N=len(pts)
        weights=np.full(N,atlas.VOL["hyperball"]/N)
        raw=atlas.moment_residual("hyperball",q,pts,weights)
        sep=pdist(pts).min()
        print("candidate",N,raw,"separation",sep,flush=True)
        if raw>1e-13 or sep<1e-5 or atlas.margin("hyperball",pts)<1e-6:
            return False
        rid=f"CA-B4-{q:02d}-{N}-PI-EQW"
        script="code/hyperball_cyclic_equal_spread.py"
        previous=src["reproduce"]
        srcpath=f"rules/atlas/asym/theoretical_weights/hyperball/{args.source.name}"
        cmd=previous["command"]+" && "+f"python {script} --source {srcpath} --degree {q} --group {g} --frequency {f} --seed {args.seed} --seconds {args.seconds} --add-orbits {args.add_orbits} --steps {args.steps} --separation {args.separation} --fit-tolerance {args.fit_tolerance} --out results" + (" --recover-collapsed" if args.recover_collapsed else "")
        record=dict(id=rid,domain="hyperball",family="equal_weights",dimension=4,degree=q,points=N,quality="PI",origin="found",status="proposed",method="Warm cyclic invariant continuation from theoretical radial density to uniform masses, rotate-aware local pair spreading and orbit deletion; "+src["method"],reproduce=dict(script=script,seed=previous.get("seed",args.seed),command=cmd),nodes=pts.tolist(),weights=weights.tolist())
        write_rule(args.out/(rid+".json"),record)
        return True
    if args.add_orbits:
        from scipy.spatial import cKDTree
        d=cKDTree(x).query(x,k=2)[0][:,1]
        chosen=np.argsort(d)[-args.add_orbits:]
        other=x[chosen]+rng.normal(0,.06,(len(chosen),4))
        other/=np.maximum(1,np.linalg.norm(other,axis=1)/.97)[:,None]
        x=np.vstack([x,other])
    alpha=1.0
    step=1/args.steps
    x,err=fit(x,alpha,12)
    print("alpha",alpha,"norm",err,flush=True)
    if err>1e-8:
        return
    while alpha>1e-9 and time.monotonic()<end:
        target=max(0,alpha-step)
        y,err=fit(x,target,12)
        print("alpha",target,"norm",err,flush=True)
        if err>1e-8:
            step*=.5
            if step<.002:
                return
        else:
            x=y
            alpha=target
            step=min(1/args.steps,step*1.3)
    if alpha>1e-9:
        return
    x=spread(x)
    if not save(x) and not args.recover_collapsed:
        return
    while time.monotonic()<end:
        found=False
        candidates=list(rng.permutation(len(x))[:12])
        if args.recover_collapsed:
            from scipy.spatial import cKDTree
            ang=2*np.pi*np.arange(g)/g
            z=((x[:,0]+1j*x[:,1])[:,None]*np.exp(1j*ang)).ravel()
            w=((x[:,2]+1j*x[:,3])[:,None]*np.exp(1j*f*ang)).ravel()
            pts=np.c_[z.real,z.imag,w.real,w.imag]
            dist,idx=cKDTree(pts).query(pts,k=2)
            closest=np.argsort(dist[:,1])[:2*g]
            removals=[int(v//g) for v in closest]+[int(idx[v,1]//g) for v in closest]
            candidates=list(dict.fromkeys(removals+candidates))[:12]
        for i in candidates:
            y,err=fit(np.delete(x,i,0),0,8)
            print("delete",len(y)*g,err,flush=True)
            if err<1e-10:
                y=spread(y)
            if err<1e-10 and save(y):
                x=y
                found=True
                break
            if time.monotonic()>end:
                break
        if not found:
            return

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--separation",type=float,default=.02)
    p.add_argument("--fit-tolerance",type=float,default=2e-13,
                   help="Local iteration stop; downstream stock moment, separation and family acceptance remain unchanged.")
    p.add_argument("--recover-collapsed",action="store_true",help="Allow orbit deletion from a moment-exact, geometrically clustered start without writing it.")
    for k,v in [("degree",12),("group",11),("frequency",3),("seed",943),("seconds",120),("add-orbits",0),("steps",10)]:
        p.add_argument("--"+k,type=int,default=v)
    args=p.parse_args()
    if not 0 < args.fit_tolerance <= 1e-10:
        p.error("--fit-tolerance must be in (0, 1e-10]")
    args.out.mkdir(exist_ok=True,parents=True)
    search(args)
