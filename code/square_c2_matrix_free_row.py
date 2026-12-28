"""Matrix-free high-degree square cubature reduction with exact antipodal symmetry.

Legendre moments and Jacobian actions use separable matrix multiplications.
No dense moment-by-parameter Jacobian or normal matrix is allocated.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, lsqr
from scipy.spatial import cKDTree
import square_c4_freeweights as base


def central_representatives(raw):
    a=np.asarray(raw["nodes"],dtype=float)
    xy,w=a[:,:2],a[:,2]
    dist,pair=cKDTree(xy).query(-xy)
    if np.max(dist)>1e-10 or np.max(abs(w-w[pair]))>1e-12:
        raise ValueError("requires exact antipodal pairs")
    if np.any(pair==np.arange(len(pair))) or np.any(pair[pair]!=np.arange(len(pair))):
        raise ValueError("requires distinct 2-point orbits")
    idx=np.where(np.arange(len(pair))<pair)[0]
    return (xy[idx]-xy[pair[idx]])/2,(w[idx]+w[pair[idx]])/2


class System:
    def __init__(self,degree,metric="column"):
        self.degree=degree
        self.metric=metric
        I,J=np.indices((degree+1,degree+1))
        self.mask=((I+J)%2==0)&(I+J<=degree)
        self.masks=[self.mask[k::2,k::2] for k in (0,1)]
        self.counts=[int(m.sum()) for m in self.masks]
        self.nrow=sum(self.counts)
        self.target=np.zeros(self.nrow)
        self.target[0]=2.
    def tables(self,p,deriv):
        n=len(p)//3
        t1,t2=p[:n],p[n:2*n]
        w=np.exp(p[2*n:])
        P,D=base.tables(np.cos(t1),self.degree)
        Q,E=base.tables(np.cos(t2),self.degree)
        return P,Q,D*(-np.sin(t1)),E*(-np.sin(t2)),w
    def residual(self,p):
        n=len(p)//3
        P,_=base.tables(np.cos(p[:n]),self.degree)
        Q,_=base.tables(np.cos(p[n:2*n]),self.degree)
        w=np.exp(p[2*n:])
        return self.moment(P,Q,w)-self.target
    def moment(self,P,Q,w):
        return np.concatenate([(2*(P[k::2]*w)@Q[k::2].T)[self.masks[k]] for k in (0,1)])
    def colnorm(self,P,Q,w):
        d=self.degree
        Q2=Q*Q
        cumulative=Q2.copy()
        for k in range(2,d+1):
            cumulative[k]+=cumulative[k-2]
        max_j=d-np.arange(d+1)
        max_j-=((max_j-np.arange(d+1))%2)
        sums=cumulative[np.maximum(max_j,0)].copy()
        sums[max_j<0]=0
        return 2*w*np.sqrt(np.maximum(np.sum((P*P)*sums,axis=0),1e-300))
    def linearize(self,p):
        P,Q,D,E,w=self.tables(p,True)
        n=len(w)
        r=self.moment(P,Q,w)-self.target
        cn=np.concatenate([self.colnorm(D,Q,w),self.colnorm(P,E,w),self.colnorm(P,Q,w)])
        # Scale for minimum-norm damped updates, with a small floor.
        floors=np.repeat(np.max(cn.reshape(3,n),axis=1)*1e-3,n)
        inv=1/np.maximum(cn,floors)
        if self.metric=="mass":
            base_metric=1/np.sqrt(w)
            inv=np.concatenate([base_metric/self.degree,base_metric/self.degree,base_metric])
        a,b,c=np.split(2*np.tile(w,3)*inv,3)
        def mv(z):
            u,v,t=np.split(z,3)
            return np.concatenate([((D[k::2]*(a*u)+P[k::2]*(c*t))@Q[k::2].T+(P[k::2]*(b*v))@E[k::2].T)[self.masks[k]] for k in (0,1)])
        def rmv(y):
            out=np.zeros((3,n))
            for k,yy in enumerate(np.split(y,[self.counts[0]])):
                Y=np.zeros(self.masks[k].shape)
                Y[self.masks[k]]=yy
                H=Y@Q[k::2]
                K=Y.T@P[k::2]
                out[0]+=a*np.sum(D[k::2]*H,axis=0)
                out[1]+=b*np.sum(E[k::2]*K,axis=0)
                out[2]+=c*np.sum(P[k::2]*H,axis=0)
            return out.ravel()
        diag=np.concatenate([((D[k::2]**2*(a*a)+P[k::2]**2*(c*c))@(Q[k::2]**2).T+(P[k::2]**2*(b*b))@(E[k::2]**2).T)[self.masks[k]] for k in (0,1)])
        return r,inv,mv,rmv,diag


def fixmass(p):
    p=p.copy()
    p[2*len(p)//3:]+=np.log(2./np.exp(p[2*len(p)//3:]).sum())
    return p


def solve(sys,p,iters,cg_iters,lam,checkpoint,linear_solver="cg"):
    p=fixmass(p)
    r=sys.residual(p)
    n=len(p)//3
    for i in range(iters):
        if max(abs(r)) < 1e-13:
            break
        start=time.time()
        r,inv,mv,rmv,diag=sys.linearize(p)
        ok=False
        for trial in range(6):
            damping=lam*np.mean(diag)
            if linear_solver in ("lsqr","lsqr-row"):
                row_scale=1/np.sqrt(np.maximum(diag,1e-14*np.max(diag))) if linear_solver=="lsqr-row" else np.ones_like(r)
                A=LinearOperator((len(r),len(p)),matvec=lambda z: row_scale*mv(z),rmatvec=lambda y: rmv(row_scale*y),dtype=float)
                result=lsqr(A,-r*row_scale,damp=np.sqrt(lam if linear_solver=="lsqr-row" else damping),atol=1e-13,btol=1e-13,iter_lim=cg_iters)
                z=result[0]
                info=result[1]
                count=[result[2]]
            else:
                A=LinearOperator((len(r),len(r)),matvec=lambda y: mv(rmv(y))+damping*y,dtype=float)
                B=LinearOperator(A.shape,matvec=lambda y:y/(diag+damping),dtype=float)
                count=[0]
                y,info=cg(A,-r,M=B,rtol=1e-5,atol=0,maxiter=cg_iters,callback=lambda _:count.__setitem__(0,count[0]+1))
                z=rmv(y)
            step=z*inv
            fac=min(1.,.04/max(max(abs(step[:2*n])),1e-30),2/max(max(abs(step[2*n:])),1e-30))
            for line in range(12):
                pn=p+fac*step
                pn[:2*n]=np.clip(pn[:2*n],1e-4,np.pi-1e-4)
                pn=fixmass(pn)
                rn=sys.residual(pn)
                if np.all(np.isfinite(rn)) and rn@rn<r@r:
                    break
                fac*=0.5
            print("linear relative",float(np.linalg.norm(r+mv(z))/max(np.linalg.norm(r),1e-300)),flush=True)
            print("trial",trial,"cg",count[0],info,"rmax",max(abs(rn)),"l2",np.linalg.norm(rn),"fac",fac,"damp",lam,"sec",time.time()-start,flush=True)
            if np.all(np.isfinite(rn)) and rn@rn<r@r:
                p,r,ok=pn,rn,True
                lam=max(lam/3,1e-14)
                break
            lam*=10
        print("it",i,"res",max(abs(r)),"lambda",lam,flush=True)
        np.save(checkpoint,p)
        if not ok:
            break
    return p,r


def initial(raw,remove):
    xy,w=central_representatives(raw)
    n=len(w)
    angles=np.arccos(xy)
    full=np.r_[angles,np.pi-angles]
    dist,idx=cKDTree(full).query(full[:n],k=5)
    candidates=[]
    for j in range(n):
        for d,k in zip(dist[j,1:],idx[j,1:]):
            if k%n!=j:
                candidates.append((w[j]*d,j,k,d))
                break
    candidates.sort()
    keep=np.ones(n,dtype=bool)
    reserved=set()
    removed=[]
    for score,j,k,d in candidates:
        if j in reserved or k % n in reserved:
            continue
        keep[j]=False
        reserved.add(j)
        reserved.add(k % n)
        removed.append(j)
        # Transfer mass to closest distinct orbit, averaging angle positions.
        an=angles[k%n] if k<n else np.pi-angles[k%n]
        m=(w[j]*angles[j]+w[k%n]*an)/(w[j]+w[k%n])
        angles[k%n]=m if k<n else np.pi-m
        w[k%n]+=w[j]
        if len(removed) == remove:
            break
    print("removed",len(removed),"orbits; points",2*keep.sum(),flush=True)
    return np.r_[angles[keep,0],angles[keep,1],np.log(w[keep])]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree",type=int,required=True)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--remove",type=int,default=1)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--resume",type=Path)
    ap.add_argument("--iters",type=int,default=30)
    ap.add_argument("--cg-iters",type=int,default=100)
    ap.add_argument("--lam",type=float,default=1e-5)
    ap.add_argument("--metric",choices=("column","mass"),default="column")
    ap.add_argument("--linear-solver",choices=("cg","lsqr","lsqr-row"),default="cg")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    raw=json.loads(args.source.read_text())
    p=np.load(args.resume) if args.resume else initial(raw,args.remove)
    sys=System(args.degree,args.metric)
    print("start points",2*len(p)//3,"equations",sys.nrow,"res",max(abs(sys.residual(p))),flush=True)
    p,r=solve(sys,p,args.iters,args.cg_iters,args.lam,args.out/"checkpoint.npy",args.linear_solver)
    n=len(p)//3
    xy=np.c_[np.cos(p[:n]),np.cos(p[n:2*n])]
    w=np.exp(p[2*n:])
    X,W=np.r_[xy,-xy],np.tile(w,2)
    res=float(max(abs(r)))
    near=cKDTree(X).query(X,k=2)[0][:,1].min()
    print("final",res,"min weight",min(W),"nearest",near,"interior",1-max(abs(X.ravel())),flush=True)
    if res<1e-12 and near>1e-5 and min(W)>0 and max(abs(X.ravel()))<1:
        d=dict(raw)
        d.update(id=f"CA-C2-{args.degree}-{len(W)}-PI-MPC",degree=args.degree,points=len(W),status="proposed",symmetry="central",method=f"Warm antipodal pair deletion and matrix-free normalized Legendre refinement ({args.linear_solver}, {args.metric} scaling). "+raw["method"],residual_reported=res,nodes=np.column_stack([X,W]).tolist())
        d["reproduce"]=dict(raw["reproduce"])
        d["reproduce"]["script"]="code/square_c2_matrix_free_row.py"
        d["reproduce"]["command"]+=f" && python code/square_c2_matrix_free_row.py --degree {args.degree} --source {args.source} --remove {args.remove} --out {args.out}"
        (args.out/(d["id"]+".json")).write_text(json.dumps(d,indent=2))


if __name__=="__main__":
    main()
