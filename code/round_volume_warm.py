"""Warm positive-interior cylinder/cone node elimination.

Cartesian Zernike factors times Legendre (cylinder) or the collapsed
height Jacobi factors (cone) give orthonormal polynomial moments.
Nearest mass-weighted centroid merges are followed by analytic
minimum-norm damped Newton fits with optional symmetry relaxation.
"""
import argparse
import math
import os
import sys
import time
import shlex
from pathlib import Path
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import eval_jacobi,expit
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
TOOLS=Path(__file__).resolve().parents[1]/"tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0,str(TOOLS))
from rule_io import load_rule,dumps_rule
from search_memory import workspace_budget_bytes

def modes(degree,symmetry):
    out=[]
    for m in range(degree+1):
        if symmetry in ("c2","c3") and m%int(symmetry[1]):
            continue
        for j in range((degree-m)//2+1):
            d=m+2*j
            for k in range(degree-d+1):
                if symmetry=="central" and (d+k)%2:
                    continue
                out.append((m,j,k,d,0))
                if m:
                    out.append((m,j,k,d,1))
    return np.asarray(out,dtype=int)

def shape(domain,mode,xy,z,want_jac):
    """Polynomial values and gradient in disk coordinates and physical z."""
    m,j,k,d,s=mode.T[:,:,None]
    u,v=xy.T
    z=z[None,:]
    u=u[None,:]
    v=v[None,:]
    t=u+1j*v
    p=t**m
    ang=np.where(s,p.imag,p.real)
    r2=u*u+v*v
    arg=2*r2-1
    P=eval_jacobi(j,0,m,arg)
    R=ang*P
    norm=np.sqrt((d+1)*np.where(m>0,2,1))
    if domain=="cylinder":
        hz=eval_jacobi(k,0,0,z)
        norm=norm*np.sqrt(2*k+1)
        if want_jac:
            dz=.5*(k+1)*(k>0)*eval_jacobi(np.maximum(k-1,0),1,1,z)
    else:
        arg=2*z-1
        H=eval_jacobi(k,0,2*d+2,arg)
        hz=z**d*H
        norm=norm*np.sqrt((2*k+2*d+3)/3)
        if want_jac:
            dz=d*z**np.maximum(d-1,0)*H+z**d*(k+2*d+3)*(k>0)*eval_jacobi(np.maximum(k-1,0),1,2*d+3,arg)
    val=norm*R*hz
    if not want_jac:
        return val,None
    dp=m*t**np.maximum(m-1,0)
    da=np.where(s,dp.imag,dp.real)
    db=np.where(s,dp.real,-dp.imag)
    der=2*(j+m+1)*(j>0)*eval_jacobi(np.maximum(j-1,0),1,m+1,2*r2-1)
    gx=norm*(da*P+u*der*ang)*hz
    gy=norm*(db*P+v*der*ang)*hz
    gz=norm*R*dz
    return val,np.stack((gx,gy,gz),axis=-1)

def pack(domain,X,W,sizes,symmetry,margin=0.):
    z=X[:,2]
    xy=np.divide(X[:,:2],z[:,None],out=np.zeros_like(X[:,:2]),where=z[:,None]>0) if domain=="cone" else X[:,:2].copy()
    if domain=="cone":
        z=np.clip(z,margin+1e-10,1-margin-1e-10)
        xy=xy/np.maximum(1-margin/z,1e-12)[:,None]
    else:
        xy=xy/(1-margin)
    r2=np.minimum(np.sum(xy*xy,axis=1),1-1e-10)
    norm=np.sqrt(np.sum(xy*xy,axis=1))
    xy=xy*np.minimum(1,np.sqrt(r2)/np.maximum(norm,1e-300))[:,None]
    xy=xy/np.sqrt(1-r2)[:,None]
    if domain=="cone":
        z=np.clip((z-margin)/(1-2*margin),1e-10,1-1e-10)
        zz=np.log(z/(1-z))
    else:
        zz=np.arctanh(np.clip(z/(1-margin),-1+1e-10,1-1e-10))
    p=np.column_stack((xy,zz,np.log(W)))
    mask=np.ones(p.shape,dtype=bool)
    if symmetry=="central":
        mask[sizes==1,:3]=False
        p[sizes==1,:3]=0
    elif symmetry in ("c2","c3"):
        mask[sizes==1,:2]=False
        p[sizes==1,:2]=0
    return p,mask

def unpack(domain,p,margin=0.):
    q=p[:,:2]
    den=np.sqrt(1+np.sum(q*q,axis=1))
    xy=q/den[:,None]
    D=(np.eye(2)[None,:,:]-xy[:,:,None]*xy[:,None,:])/den[:,None,None]
    if domain=="cylinder":
        zz=np.tanh(p[:,2])
        z=(1-margin)*zz
        dz=(1-margin)*(1-zz*zz)
        fac=np.full(len(z),1-margin)
        cross=np.zeros_like(xy)
    else:
        zz=expit(p[:,2])
        z=margin+(1-2*margin)*zz
        dz=(1-2*margin)*zz*(1-zz)
        if margin:
            fac=1-margin/z
            cross=xy*(margin/z**2*dz)[:,None]
        else:
            fac=np.ones(len(z))
            cross=np.zeros_like(xy)
    xy=xy*fac[:,None]
    D=D*fac[:,None,None]
    W=np.exp(p[:,3])
    return xy,z,W,D,dz,cross

class System:
    def __init__(self,domain,degree,X,W,sizes,symmetry,margin=0.):
        self.domain=domain
        self.degree=degree
        self.symmetry=symmetry
        self.sizes=sizes
        self.margin=margin
        self.p,self.mask=pack(domain,X,W,sizes,symmetry,margin)
        self.mode=modes(degree,symmetry)
        self.target=(self.mode==0).all(axis=1).astype(float)
        E=len(self.mode)
        U=self.mask.sum()
        if 8*(12*E*U+4*E*E)>workspace_budget_bytes():
            raise MemoryError("estimated dense workspace exceeds half of available RAM")
    def evaluate(self,params,want_jac):
        p=self.p.copy()
        p[self.mask]=params
        xy,z,W,D,dz,cross=unpack(self.domain,p,self.margin)
        V,g=shape(self.domain,self.mode,xy,z,want_jac)
        res=V@W-self.target
        if not want_jac:
            return res,None
        J=np.empty((len(res),len(z),4))
        J[:,:,:2]=np.einsum("mni,nij->mnj",g[:,:,:2],D)*W[None,:,None]
        J[:,:,2]=(g[:,:,2]*dz[None,:]+np.einsum("mni,ni->mn",g[:,:,:2],cross))*W[None,:]
        J[:,:,3]=V*W[None,:]
        return res,J.reshape(len(res),-1)[:,self.mask.ravel()]
    def expanded(self,params):
        p=self.p.copy()
        p[self.mask]=params
        xy,z,W,_,_,_=unpack(self.domain,p,self.margin)
        if self.domain=="cone":
            xy*=z[:,None]
        return np.column_stack((xy,z)),W

class PolarSystem:
    """Physical radial/height bounds, avoiding saturation of maps at boundary."""
    def __init__(self,degree,X,W,sizes,symmetry,margin):
        self.mode=modes(degree,symmetry)
        self.target=(self.mode==0).all(axis=1).astype(float)
        radial=np.linalg.norm(X[:,:2],axis=1)
        self.p=np.column_stack((radial,np.arctan2(X[:,1],X[:,0]),X[:,2],W))
        self.mask=np.ones_like(self.p,dtype=bool)
        if symmetry=="central":
            self.p[sizes==1,:3]=0.
            self.mask[sizes==1,:3]=False
        elif symmetry in ("c2","c3"):
            self.p[sizes==1,:2]=0.
            self.mask[sizes==1,:2]=False
        lo=np.tile([0.,-np.inf,-1+margin,1e-12],(len(W),1))
        hi=np.tile([1-margin,np.inf,1-margin,1.],(len(W),1))
        self.lo=lo[self.mask]
        self.hi=hi[self.mask]
        self.p[self.mask]=np.minimum(self.hi-1e-10,np.maximum(self.lo+1e-10,self.p[self.mask]))
        E=len(self.mode)
        U=self.mask.sum()
        if 8*(12*E*U+4*E*E)>workspace_budget_bytes():
            raise MemoryError("estimated dense workspace exceeds half of available RAM")
    def evaluate(self,params,want_jac):
        p=self.p.copy()
        p[self.mask]=params
        r,th,z,W=p.T
        c,s=np.cos(th),np.sin(th)
        xy=np.column_stack((r*c,r*s))
        V,g=shape("cylinder",self.mode,xy,z,want_jac)
        res=V@W-self.target
        if not want_jac:
            return res,None
        J=np.empty((len(res),len(z),4))
        J[:,:,0]=(g[:,:,0]*c+g[:,:,1]*s)*W
        J[:,:,1]=(-g[:,:,0]*xy[:,1]+g[:,:,1]*xy[:,0])*W
        J[:,:,2]=g[:,:,2]*W
        J[:,:,3]=V
        return res,J.reshape(len(res),-1)[:,self.mask.ravel()]
    def expanded(self,params):
        p=self.p.copy()
        p[self.mask]=params
        r,th,z,W=p.T
        return np.column_stack((r*np.cos(th),r*np.sin(th),z)),W

class ConePolar:
    """Cone radial fraction and height with explicit physical margin."""
    def __init__(self,degree,X,W,margin):
        self.mode=modes(degree,"none")
        self.target=(self.mode==0).all(axis=1).astype(float)
        self.margin=margin
        z=X[:,2]
        r=np.linalg.norm(X[:,:2],axis=1)/np.maximum(z-margin,1e-12)
        self.p=np.column_stack((r,np.arctan2(X[:,1],X[:,0]),z,W))
        self.lo=np.tile([0.,-np.inf,margin,1e-12],len(W))
        self.hi=np.tile([1.,np.inf,1-margin,1.],len(W))
        self.p=np.clip(self.p.ravel(),self.lo+1e-10,self.hi-1e-10)
        self.mask=np.ones_like(self.p,dtype=bool)
        E=len(self.mode)
        U=self.mask.sum()
        if 8*(12*E*U+4*E*E)>workspace_budget_bytes():
            raise MemoryError("estimated dense workspace exceeds half of available RAM")
    def evaluate(self,p,jac=False):
        R,th,z,W=p.reshape(-1,4).T
        fac=1-self.margin/z
        r=R*fac
        c,s=np.cos(th),np.sin(th)
        xy=np.column_stack((r*c,r*s))
        V,g=shape("cone",self.mode,xy,z,jac)
        res=V@W-self.target
        if not jac:
            return res,None
        J=np.empty((len(res),len(z),4))
        J[:,:,0]=(g[:,:,0]*c+g[:,:,1]*s)*fac*W
        J[:,:,1]=(-g[:,:,0]*xy[:,1]+g[:,:,1]*xy[:,0])*W
        J[:,:,2]=(g[:,:,2]+(g[:,:,0]*c+g[:,:,1]*s)*(R*self.margin/z**2))*W
        J[:,:,3]=V
        return res,J.reshape(len(res),-1)
    def expanded(self,p):
        R,th,z,W=p.reshape(-1,4).T
        return np.column_stack(((z-self.margin)*R*np.cos(th),(z-self.margin)*R*np.sin(th),z)),W

def fit_polar(domain,degree,X,W,sizes,symmetry,deadline,max_iters,margin,extra):
    S=PolarSystem(degree,X,W,sizes,symmetry,margin) if domain=="cylinder" else ConePolar(degree,X,W,margin)
    if extra is not None:
        S.target-=extra
    p=S.p[S.mask].copy()
    class Budget(Exception):
        pass
    best=float("inf")
    def fun(t):
        nonlocal best
        if time.monotonic()>deadline:
            raise Budget()
        residual=S.evaluate(t,False)[0]
        best=min(best,float(np.linalg.norm(residual)))
        return residual
    try:
        sol=least_squares(fun,p,jac=lambda t:S.evaluate(t,True)[1],bounds=(S.lo,S.hi),
                          x_scale="jac",gtol=1e-14,ftol=1e-14,xtol=1e-14,max_nfev=max_iters)
    except Budget:
        return None,None,best,max_iters
    norm=float(np.linalg.norm(sol.fun))
    if norm<3e-13:
        x,w=S.expanded(sol.x)
        return x,w,norm,sol.nfev
    return None,None,norm,sol.nfev

def fit(domain,degree,X,W,sizes,symmetry,deadline,max_iters,margin=0.,extra=None,polar=False):
    if polar:
        if domain=="cone" and symmetry!="none":
            raise ValueError("cone polar fitting currently requires no symmetry")
        return fit_polar(domain,degree,X,W,sizes,symmetry,deadline,max_iters,margin,extra)
    S=System(domain,degree,X,W,sizes,symmetry,margin)
    if extra is not None:
        S.target-=extra
    p=S.p[S.mask].copy()
    mu=1e-5
    best=float("inf")
    for it in range(max_iters):
        if time.monotonic()>deadline:
            break
        r,J=S.evaluate(p,True)
        norm=float(np.linalg.norm(r))
        best=min(best,norm)
        if norm<3e-13:
            x,w=S.expanded(p)
            return x,w,norm,it+1
        scale=np.maximum(1e-10,np.linalg.norm(J,axis=0))
        Js=J/scale
        G=Js@Js.T
        diag=np.diag_indices_from(G)
        for _ in range(10):
            H=G.copy()
            H[diag]+=mu
            try:
                y=cho_solve(cho_factor(H,check_finite=False),-r,check_finite=False)
            except np.linalg.LinAlgError:
                mu*=5
                continue
            d=(Js.T@y)/scale
            d/=max(1.,np.max(np.abs(d))/2.)
            trial=p+d
            rr,_=S.evaluate(trial,False)
            norm2=np.linalg.norm(rr)
            if np.isfinite(norm2) and norm2<norm:
                p=trial
                mu=max(mu*.25,1e-13)
                break
            mu*=5
        else:
            break
    return None,None,best,it+1

def fade_fit(domain,degree,X,W,sizes,symmetry,idx,deadline,max_iters,margin,polar=False):
    """Continue the deleted orbit contribution from full mass down to zero."""
    xy=X[idx:idx+1,:2].copy()
    z=X[idx:idx+1,2]
    if domain=="cone":
        xy=np.divide(xy,z[:,None],out=np.zeros_like(xy),where=z[:,None]>0)
    val,_=shape(domain,modes(degree,symmetry),xy,z,False)
    extra=val[:,0]*W[idx]
    Y=np.delete(X,idx,axis=0)
    V=np.delete(W,idx)
    K=np.delete(sizes,idx)
    t=1.0
    step=0.25
    iters=0
    residual=float("inf")
    while time.monotonic()<deadline:
        target=max(0.,t-step)
        x,w,norm,it=fit(domain,degree,Y,V,K,symmetry,deadline,max_iters,margin,extra*target,polar)
        iters+=it
        residual=norm
        if x is None:
            step*=.5
            if step<.0078125:
                return None,None,residual,iters
            continue
        Y,V=x,w
        t=target
        if t==0.:
            return Y,V,norm,iters
        step=min(.3,step*1.6)
    return None,None,residual,iters

def transforms(symmetry):
    if symmetry=="central":
        return [np.eye(3),-np.eye(3)]
    if symmetry in ("c2","c3"):
        out=[]
        order=int(symmetry[1])
        for a in range(order):
            t=2*np.pi*a/order
            out.append(np.array([[np.cos(t),-np.sin(t),0],[np.sin(t),np.cos(t),0],[0,0,1.]]))
        return out
    return [np.eye(3)]

def compress(rule,symmetry):
    X=np.asarray(rule["nodes"],float)
    W=np.asarray(rule["weights"],float)
    tree=cKDTree(X)
    done=set()
    out=[]
    mass=[]
    sizes=[]
    group=transforms(symmetry)
    for i,x in enumerate(X):
        if i in done:
            continue
        seen=[]
        for g in group:
            dist,j=tree.query(g@x)
            if dist>1e-7 or abs(W[j]-W[i])>1e-7 or j in done:
                raise ValueError("source is not invariant under requested group")
            if j not in seen:
                seen.append(j)
        done.update(seen)
        out.append(x.copy())
        mass.append(W[seen].sum())
        sizes.append(len(seen))
    return np.array(out),np.array(mass)/W.sum(),np.array(sizes)

def expand(domain,X,W,sizes,symmetry):
    vol=2*math.pi if domain=="cylinder" else math.pi/3
    nodes=[]
    weights=[]
    group=transforms(symmetry)
    for x,w,k in zip(X,W,sizes):
        seq=[x] if k==1 else [g@x for g in group]
        nodes.extend(seq)
        weights.extend([w*vol/k]*k)
    return np.array(nodes),np.array(weights)

def ranked_merges(X,W,sizes,symmetry,axis_demotion=False,center_demotion=False):
    G=transforms(symmetry)
    out=[]
    for i in range(len(X)):
        for j in range(i+1,len(X)):
            if sizes[i]!=sizes[j] or sizes[i]==1 and symmetry=="central":
                continue
            ds=[np.sum((X[i]-g@X[j])**2) for g in G]
            k=int(np.argmin(ds))
            score=ds[k]*W[i]*W[j]/(W[i]+W[j])
            out.append((score,i,j,G[k]))
    if axis_demotion and symmetry=="c3":
        # Replacing a regular three-node ring by its axial point saves
        # two nodes rather than three, while preserving orbit mass.
        for i,k in enumerate(sizes):
            if k==3:
                out.append((W[i]*np.dot(X[i,:2],X[i,:2]),i,-1,np.eye(3)))
    if center_demotion and symmetry=="central" and not np.any(sizes==1):
        for i,k in enumerate(sizes):
            if k==2:
                out.append((W[i]*np.dot(X[i],X[i]),i,-2,np.eye(3)))
    return sorted(out,key=lambda a:a[0])

def merge(X,W,sizes,move):
    _,i,j,g=move
    A=X.copy()
    B=W.copy()
    if j<0:
        if j==-2:
            A[i,:]=0
        else:
            A[i,:2]=0
        K=sizes.copy()
        K[i]=1
        return A,B,K
    A[i]=(W[i]*X[i]+W[j]*(g@X[j]))/(W[i]+W[j])
    B[i]+=B[j]
    return np.delete(A,j,axis=0),np.delete(B,j),np.delete(sizes,j)

def verify(domain,degree,X,W):
    vol=2*math.pi if domain=="cylinder" else math.pi/3
    radial=np.linalg.norm(X[:,:2],axis=1)
    margin=min(np.min(1-radial if domain=="cylinder" else X[:,2]-radial),np.min(1-np.abs(X[:,2])))
    if margin<=1e-9 or min(W)<=0 or cKDTree(X).query(X,k=2)[0][:,1].min()<1e-6:
        return False,float("inf"),margin
    from volume_proof import moment_over_pi
    x,y,z=X.T
    residual=max(abs(np.dot(W,x**a*y**b*z**c)-math.pi*float(moment_over_pi(domain,a,b,c)))/vol
                 for a in range(degree+1) for b in range(degree+1-a) for c in range(degree+1-a-b))
    return residual<1e-12,float(residual),float(margin)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True)
    p.add_argument("--degree",type=int,required=True)
    p.add_argument("--symmetry",choices=["none","central","c2","c3"],default="none")
    p.add_argument("--seconds",type=float,default=120)
    p.add_argument("--max-removals",type=int,default=8)
    p.add_argument("--tries",type=int,default=8)
    p.add_argument("--iterations",type=int,default=70)
    p.add_argument("--margin",type=float,default=0.,help="minimum geometric margin imposed by coordinate maps")
    p.add_argument("--axis-demotion",action="store_true",help="allow C3 ring replacement by its axial point")
    p.add_argument("--center-demotion",action="store_true",help="replace a central pair with the center")
    p.add_argument("--fade",action="store_true",help="adaptive continuation of a removed orbit instead of centroid merges")
    p.add_argument("--polar",action="store_true",help="physical polar interior bounds for cylinder or unrestricted cone")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    if not (a.seconds>0 and a.max_removals>0 and a.tries>0 and a.iterations>0 and 0<=a.margin<0.1):
        p.error("positive search budgets and a margin in [0, 0.1) are required")
    source=load_rule(a.source)
    dom=source["domain"]
    if dom not in ("cylinder","cone") or a.degree>source["degree"] or a.symmetry=="central" and dom!="cylinder" or a.polar and dom=="cone" and a.symmetry!="none":
        p.error("invalid domain, degree or symmetry")
    X,W,sizes=compress(source,a.symmetry)
    deadline=time.monotonic()+a.seconds
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    E=len(modes(a.degree,a.symmetry))
    print("start",source["id"],"target degree",a.degree,"invariant equations",E,"orbits",len(W),flush=True)
    command="python code/round_volume_warm.py "+shlex.join(sys.argv[1:])
    for step in range(a.max_removals):
        if time.monotonic()>deadline:
            break
        accepted=False
        attempts=0
        if a.fade:
            # Try singleton axial orbits first; otherwise rank by total mass.
            moves=sorted(range(len(W)),key=lambda i:(sizes[i]!=1,W[i]))
        else:
            moves=ranked_merges(X,W,sizes,a.symmetry,a.axis_demotion,a.center_demotion)
        for rank,move in enumerate(moves):
            if attempts>=a.tries:
                break
            if time.monotonic()>deadline:
                break
            if a.fade:
                K=np.delete(sizes,move)
            else:
                Y,V,K=merge(X,W,sizes,move)
            N=int(K.sum())
            U=4*len(K)-int(np.sum(K==1))*(3 if a.symmetry=="central" else 2 if a.symmetry in ("c2","c3") else 0)
            if U<E:
                continue
            attempts+=1
            st=time.monotonic()
            if a.fade:
                x,w,norm,it=fade_fit(dom,a.degree,X,W,sizes,a.symmetry,move,deadline,a.iterations,a.margin,a.polar)
            else:
                x,w,norm,it=fit(dom,a.degree,Y,V,K,a.symmetry,deadline,a.iterations,a.margin,polar=a.polar)
            print("attempt",N,"rank",rank,"norm",norm,"iterations",it,"seconds",time.monotonic()-st,flush=True)
            if x is None:
                continue
            full,ww=expand(dom,x,w,K,a.symmetry)
            ok,res,margin=verify(dom,a.degree,full,ww)
            if not ok:
                print("rejected numerical",res,margin,flush=True)
                continue
            X,W,sizes=x,w,K
            rid=f"CA-{'Y3' if dom=='cylinder' else 'K3'}-{a.degree:02d}-{N}-PI-MPC"
            previous=source.get("reproduce",{})
            record=dict(id=rid,family="minimal_pointcount_for_degree_n_PI",domain=dom,dimension=3,degree=a.degree,points=N,quality="PI",origin="found",
                        method=f"{'Adaptive orbit-mass continuation' if a.fade else 'Mass-weighted nearest-node/orbit centroid merges'} from {source['id']} (symmetry {a.symmetry}), positive masses and bounded disk/height coordinates, analytic Cartesian Zernike and axial Jacobi moment Jacobian. "+source.get("method",""),
                        author="ChatGPT (AI-assisted)",reproduce={"script":"code/round_volume_warm.py","seed":previous.get("seed"),"command":(previous["command"]+" && " if previous.get("command") else "")+command},
                        status="numerical",residual_reported=res,nodes=full.tolist(),weights=ww.tolist())
            (out/(rid+".json")).write_text(dumps_rule(record))
            print("accepted",rid,"orthogonal norm",norm,"monomial",res,"margin",margin,"minw",min(ww),flush=True)
            accepted=True
            break
        if not accepted:
            break

if __name__=="__main__":
    main()
