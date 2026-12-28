"""Degree-51 O_h warm-start reduction on the unit ball with analytical harmonic derivatives.

Uses a small C99 kernel for normalized angular recurrences, with a Python
SciPy/BLAS solver for orbit deletion, merging and constraint continuation.
See --help for the pinned reproducible reduction from Atlas 6292.
"""
import os,sys,math,json,time,itertools,shlex,subprocess,hashlib
from pathlib import Path
import numpy as np
from scipy.special import gammaln,sph_harm_y,eval_jacobi
from scipy.optimize import least_squares, lsq_linear
from scipy.linalg import cho_factor, cho_solve
from functools import lru_cache
from scipy.spatial import cKDTree
ROOT = Path(os.environ.get("ATLAS_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"tools")]
import ball_symmetric_search as bs
import build_atlas as atlas
from rule_io import dumps_rule,content_sha
d=51;V=bs.VOLUME

# This specialist intentionally targets degree 51; the standard solver is unchanged.

import ctypes,tempfile,atexit
_C_SOURCE = '#include <math.h>\n#include <complex.h>\n#include <stddef.h>\nvoid angular_eval(const double *X, int R, int d, double *ret) {\n  const int perm[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};\n  const int M=d/4+1;\n  for(int i=0;i<R;i++){\n    const double rad=sqrt(X[3*i]*X[3*i]+X[3*i+1]*X[3*i+1]+X[3*i+2]*X[3*i+2]);\n    if(rad==0){ret[4*i]=1.;continue;}\n    for(int p=0;p<6;p++){\n      int ip=perm[p][0],jp=perm[p][1],kp=perm[p][2];\n      double x=X[3*i+ip]/rad,y=X[3*i+jp]/rad,z=X[3*i+kp]/rad;\n      double complex xy=x+I*y,diag[4]={1.,0.,0.,0.};\n      for(int m=0;m<=d;m++){\n        if(m){\n          double coef=-sqrt((2.*m+1)/(2.*m)); double complex old=diag[0];\n          for(int j=0;j<4;j++)diag[j]*=coef*xy;\n          diag[1]+=coef*old;diag[2]+=coef*old*I;\n        }\n        if(m%4)continue;\n        double complex a[4],b[4],c[4];\n        for(int j=0;j<4;j++)a[j]=diag[j];\n        for(int l=m;l<=d;l++){\n          if(l==m){}\n          else if(l==m+1){\n            double k=sqrt(2.*m+3.);\n            for(int j=0;j<4;j++)b[j]=k*z*a[j];\n            b[3]+=k*a[0];\n            for(int j=0;j<4;j++){c[j]=a[j];a[j]=b[j];}\n          }else{\n            double A=sqrt((4.*l*l-1)/(l*l-m*m));\n            double B=sqrt(((2.*l+1)*((l-1)*(l-1)-m*m))/((2.*l-3)*(l*l-m*m)));\n            for(int j=0;j<4;j++)b[j]=A*z*a[j]-B*c[j];\n            b[3]+=A*a[0];\n            for(int j=0;j<4;j++){c[j]=a[j];a[j]=b[j];}\n          }\n          if(l%2)continue;\n          double k=m? sqrt(2.)/6.:1./6.;\n          size_t o=((l/2*M+m/4)*(size_t)R+i)*4;\n          ret[o]+=k*creal(a[0]);\n          double dot=x*creal(a[1])+y*creal(a[2])+z*creal(a[3]);\n          ret[o+1+ip]+=k*(creal(a[1])-x*dot)/rad;\n          ret[o+1+jp]+=k*(creal(a[2])-y*dot)/rad;\n          ret[o+1+kp]+=k*(creal(a[3])-z*dot)/rad;\n        }\n      }\n    }\n  }\n}\n'
_tmp = None
lib = None
def _native_lib():
    global _tmp,lib
    if lib is None:
        _tmp = tempfile.TemporaryDirectory(prefix="atlas-ball-harmonic-")
        source=Path(_tmp.name)/"harmonic.c"
        shared=Path(_tmp.name)/"harmonic.so"
        source.write_text(_C_SOURCE)
        subprocess.run(["cc","-O3","-march=native","-fPIC","-shared",str(source),"-o",str(shared),"-lm"],check=True)
        lib=ctypes.CDLL(str(shared))
        arr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
        lib.angular_eval.argtypes=[arr,ctypes.c_int,ctypes.c_int,arr]
        lib.angular_eval.restype=None
    return lib
def angular_all(X,d):
    ret=np.zeros((d//2+1,d//4+1,len(X),4))
    _native_lib().angular_eval(np.ascontiguousarray(X,np.float64),len(X),d,ret)
    return ret
def all_harmonic(X,W):
    rad=np.linalg.norm(X,axis=1)
    uz=np.divide(X[:,2],rad,out=np.ones(len(rad)),where=rad>0)
    th=np.arccos(np.clip(uz,-1,1));ph=np.arctan2(X[:,1],X[:,0])
    maxerr=0.
    for l in range(d+1):
        Y=sph_harm_y(l,np.arange(l+1)[:,None],th[None,:],ph[None,:])
        for k in range((d-l)//2+1):
            radial=np.power(rad,l)*eval_jacobi(k,0,l+.5,2*rad**2-1)*math.sqrt(4*k+2*l+3)
            F=Y@(W*radial)
            if l==0 and k==0:F[0]-=math.sqrt(V)
            maxerr=max(maxerr,float(np.abs(F).max()/math.sqrt(V)))
    return maxerr

K=640; assert K==len(bs.invariant_exponents(d))
rows=np.arange(K); target=np.r_[1.,np.zeros(K-1)]
perm=np.array(list(itertools.permutations(range(3))))
def angular_l(X,l,grad=True):
    R=len(X); Q=X[:,perm].reshape(-1,3)
    rad=np.linalg.norm(Q,axis=1); xy=np.hypot(Q[:,0],Q[:,1])
    th=np.arctan2(xy,Q[:,2]); ph=np.arctan2(Q[:,1],Q[:,0]);th=np.where(rad>0,th,0.)
    ms=np.arange(0,l+1,4)[:,None];scale=np.sqrt(4*np.pi)*np.where(ms==0,1.,np.sqrt(2.))
    if grad:Y,DY=sph_harm_y(l,ms,th[None,:],ph[None,:],diff_n=1)
    else:Y=sph_harm_y(l,ms,th[None,:],ph[None,:])
    F=(scale*Y.real).reshape(len(ms),R,6).mean(2)
    if not grad:return F
    gt=np.zeros_like(Q);gp=np.zeros_like(Q);ok=(rad>0)&(xy>1e-14)
    a=th[ok];b=ph[ok]
    gt[ok]=np.column_stack((np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),-np.sin(a)))/rad[ok,None]
    gp[ok]=np.column_stack((-Q[ok,1],Q[ok,0],np.zeros(ok.sum())))/(xy[ok,None]**2)
    G=((scale*DY[:,:,0].real)[:,:,None]*gt[None,:,:]+(scale*DY[:,:,1].real)[:,:,None]*gp[None,:,:]).reshape(len(ms),R,6,3)
    D=np.zeros((len(ms),R,3))
    for j,p in enumerate(perm):D[:,:,p]+=G[:,:,j,:]/6
    return F,D
rng=np.random.default_rng(20261227);probe=rng.normal(size=(64,3));probe/=np.linalg.norm(probe,axis=1)[:,None];blocks=[]
for l in range(0,d+1,2):
    h=sum(1 for b in range(l//6+1) if (l-6*b)%4==0)
    if h==0:continue
    A=angular_l(probe,l,False)
    if l==0:P=np.ones((1,1))
    else:
        U,S,_=np.linalg.svd(A,full_matrices=False)
        assert S[h-1]>1e-7*S[0] and (h==len(S) or S[h]<1e-10*S[0]),(l,h,S)
        P=U[:,:h].T
    blocks.append((l,P))
assert sum(P.shape[0]*((d-l)//2+1) for l,P in blocks)==K

def averaged(X):
    rad=np.linalg.norm(X,axis=1);t=2*rad**2-1;gr=np.divide(X,rad[:,None],out=np.zeros_like(X),where=rad[:,None]>0);Fs=[];Gs=[]
    for l,P in blocks:
        A,D=angular_l(X,l,True);A=P@A;D=np.einsum('am,mri->ari',P,D,optimize=True);rl=rad**l
        for k in range((d-l)//2+1):
            v=eval_jacobi(k,0,l+.5,t);s=math.sqrt((4*k+2*l+3)/3);radial=s*rl*v
            dr=np.zeros_like(rad) if not l else l*rad**(l-1)*v
            if k:dr+=rl*2*rad*(k+l+1.5)*eval_jacobi(k-1,1,l+1.5,t)
            dr*=s;Fs.append(A*radial[None,:]);Gs.append(D*radial[None,:,None]+A[:,:,None]*dr[None,:,None]*gr[None,:,:])
    F=np.concatenate(Fs);G=np.concatenate(Gs);assert F.shape==(K,len(X)) and G.shape==(K,len(X),3);return F,G

def averaged_fast(X):
    rad=np.linalg.norm(X,axis=1);t=2*rad**2-1;gr=np.divide(X,rad[:,None],out=np.zeros_like(X),where=rad[:,None]>0);Fs=[];Gs=[]
    allA=angular_all(X,d)
    for l,P in blocks:
        A=allA[l//2,:l//4+1,:,0]; D=allA[l//2,:l//4+1,:,1:];A=P@A;D=np.einsum('am,mri->ari',P,D,optimize=True);rl=rad**l
        for k in range((d-l)//2+1):
            v=eval_jacobi(k,0,l+.5,t);s=math.sqrt((4*k+2*l+3)/3);radial=s*rl*v
            dr=np.zeros_like(rad) if not l else l*rad**(l-1)*v
            if k:dr+=rl*2*rad*(k+l+1.5)*eval_jacobi(k-1,1,l+1.5,t)
            dr*=s;Fs.append(A*radial[None,:]);Gs.append(D*radial[None,:,None]+A[:,:,None]*dr[None,:,None]*gr[None,:,:])
    F=np.concatenate(Fs);G=np.concatenate(Gs);assert F.shape==(K,len(X)) and G.shape==(K,len(X),3);return F,G

def pack(orbits):
    totals=np.array([o.weight*bs.TYPES[o.kind][2] for o in orbits])
    assert np.min(totals)>0
    totals/=totals.sum()
    vals=[*np.log(totals)]
    for o in orbits:
        X=o._abc(o.params)
        assert X@X<1
        vals.extend(o.params/np.sqrt(1-X@X))
    return np.array(vals)

def unpack(orbits,u):
    R=len(orbits);i=R;ret=[]
    for j,o in enumerate(orbits):
        D=bs.DABC[o.kind];n=D.shape[1];p=u[i:i+n];i+=n
        P=D@p;scale=(1+P@P)**-.5;X=P*scale
        jac=scale*D-scale**3*np.outer(P,P@D)
        ret.append((X,jac,np.exp(u[j])))
    return ret

def res_jac(orbits,u):
    R=len(orbits);parts=unpack(orbits,u)
    X=np.array([a[0] for a in parts])
    F,grad=averaged_fast(X)
    w=np.exp(u[:R])
    J=np.zeros((len(rows),len(u)))
    J[:,:R]=F*w[None,:]
    i=R
    for j,(x,jac,wj) in enumerate(parts):
        m=jac.shape[1]
        J[:,i:i+m]=wj*grad[:,j,:]@jac
        i+=m
    r=F@w-target
    return r,J,r

def decode(orbits,u):
    result=[]
    for o,(x,jac,w) in zip(orbits,unpack(orbits,u)):
        p=np.linalg.lstsq(bs.DABC[o.kind],x,rcond=None)[0] if o.kind!="center" else []
        result.append(bs.Orbit(o.kind,p,w/bs.TYPES[o.kind][2]))
    return result

def solve(orbits,label,maxeval,deadline,freeze=None,linear=None):
    u=pack(orbits); R=len(orbits)
    if freeze is not None:
        u[freeze[0]]=np.log(freeze[1])
    if linear is not None:
        c,target0=linear;u += (target0-c@u)*c/(c@c)
    r,J,fr=res_jac(orbits,u)
    f=float(r@r);lam=3e-4
    history=[];calls=1;log_floor=min(-24.,float(u[:R].min())-2.)
    for it in range(maxeval):
        err=float(np.linalg.norm(fr))
        if it%10==0 or err<1e-10:print(label,it,"norm",err,"lam",lam,"minmass",float(np.exp(u[:R]).min()),flush=True)
        history.append([it,err,float(np.abs(fr).max()),lam,float(np.exp(u[:R]).min())])
        if err<=5e-13 or time.monotonic()>deadline: break
        scale=1/np.maximum(np.linalg.norm(J,axis=0),.02)
        if freeze is not None: scale[freeze[0]]=0.
        A=J*scale
        if linear is not None:
            v=linear[0]*scale;v/=np.linalg.norm(v);A -= np.outer(A@v,v)
        H=A@A.T
        diag0=np.trace(H)/len(H)
        ok=False
        for trial in range(12):
            if time.monotonic()>deadline: break
            try:y=cho_solve(cho_factor(H+lam*diag0*np.eye(len(H)),lower=True),r)
            except Exception:
                lam*=5
                continue
            if linear is not None:
                q=A.T@y;q-=v*(v@q);delta=-scale*q
            else:delta=-scale*(A.T@y)
            # Avoid vanishing orbit masses and singularly large mapped radii.
            stepfac=min(1.,1.3/max(1e-100,np.abs(delta[:R]).max()),2.0/max(1e-100,np.abs(delta[R:]).max()))
            vnew=u+stepfac*delta
            if linear is not None:
                c,target0=linear;vnew += (target0-c@vnew)*c/(c@c)
            vtemp=vnew
            if np.min(vtemp[:R]) < log_floor or np.max(vtemp[:R])>1 or np.max(np.abs(vtemp[R:]))>100:
                lam*=5
                continue
            rr,JJ,ffr=res_jac(orbits,vtemp);calls+=1
            ff=float(rr@rr)
            if np.isfinite(ff) and ff<f:
                u,r,J,fr,f=vtemp,rr,JJ,ffr,ff
                lam=max(lam/3,1e-14)
                ok=True
                break
            lam*=5
        if not ok:break
    return decode(orbits,u),float(np.linalg.norm(fr)),float(np.abs(fr).max()),history,calls

def serialize(orbits):
    return [dict(kind=o.kind,params=o.params.tolist(),weight=float(o.weight)) for o in orbits]

def check(orbits):
    X,W=bs.expand(orbits)
    m=dict(N=len(W),expected=sum(bs.TYPES[o.kind][2] for o in orbits),moment=atlas.moment_residual("ball",d,X,W),orth=all_harmonic(X,W),margin=atlas.margin("ball",X),minw=float(W.min()),sum=float(W.sum()),nearest=float(cKDTree(X).query(X,k=2)[0][:,1].min()),unique=len(np.unique(X,axis=0)),symmetry=atlas.rule_symmetry_key(dict(domain="ball",nodes=X,weights=W)))
    return m,X,W


def mass(o):return o.weight*bs.TYPES[o.kind][2]
def representative(o):return np.sort(np.abs(o._abc(o.params)))[::-1]
def demotions(o):
    a,b,c=representative(o);N=bs.TYPES[o.kind][2]
    choices=[("center",[]),("axis",[a]),("aaz",[(a+b)/2]),("aaa",[(a+b+c)/3]),("abz",[a,b]),("aab",[(a+b)/2,c]),("aab",[(b+c)/2,a])]
    ret=[]
    for kind,p in choices:
        n=bs.TYPES[kind][2]
        if n>=N:continue
        cand=bs.Orbit(kind,p,mass(o)/n)
        c0=representative(cand);dist=float(np.linalg.norm(c0-[a,b,c]))
        if np.linalg.norm(c0)>=1:continue
        ret.append((dist,N-n,cand))
    return ret

def rank_moves(z):
    u=pack(z);r,J,_=res_jac(z,u);R=len(z)
    F,_=averaged_fast(np.array([o._abc(o.params) for o in z]))
    A0=F;sz=np.array([bs.TYPES[o.kind][2] for o in z])
    weights=np.array([mass(o) for o in z]);b=A0*weights
    scale=1/np.maximum(np.linalg.norm(J,axis=0),.02);A=J*scale
    H=A@A.T+1e-10*np.eye(K)
    factor=cho_factor(H,lower=True)
    Y=cho_solve(factor,b);D=scale[:,None]*(A.T@Y)
    rem=sorted((np.linalg.norm(D[:,j])/math.sqrt(sz[j]),j,None,sz[j]) for j in range(R))
    moves=[];b=[];meta=[]
    for i,o in enumerate(z):
      for dist,savings,cand in demotions(o):
        if savings<4:continue
        meta.append((i,cand,savings))
    Fnew,_=averaged_fast(np.array([t[1]._abc(t[1].params) for t in meta]))
    B=(Fnew-F[:,[t[0] for t in meta]])*weights[[t[0] for t in meta]]
    Y=cho_solve(factor,B);D=scale[:,None]*(A.T@Y)
    moves=[(np.linalg.norm(D[:,j])/math.sqrt(t[2]),*t) for j,t in enumerate(meta)]
    return sorted(rem+moves,key=lambda x:x[0])

def ok(z):
    X,W=bs.expand(z)
    nearest=float(cKDTree(X).query(X,k=2)[0][:,1].min())
    return len(W)==sum(bs.TYPES[o.kind][2] for o in z) and nearest>1e-5 and np.linalg.norm(X,axis=1).max()<1 and W.min()>0

def remove(z,i,cand=None):
    if cand is None:return z[:i]+z[i+1:]
    return z[:i]+[cand]+z[i+1:]


def moves_new(z):
    u=pack(z);r,J,_=res_jac(z,u);R=len(z)
    X=np.array([o._abc(o.params) for o in z]);F,_=averaged_fast(X)
    weights=np.array([mass(o) for o in z]);sz=[bs.TYPES[o.kind][2] for o in z]
    scale=1/np.maximum(np.linalg.norm(J,axis=0),.02);A=J*scale
    H=A@A.T+1e-10*np.eye(K)
    factor=cho_factor(H,lower=True)
    invA=cho_solve(factor,A)
    meta=[];i0=R;indices=[]
    for i,o in enumerate(z):
        n=len(o.params);indices.append([i]+list(range(i0,i0+n)));i0+=n
    for i,o in enumerate(z):
        meta.append((i,None,sz[i],None))
        for dist,savings,cand in demotions(o):
            if savings>=4:meta.append((i,cand,savings,None))
    # Merges into an adjacent orbit, canonical position moved to mass-weighted centroid.
    rep=np.array([representative(o) for o in z]);near=cKDTree(rep).query(rep,k=5)[1]
    for i,o in enumerate(z):
      for j in near[i,1:]:
        if i==j:continue
        n=sz[j];a,b,c=(weights[i]*rep[i]+weights[j]*rep[j])/(weights[i]+weights[j])
        kind=z[j].kind
        if kind=='center':params=[]
        elif kind=='axis':params=[a]
        elif kind=='aaz':params=[(a+b)/2]
        elif kind=='aaa':params=[(a+b+c)/3]
        elif kind=='abz':params=[a,b]
        elif kind=='abc':params=[a,b,c]
        elif abs(rep[j,0]-rep[j,1])<1e-10:params=[(a+b)/2,c]
        else:params=[(b+c)/2,a]
        cand=bs.Orbit(kind,params,(weights[i]+weights[j])/n)
        if np.linalg.norm(cand._abc(cand.params))>=1:continue
        meta.append((i,cand,sz[i],int(j)))
    vals=[];pos=[]
    for k,(i,cand,savings,j) in enumerate(meta):
      if cand is not None:vals.append(cand._abc(cand.params));pos.append(k)
    ff,_=averaged_fast(np.asarray(vals))
    B=-F[:,[a[0] for a in meta]]*weights[[a[0] for a in meta]]
    for k,(i,cand,savings,j) in enumerate(meta):
      if j is not None:B[:,k]-=weights[j]*F[:,j]
    B[:,pos]+=ff*np.array([mass(meta[k][1]) for k in pos])
    invB=cho_solve(factor,B)
    ranked=[]
    for k,(i,cand,savings,j) in enumerate(meta):
      # For removal / merge, estimate required correction in remaining variables.
      # For demotion, approximate reduced freedom by dropping one coordinate 
      # only: exact replacement will be reoptimized by the nonlinear solver.
      cols=indices[i] if cand is None or j is not None else []
      y=invB[:,k]
      if cols:
        U=A[:,cols];V=invA[:,cols]
        T=np.eye(len(cols))-U.T@V
        try:y=y+V@np.linalg.solve(T,U.T@y)
        except np.linalg.LinAlgError:continue
      step=scale*(A.T@y);step[cols]=0.
      score=np.linalg.norm(step)/np.sqrt(savings)
      ranked.append((float(score),k,i,cand,savings,j))
    return sorted(ranked,key=lambda a:a[0])

def constraint_moves(z):
    u=pack(z);r,J,_=res_jac(z,u);R=len(z)
    scale=1/np.maximum(np.linalg.norm(J,axis=0),.02);A=J*scale
    H=A@A.T+1e-12*np.eye(K)
    factor=cho_factor(H,lower=True)
    invA=cho_solve(factor,A)
    P=np.eye(len(u))-A.T@invA
    moves=[];i0=R
    for i,o in enumerate(z):
      n=len(o.params);vals=u[i0:i0+n]
      kinds=[]
      if n==0:continue
      if o.kind=='abc':
        kinds.extend([(j,None,'abz',24) for j in range(3)])
        kinds.extend([(a,b,'aab',24) for a,b in itertools.combinations(range(3),2)])
      elif o.kind=='aab':kinds=[(0,None,'axis',18),(1,None,'aaz',12),(0,1,'aaa',16)]
      elif o.kind=='abz':kinds=[(0,None,'axis',18),(1,None,'axis',18),(0,1,'aaz',12)]
      elif o.kind=='aaz':kinds=[(0,None,'center',11)]
      elif o.kind=='aaa':kinds=[(0,None,'center',7)]
      elif o.kind=='axis':kinds=[(0,None,'center',5)]
      for a,b,kind,sav in kinds:
        if kind=='center' and any(o.kind=='center' for o in z):continue
        c=np.zeros(len(u));c[i0+a]=1.
        if b is not None:c[i0+b]=-np.sign(vals[a]*vals[b])
        v=c*scale;dd=v@P@v;gap=c@u
        if dd<=0:continue
        score=abs(gap)/(np.sqrt(dd)*np.sqrt(sav))
        moves.append((score,i,kind,sav,c,gap,a,b))
      i0+=n
    return sorted(moves,key=lambda x:x[0])
def demote_actual(o,kind):
    a,b,c=np.sort(np.abs(o._abc(o.params)))[::-1]
    if kind=='center':p=[]
    elif kind=='axis':p=[a]
    elif kind=='aaz':p=[(a+b)/2]
    elif kind=='aaa':p=[(a+b+c)/3]
    elif kind=='abz':p=[a,b]
    elif abs(a-b)<abs(b-c):p=[(a+b)/2,c]
    else:p=[(b+c)/2,a]
    return bs.Orbit(kind,p,mass(o)/bs.TYPES[kind][2])


def fit(orbits,label,iterations=100,linear=None):
    trial,err,maxval,_,_=solve(orbits,label,iterations,float("inf"),linear=linear)
    if (linear is None and (err>8e-13 or maxval>1e-13)) or (linear is not None and err>1e-11):
        raise RuntimeError(f"{label}: failed residual {err}, {maxval}")
    return trial

def replay(z,target=6087):
    """Replay the actual successful reductions, avoiding time-based branch choices."""
    count=lambda a:sum(bs.TYPES[o.kind][2] for o in a)
    if count(z)!=6292:raise ValueError("the replay expects the pinned 6292-point source")
    for N in [6286,6262,6256,6232,6214,6206,6188,6182]:
        score,i,cand,savings=rank_moves(z)[0]
        if count(z)-savings!=N:raise RuntimeError("unexpected first-ranked direct move")
        z=fit(remove(z,i,cand),f"direct-{N}")
        if not ok(z):raise RuntimeError(f"invalid {N}-point candidate")
        if N<=target:return z
    _,_,i,cand,sav,j=moves_new(z)[0]
    assert (i,sav,j)==(88,24,62)
    z=fit([cand if k==j else o for k,o in enumerate(z) if k!=i],"merge-6158")
    if target>=6158:return z
    for i,kind,a,b,N in [(185,"axis",0,None,6140),(185,"center",0,None,6135),(123,"axis",0,None,6117),(178,"axis",0,None,6099),(33,"aaz",1,None,6087)]:
        choice=next(v for v in constraint_moves(z) if (v[1],v[2],v[6],v[7])==(i,kind,a,b))
        _,i,kind,sav,c,gap,_,_=choice
        for frac in [0.8,0.6,0.4,0.2,0.1,0.03,0.005,0.]:
            z=fit(z,f"constraint-{N}-{frac}",55,linear=(c,gap*frac))
        z=fit(remove(z,i,demote_actual(z[i],kind)),f"demote-{N}",50)
        if count(z)!=N or not ok(z):raise RuntimeError(f"invalid {N}-point candidate")
        if N<=target:return z
    return z

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True,help="proven Atlas q51/6292 octahedral rule")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--target",type=int,default=6087,choices=[6286,6262,6256,6232,6214,6206,6188,6182,6158,6140,6135,6117,6099,6087])
    a=parser.parse_args()
    source=json.loads(a.source.read_text())
    points=np.array(source["nodes"],dtype=float)
    if source.get("degree")!=51 or source.get("domain")!="ball" or source.get("points")!=6292:raise ValueError("wrong source rule")
    z=bs.orbits_of(points[:,:3],points[:,3])
    z=replay(z,a.target);X,W=bs.expand(z);N=len(W)
    if N!=a.target:raise RuntimeError("unexpected final node count")
    assert ok(z)
    rule_id=f"CA-B3-51-{N}-PI-MPC"
    rule=dict(id=rule_id,family="minimal_pointcount_for_degree_n_PI",domain="ball",dimension=3,degree=51,points=N,quality="PI",origin="found",status="proposed",symmetry="full",author="OpenAI (AI-assisted)",method="Analytic harmonic warm-start O_h orbit deletion, merge and constrained continuation (ball_harmonic_warm_reduce.py).",reproduce=dict(script="code/ball_harmonic_warm_reduce.py",seed=20261227,command=f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/ball_harmonic_warm_reduce.py --source {a.source} --out {a.out} --target {N}"),nodes=X.tolist(),weights=W.tolist())
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/(rule_id+".json");path.write_text(dumps_rule(rule))
    print(path,flush=True)
if __name__=="__main__":main()
