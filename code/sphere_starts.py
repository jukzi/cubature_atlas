"""Deterministic equal-area sphere start grids, without extra dependencies."""
import math
import numpy as np
from scipy.spatial import cKDTree

N=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float)
U=np.array([[0,1,0],[0,-1,0],[-1,0,0],[1,0,0],[0,1,0],[0,1,0]],float)
V=np.array([[0,0,1],[0,0,1],[0,0,1],[0,0,1],[-1,0,0],[1,0,0]],float)


def qsc_inverse(P,face):
    """PROJ QSC inverse on one face [-1,1]^2, sphere of radius one."""
    u,v=np.asarray(P).T
    r=np.hypot(u,v)
    a=np.arctan2(v,u)
    sector=np.floor((a+np.pi/4)/(np.pi/2))
    mu=a-sector*np.pi/2
    target=np.pi/12*np.tan(mu)
    theta=np.arctan2(np.sin(target),np.cos(target)-1/np.sqrt(2))
    d=r*r*np.cos(mu)**2*(1-np.cos(theta)/np.sqrt(1+np.cos(theta)**2))
    normal=1-d
    rr=np.sqrt(np.maximum(0,d*(2-d)))
    alpha=theta+sector*np.pi/2
    return normal[:,None]*N[face]+rr[:,None]*(np.cos(alpha)[:,None]*U[face]+np.sin(alpha)[:,None]*V[face])


def lambert_half(count,seed=42):
    """Exact clipped staggered triangular lattice with target half-count."""
    rng=np.random.default_rng(seed)
    m=int(math.sqrt(count))+8
    g=np.arange(-m,m+1,dtype=float)
    options=[]
    phases=[(0,.5),(.5,0),(.5,.5),(0,0),tuple(rng.uniform(.1,.9,2))]
    for phase in phases:
        I,J=np.meshgrid(g+phase[0],g+phase[1])
        A=np.c_[(I+.5*J).ravel(),(math.sqrt(3)/2*J).ravel()]
        for asp in np.linspace(.84,1.16,65):
            Q=A*np.array([math.sqrt(asp),1/math.sqrt(asp)])
            r=np.linalg.norm(Q,axis=1)
            rs=np.sort(r)
            if rs[count]-rs[count-1]<1e-10:
                continue
            T=(rs[count]+rs[count-1])/2
            Vv=Q[r<T]*math.sqrt(2)/T
            if len(Vv)!=count:
                continue
            score=abs(math.log(asp))-.3*(rs[count]-rs[count-1])/T
            options.append((score,asp,phase,T,Vv))
    if not options:
        raise ValueError('no clipped Lambert lattice with requested count')
    _,asp,phase,T,Q=min(options,key=lambda o:o[0])
    r2=np.sum(Q*Q,axis=1)
    X=np.c_[Q*np.sqrt(1-r2[:,None]/4),1-r2/2]
    return X,dict(grid='staggered Lambert disk',step=float(math.sqrt(2)/T),aspect=float(asp),phase=list(phase),N=2*len(X))


def qsc_half(count,seed=42):
    """One rotated staggered lattice clipped to three adjacent faces."""
    h0=math.sqrt(12/(count*math.sqrt(3)/2))
    L=int(math.ceil(7/h0))+5
    G=np.array(np.meshgrid(np.arange(-L,L+1),np.arange(-L,L+1))).reshape(2,-1).T
    offsets=np.array([[0,0],[2,0],[0,2]],float)
    rng=np.random.default_rng(seed)
    phases=[(.23,.37),(.5,.5),(.11,.61),(.31,.17),(.07,.43),tuple(rng.uniform(.1,.9,2))]
    options=[]
    for theta in (.09,.17,.24,.31,.39,.48,.60,.71):
        C=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
        for factor in np.linspace(.965,1.035,15):
            h=h0*factor
            for phase in phases:
                Vv=G+phase
                Q=np.c_[Vv[:,0]+.5*Vv[:,1],math.sqrt(3)/2*Vv[:,1]]@C.T*h
                parts=[Q[np.max(abs(Q-off),axis=1)<1-1e-9]-off for off in offsets]
                counts=[len(p) for p in parts]
                if sum(counts)!=count or not all(counts):
                    continue
                score=abs(h/h0-1)+.017*np.std(counts)
                options.append((score,h,theta,phase,parts))
    if options:
        _,h,theta,phase,parts=min(options,key=lambda p:p[0])
        X=np.concatenate([qsc_inverse(p,f) for p,f in zip(parts,[0,2,4])])
        return X,dict(grid='staggered QSC net',step=h,rotation=theta,phase=list(phase),face_counts=[len(p) for p in parts],N=2*len(X))
    # Genuine QSC cell-centre fallback, explicitly retain actual count.
    m=max(1,math.ceil(math.sqrt(count/3)))
    x=(np.arange(m)+.5)*2/m-1
    p=np.array(np.meshgrid(x,x)).reshape(2,-1).T
    X=np.concatenate([qsc_inverse(p,f) for f in [0,2,4]])
    return X,dict(grid='QSC cell centres',face_cells=m,N=2*len(X))


def fibonacci_half(count,seed=42):
    i=np.arange(count)+.5
    z=i/count
    p=i*np.pi*(3-math.sqrt(5))+np.random.default_rng(seed).uniform(0,2*np.pi)
    r=np.sqrt(1-z*z)
    return np.c_[r*np.cos(p),r*np.sin(p),z],dict(grid='antipodal Fibonacci',N=2*count,seed=seed)


def healpix_half(count,seed=42):
    n=max(1,math.ceil(math.sqrt(count/6)))
    rings=[]
    for i in range(1,4*n):
        if i<n:
            r=i;z=1-r*r/(3*n*n);shift=.5
        elif i>3*n:
            r=4*n-i;z=-1+r*r/(3*n*n);shift=.5
        else:
            r=n;z=2*(2*n-i)/(3*n);shift=.5 if (i+n)%2==0 else 0.
        p=(np.arange(4*r)+shift)*np.pi/(2*r)
        rho=math.sqrt(max(0,1-z*z))
        rings.append(np.c_[rho*np.cos(p),rho*np.sin(p),np.full(4*r,z)])
    X=np.concatenate(rings)
    dist,ix=cKDTree(X).query(-X)
    assert np.max(dist)<1e-12 and np.all(ix[ix]==np.arange(len(X)))
    X=X[np.arange(len(X))<ix]
    if len(X)>count:
        # Farthest projective sampling of exact RING pairs, before fitting.
        j=int(np.random.default_rng(seed).integers(len(X)))
        keep=[j]
        score=1-abs(X@X[j])
        for _ in range(1,count):
            j=int(np.argmax(score));keep.append(j)
            score=np.minimum(score,1-abs(X@X[j]))
        X=X[keep]
        name='HEALPix RING pair subset'
    else:
        name='HEALPix RING pixel centres'
    return X,dict(grid=name,nside=n,N=2*len(X),seed=seed)

STARTS={'lambert':lambert_half,'qsc':qsc_half,'fibonacci':fibonacci_half,'healpix':healpix_half}
