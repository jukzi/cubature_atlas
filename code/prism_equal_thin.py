"""Balanced warm thinning and analytic Dubiner--Legendre Newton for prism EQW."""
import argparse
import shlex
import time
from pathlib import Path
import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
import build_atlas as atlas
from rule_io import load_rule, write_rule
from search_memory import dense_element_budget

@njit(cache=True)
def basis_kernel(X, degree, rows, scales, jacobian):
    # Homogeneous Legendre factors avoid singular collapsed-vertex division.
    M, N = len(rows), len(X)
    F = np.empty((N,M))
    J = np.empty((N*3,M)) if jacobian else np.empty((0,0))
    for n in range(N):
        x,y,z = X[n]
        h = 1-y
        u = 2*x-h
        Q = np.empty(degree+1)
        Qx = np.zeros(degree+1)
        Qy = np.zeros(degree+1)
        L = np.empty(degree+1)
        Lz = np.zeros(degree+1)
        Q[0] = L[0] = 1
        Q[1],Qx[1],Qy[1] = u,2.,1.
        L[1],Lz[1] = z,1.
        for i in range(1,degree):
            a,b = (2*i+1)/(i+1), i/(i+1)
            Q[i+1] = a*u*Q[i]-b*h*h*Q[i-1]
            Qx[i+1] = a*(2*Q[i]+u*Qx[i])-b*h*h*Qx[i-1]
            Qy[i+1] = a*(Q[i]+u*Qy[i])+b*(2*h*Q[i-1]-h*h*Qy[i-1])
            L[i+1] = a*z*L[i]-b*L[i-1]
            Lz[i+1] = a*(L[i]+z*Lz[i])-b*Lz[i-1]
        R = np.empty((degree+1,degree+1))
        Ry = np.empty((degree+1,degree+1))
        for i in range(degree+1):
            a = 2*i+1
            R[i,0],Ry[i,0] = 1.,0.
            if i<degree:
                R[i,1],Ry[i,1] = (a+2)*y-1,a+2
            for j in range(1,degree-i):
                den = 2*(j+1)*(j+a+1)*(2*j+a)
                t = (2*j+a+2)*(2*j+a)
                c = (2*j+a+1)/den
                v = t*(2*y-1)+a*a
                b = 2*(j+a)*j*(2*j+a+2)/den
                R[i,j+1] = c*v*R[i,j]-b*R[i,j-1]
                Ry[i,j+1] = c*(2*t*R[i,j]+v*Ry[i,j])-b*Ry[i,j-1]
        for m in range(M):
            i,j,k = rows[m]
            fac = scales[m]
            F[n,m] = fac*Q[i]*R[i,j]*L[k]
            if jacobian:
                J[3*n,m] = fac*Qx[i]*R[i,j]*L[k]
                J[3*n+1,m] = fac*(Qy[i]*R[i,j]+Q[i]*Ry[i,j])*L[k]
                J[3*n+2,m] = fac*Q[i]*R[i,j]*Lz[k]
    return F,J


def encode(X):
    Y = X.copy()
    Y[:,0] /= 1-Y[:,1]
    Y[:,2] = (1+Y[:,2])/2
    return np.arccos(np.clip(1-2*Y,-1,1))


def decode(p):
    u,v,w = ((1-np.cos(p))/2).T
    return np.column_stack(((1-v)*u,v,2*w-1))


class System:
    def __init__(self, degree):
        self.degree = degree
        self.rows = np.array([(i,j,k) for i in range(degree+1) for j in range(degree+1-i)
                              for k in range(degree+1-i-j) if i+j+k])
        self.scales = np.sqrt((2*self.rows[:,0]+1)*(self.rows[:,0]+self.rows[:,1]+1)*(2*self.rows[:,2]+1))

    def eval(self, p, jac=False):
        X = decode(p)
        F,J = basis_kernel(X,self.degree,self.rows,self.scales,jac)
        if jac:
            u,v,w = ((1-np.cos(p))/2).T
            sin = np.sin(p)
            a,b,c = J[0::3],J[1::3],J[2::3]
            b *= .5*sin[:,1,None]
            b -= a*(.5*u*sin[:,1])[:,None]
            a *= (.5*(1-v)*sin[:,0])[:,None]
            c *= sin[:,2,None]
        return F,J


def separation_terms(p, goal, jacobian):
    """Zero-at-feasibility pair-spacing hinge in the positive-angle chart."""
    X = decode(p)
    pairs = cKDTree(X).query_pairs(goal, output_type='ndarray') if goal else np.empty((0,2),dtype=int)
    if not len(pairs):
        return np.empty(0), np.empty((3*len(p),0))
    i,j = pairs.T
    diff = X[i]-X[j]
    distance = np.linalg.norm(diff,axis=1)
    r = .1*(goal-distance)
    if not jacobian:
        return r,None
    direction = diff/np.maximum(distance,1e-100)[:,None]
    u,v,w = ((1-np.cos(p))/2).T
    sine = np.sin(p)
    if 3*len(p)*len(pairs)>dense_element_budget(copies=5):
        raise MemoryError('spacing hinge exceeds available-memory budget')
    D = np.empty((3*len(p),len(pairs)))
    D.fill(0.)
    columns = np.arange(len(pairs))
    for ids,sign in ((i,-.1),(j,.1)):
        D[3*ids,columns] = sign*direction[:,0]*.5*(1-v[ids])*sine[ids,0]
        D[3*ids+1,columns] = sign*(direction[:,1]-u[ids]*direction[:,0])*.5*sine[ids,1]
        D[3*ids+2,columns] = sign*direction[:,2]*sine[ids,2]
    return r,D


def fit(sys,p,fixed_moment,fixed_mass,deadline,iterations=400,separation=0.):
    n = len(p)
    mass = n+fixed_mass
    if len(sys.rows)*(3*n+len(sys.rows))>dense_element_budget(copies=5):
        raise MemoryError('dense Newton system exceeds available-memory budget')
    p = p.copy().clip(.003,np.pi-.003)
    damping = 1e-4
    for it in range(iterations):
        F,J = sys.eval(p,True)
        r = (F.sum(0)+fixed_moment)/mass
        J /= mass
        if separation:
            g,G = separation_terms(p,separation,True)
            if len(g):
                if (len(r)+len(g))*(3*n+len(r)+len(g))>dense_element_budget(copies=5):
                    raise MemoryError('augmented Newton system exceeds available-memory budget')
                r = np.r_[r,g]
                J = np.column_stack((J,G))
        e = np.max(abs(r))
        if it%20==0:
            print('Newton',it,'residual',e,flush=True)
        if e < 2e-14 or time.monotonic() >= deadline:
            return p,e
        scale = 1/np.maximum(np.linalg.norm(J,axis=1),.001)
        J *= scale[:,None]
        H = J.T@J
        diag = np.trace(H)/len(H)
        cost = r@r
        for _ in range(10):
            if time.monotonic() >= deadline:
                return p,e
            try:
                step = -(J@cho_solve(cho_factor(H+damping*diag*np.eye(len(H)),lower=True),r))*scale
            except np.linalg.LinAlgError:
                damping *= 5
                continue
            # A clipped boundary variable must not consume the Newton
            # correction. Re-solve with the outward active columns fixed.
            flat = p.ravel()
            blocked = ((flat <= .003+1e-12)&(step < 0)) | ((flat >= np.pi-.003-1e-12)&(step > 0))
            if np.any(blocked) and np.linalg.norm(step[blocked]) > .01*np.linalg.norm(step):
                active = J.copy()
                active[blocked] = 0
                try:
                    step = -(active@cho_solve(cho_factor(active.T@active+damping*diag*np.eye(len(H)),lower=True),r))*scale
                except np.linalg.LinAlgError:
                    pass
            step = step.reshape(p.shape)
            q = (p+step*min(1.,.5/max(1e-100,np.max(abs(step))))).clip(.003,np.pi-.003)
            rr = (sys.eval(q)[0].sum(0)+fixed_moment)/mass
            if separation:
                g,_ = separation_terms(q,separation,False)
                rr = np.r_[rr,g]
            if rr@rr < cost:
                p = q
                damping = max(1e-14,damping/4)
                break
            damping *= 5
        else:
            return p,e
    rr = (sys.eval(p)[0].sum(0)+fixed_moment)/mass
    if separation:
        g,_=separation_terms(p,separation,False)
        rr=np.r_[rr,g]
    return p,float(np.max(abs(rr)))


def keep_indices(F, target, rng, points=None):
    remain = np.ones(len(F),dtype=bool)
    total = F.sum(0)
    norm = np.sum(F*F,axis=1)
    for _ in range(len(F)-target):
        score = norm-2*(F@total)+.02*norm.mean()*rng.random(len(F))
        score[~remain] = np.inf
        if points is not None:
            # Remove one of a near pair, but balance the moment loss among
            # a small group of closest sites instead of selecting blindly.
            indices = np.flatnonzero(remain)
            distance = cKDTree(points[indices]).query(points[indices], k=2)[0][:,1]
            pool = indices[np.argpartition(distance, min(31,len(indices)-1))[:32]]
            i = int(pool[np.argmin(score[pool])])
        else:
            i = int(score.argmin())
        remain[i]=False
        total -= F[i]
    return remain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--degree',required=True,type=int)
    parser.add_argument('--target',required=True,type=int)
    parser.add_argument('--stride',default=80,type=int)
    parser.add_argument('--seconds',default=240,type=int)
    parser.add_argument('--seed',default=52116,type=int)
    parser.add_argument('--nearest',action='store_true',help='prioritize geometrically close sites for deletion')
    parser.add_argument('--separation',default=0.,type=float,help='optional zero-at-feasibility spacing hinge')
    parser.add_argument('--stage-seconds',type=int,default=30,help='per-stage Newton deadline; larger degrees benefit from more time')
    parser.add_argument('--out',required=True,type=Path)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    src = load_rule(a.source)
    if a.degree < 1 or a.target < 1 or a.stride < 1 or a.seconds < 1 or a.stage_seconds < 1 or a.separation < 0:
        parser.error('positive degree, target, stride and seconds; nonnegative separation required')
    if src.get('domain') != 'prism' or src.get('degree',0) < a.degree or src.get('family') != 'equal_weights':
        parser.error('expected an equal-weight prism source of sufficient degree')
    sys = System(a.degree)
    p = encode(np.array(src['nodes']))
    rng = np.random.default_rng(a.seed)
    end = time.monotonic()+a.seconds
    stride = a.stride
    for _ in range(1000):
        if time.monotonic() >= end or len(p) <= a.target:
            break
        F,_ = sys.eval(p)
        n = len(p)
        target = max(a.target,n-stride)
        keep = keep_indices(F,target,rng,decode(p) if a.nearest else None)
        removed = F[~keep].sum(0)
        q = p[keep]
        q,e = fit(sys,q,removed*0,0,min(end,time.monotonic()+a.stage_seconds),separation=a.separation)
        print('direct',target,e,flush=True)
        if e>1e-12 and end-time.monotonic()>10:
            q = p[keep].copy()
            for alpha in (.25,.5,.75,1.):
                q,e = fit(sys,q,(1-alpha)*removed,(1-alpha)*(n-target),
                          min(end,time.monotonic()+a.stage_seconds),separation=a.separation)
                print('fade',target,alpha,e,flush=True)
                if e>1e-10:
                    break
        X = decode(q)
        W = np.full(len(q),1/len(q))
        sep = cKDTree(X).query(X,k=2)[0][:,1].min()
        margin = atlas.margin('prism',X)
        if e<=1e-12 and sep>1e-5 and margin>0:
            residual=atlas.moment_residual('prism',a.degree,X,W)
            if residual<1e-13:
                p=q
                rid=f'CA-W3-{a.degree:02d}-{len(q)}-PI-EQW'
                prior=src.get('reproduce',{})
                command=prior.get('command','')+' && python code/prism_equal_thin.py '+shlex.join(__import__('sys').argv[1:])
                rec=dict(id=rid,domain='prism',family='equal_weights',dimension=3,degree=a.degree,points=len(q),quality='PI',origin='found',status='proposed',author='ChatGPT (AI-assisted)',method=f'Warm balanced moment thinning (nearest={a.nearest}), analytic homogeneous Dubiner-Legendre derivatives, active-boundary damped Newton and mass-fade continuation, spacing hinge {a.separation:g}; '+src.get('method',''),reproduce=dict(script='code/prism_equal_thin.py',seed=prior.get('seed',a.seed),command=command),nodes=X.tolist(),weights=W.tolist())
                write_rule(a.out/(rid+'.json'),rec)
                print('ACCEPT',rid,e,residual,margin,sep,flush=True)
                continue
        print('miss',target,e,margin,sep,flush=True)
        stride//=2
        if stride<1:
            break
    print('finished',a.degree,'best',len(p),flush=True)

if __name__=='__main__':
    main()
