"""Equal-weight cubature on the shell and torus using antipodal pairs.

The theoretical density is constant on the torus surface only, so only torus
equal-weight nodes also satisfy theoretical_weights (not on the shell).
"""
import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import write_rule


def basis(domain,n):
    # Odd moments vanish on antipodal pairs. Torus eliminates z^4 by
    # its quartic defining equation, so the remaining equations are independent.
    E = np.array([a for a in interp.indices(n,3)
                  if sum(a)%2==0 and (domain!="torus" or a[2]<4)])
    Q,V = interp.general_reference_rule(domain,n)
    scale = np.array([3.,3.,1.]) if domain=="torus" else np.ones(3)
    Q = Q/scale
    B = np.prod(Q[None,:,:]**E[:,None,:],axis=2)
    W = V/atlas.VOL[domain]
    R = qr((B*np.sqrt(W)[None,:]).T,mode="economic")[1]
    ref = B@W
    return E,scale,R,ref


def torus_basis(n):
    """Stable Fourier representation of the restricted polynomial space.

    In angular mode m, set p = m % 2. The old meridian basis
    rho**(m+2*k)*sin(v)**c (c < 4, c % 2 = p) spans precisely
    rho**m*sin(v)**p times polynomials in rho of degree 2*K,
    K = floor((n-m-p)/2): sin(v)**2 = -rho**2 + 4*rho - 3
    makes each missing odd power available. Chebyshev polynomials in
    cos(v) = rho-2 give that same span without near-dependent powers.
    Orthogonalize each block in the physical surface measure.
    """
    L = 8*n+16
    v = 2*np.pi*np.arange(L)/L
    rho = 2+np.cos(v)
    weight = rho/(2*L)
    blocks = []
    for m in range(n+1):
        parity = m % 2
        K = (n-m-parity)//2
        if K < 0:
            continue
        count = 2*K+1
        factor = (rho/3)**m*np.sin(v)**parity
        B = factor[:,None]*np.polynomial.chebyshev.chebvander(np.cos(v),count-1)
        Q,R = qr(B*np.sqrt(weight[:,None]),mode="economic")
        if np.min(np.abs(np.diag(R)))<1e-13:
            raise ValueError("meridian basis lost numerical rank")
        vals = Q/np.sqrt(weight[:,None])
        F = np.fft.rfft(vals,axis=0)[:n+1]/L
        C = np.vstack([F[0].real,2*F[1:].real])
        S = np.vstack([np.zeros(count),-2*F[1:].imag])
        # Each basis function integrates to the weighted meridian mean.
        rhs = vals.T@weight if m==0 else np.zeros(count)
        blocks.append((m,C,S,rhs))
    return blocks


def torus_eval(n,p,blocks,jac=False):
    u,v = p.T
    orders = np.arange(n+1)
    theta = v[:,None]*orders
    co,si = np.cos(theta),np.sin(theta)
    res,J = [],[]
    N = len(p)
    for m,C,S,rhs in blocks:
        F = co@C+si@S
        D = (-si*orders)@C+(co*orders)@S
        if m==0:
            res.extend(F.mean(axis=0)-rhs)
            if jac:
                J.append(np.stack([np.zeros_like(D),D],axis=-1).transpose(1,0,2).reshape(len(rhs),-1)/N)
        else:
            c,s = np.sqrt(2)*np.cos(m*u),np.sqrt(2)*np.sin(m*u)
            res.extend((F*c[:,None]).mean(axis=0))
            res.extend((F*s[:,None]).mean(axis=0))
            if jac:
                J.extend([np.stack([-m*s[:,None]*F,c[:,None]*D],axis=-1).transpose(1,0,2).reshape(len(rhs),-1)/N,
                          np.stack([m*c[:,None]*F,s[:,None]*D],axis=-1).transpose(1,0,2).reshape(len(rhs),-1)/N])
    return np.vstack(J) if jac else np.array(res)


def coordinates(domain,p):
    if domain=="shell":
        r,t,u = p.T
        s,c = np.sin(t),np.cos(t)
        a,b = np.cos(u),np.sin(u)
        X = np.c_[r*s*a,r*s*b,r*c]
        grad = np.stack([np.c_[s*a,s*b,c],np.c_[r*c*a,r*c*b,-r*s],np.c_[-r*s*b,r*s*a,np.zeros(len(r))]],axis=1)
    else:
        u,v = p.T
        a,b = np.cos(u),np.sin(u)
        s,c = np.sin(v),np.cos(v)
        r = 2+c
        X = np.c_[r*a,r*b,s]
        grad = np.stack([np.c_[-r*b,r*a,np.zeros(len(r))],np.c_[-s*a,-s*b,c]],axis=1)
    return X,grad


def polish_torus(n,p):
    """Polish exact rational normalized monomial moments in extended precision.

    The Fourier fit gives a well-conditioned near root; this removes
    residual caused by sampled Fourier basis construction and float summation.
    """
    from torus_proof import moment_over_pi2
    # The redundant full system is preferable whenever it fits in half
    # available RAM; for very large degrees retain the reduced basis.
    budget = interp.memory_budget()
    need = math.comb(n+3,3)*len(p)*np.dtype(np.longdouble).itemsize*16
    full = budget is None or need <= budget
    ex = np.array([a for a in interp.indices(n,3)
                   if 0<sum(a) and sum(a)%2==0 and (full or a[2]<4)])
    scale = np.array([3,3,1],dtype=np.longdouble)
    refs = []
    for a,b,c in ex:
        m = moment_over_pi2(int(a),int(b),int(c))/8
        refs.append(np.longdouble(m.numerator)/np.longdouble(m.denominator)/3**int(a+b))
    ref = np.array(refs,dtype=np.longdouble)
    p = np.array(p,dtype=np.longdouble)
    best = None
    for _ in range(20):
        X,D = coordinates("torus",p)
        X /= scale
        D /= scale
        P = X[None,:,:]**np.arange(n+1)[:,None,None]
        parts = [P[ex[:,k],:,k] for k in range(3)]
        err = (parts[0]*parts[1]*parts[2]).mean(axis=1)-ref
        actual = np.asarray(X*scale,dtype=float)
        nodes = np.vstack([actual,-actual])
        w = np.full(len(nodes),atlas.VOL["torus"]/len(nodes))
        stock = atlas.moment_residual("torus",n,nodes,w)
        if best is None or stock<best[0]:
            best = stock,nodes
        if stock<atlas.RES_TOL*.2:
            break
        G = []
        for k in range(3):
            g = ex[:,k,None]*P[np.maximum(0,ex[:,k]-1),:,k]
            for j in range(3):
                if j!=k:
                    g *= parts[j]
            G.append(g)
        J = np.einsum("emk,mpk->emp",np.stack(G,axis=-1),D).reshape(len(ex),-1)/len(p)
        # Keep all normalized moments, not just a single quartic-reduced
        # basis. The redundant rows improve conditioning of the polish.
        Jf = np.asarray(J,dtype=float)
        row = np.linalg.norm(Jf,axis=1)
        row = np.maximum(row,1e-12)
        delta = np.linalg.lstsq(Jf/row[:,None],-np.asarray(err,dtype=float)/row,rcond=1e-14)[0]
        if np.linalg.norm(delta)>1e-3:
            break
        p += delta.reshape(p.shape)
    return best[1]


def fit(domain,n,N,seed,seconds,system):
    M = N//2
    rng = np.random.default_rng(seed)
    if domain=="shell":
        E,scale,R,ref = system
        p = np.c_[rng.uniform(.55,.95,M),
                  np.arccos(1-2*(np.arange(M)+.5)/M),
                  (np.arange(M)*np.pi*(3-np.sqrt(5))+rng.uniform(-.3,.3,M))]
        p[:,1] = np.arccos(rng.permutation(np.cos(p[:,1])))
        lb = np.tile([.500000001,1e-8,-np.inf],M)
        ub = np.tile([.999999999,np.pi-1e-8,np.inf],M)
    else:
        u = 2*np.pi*(np.arange(M)+.5)/M
        v = (rng.permutation(u)+rng.uniform(-.15,.15,M))
        # Equal-area meridian: v + sin(v)/2 is uniformly distributed.
        target = v.copy()
        for _ in range(8):
            v -= (v+.5*np.sin(v)-target)/(1+.5*np.cos(v))
        p = np.c_[u+rng.uniform(-.15,.15,M),v]
        lb = np.full(2*M,-np.inf)
        ub = np.full(2*M,np.inf)
    stop = time.monotonic()+seconds
    shape = p.shape
    last = [np.inf,None]
    def calc(flat,jac=False):
        if domain=="torus":
            value = torus_eval(n,flat.reshape(shape),system,jac)
            if not jac:
                norm = np.linalg.norm(value)
                if norm<last[0]:
                    last[:] = [norm,flat.copy()]
                if time.monotonic()>stop:
                    raise TimeoutError
            return value
        X,D = coordinates(domain,flat.reshape(shape))
        X = X/scale
        D = D/scale
        P = X[None,:,:]**np.arange(n+1)[:,None,None]
        parts = [P[E[:,k],:,k] for k in range(3)]
        B = parts[0]*parts[1]*parts[2]
        if not jac:
            value = solve_triangular(R.T,B.mean(axis=1)-ref,lower=True,check_finite=False)
            norm = np.linalg.norm(value)
            if norm<last[0]:
                last[:] = [norm,flat.copy()]
            if time.monotonic()>stop:
                raise TimeoutError
            return value
        G = []
        for k in range(3):
            g = E[:,k,None]*P[np.maximum(0,E[:,k]-1),:,k]
            for j in range(3):
                if j!=k:
                    g *= parts[j]
            G.append(g)
        J = np.einsum("emk,mpk->emp",np.stack(G,axis=-1),D).reshape(len(E),-1)/M
        return solve_triangular(R.T,J,lower=True,check_finite=False)
    try:
        least_squares(calc,p.ravel(),jac=lambda a:calc(a,True),bounds=(lb,ub),
                      max_nfev=700,ftol=1e-13,xtol=1e-13,gtol=1e-13)
    except TimeoutError:
        pass
    if last[1] is None:
        return None,last[0]
    if domain=="torus" and last[0]<=1e-8:
        X = polish_torus(n,last[1].reshape(shape))
    else:
        X,_ = coordinates(domain,last[1].reshape(shape))
        X = np.vstack([X,-X])
    W = np.full(N,atlas.VOL[domain]/N)
    raw_error = atlas.moment_residual(domain,n,X,W)
    print("  stock moment residual",format(raw_error,".3e"),flush=True)
    if raw_error>atlas.RES_TOL or last[0]>1e-10:
        return None,last[0]
    from scipy.spatial import cKDTree
    if cKDTree(X).query(X,k=2)[0][:,1].min()<1e-6 or atlas.margin(domain,X)<-atlas.INSIDE_TOL:
        return None,last[0]
    return (X,W),last[0]


def search(domain,n,seed=42,seconds=90,tries=4):
    if n==1:
        X = np.array([[.75,0,0],[-.75,0,0]]) if domain=="shell" else np.array([[3.,0,0],[-3.,0,0]])
        return X,np.full(2,atlas.VOL[domain]/2)
    budget = interp.memory_budget()
    dimension = interp.space_dimension(domain,n)
    if budget is not None and 8*dimension*max(dimension,2*(n+1)**2*(n+2))*4>budget:
        return None
    if domain=="torus":
        system = torus_basis(n)
        n_eq = sum(len(rhs)*(1 if m==0 else 2) for m,C,S,rhs in system)-1
    else:
        system = basis(domain,n)
        n_eq = len(system[0])-1
    dof = 3 if domain=="shell" else 2
    near = 2*((n_eq+dof-1)//dof)
    # Try smaller counts first, but include a modest growth ladder.
    counts = sorted(set(max(4,near+2*k) for k in range(-2,8)))
    stop = time.monotonic()+seconds
    best = None
    for attempt in range(tries):
        for N in counts:
            if time.monotonic()>=stop:
                return best
            if best is not None and N>=len(best[1]):
                continue
            result,error = fit(domain,n,N,seed+101*attempt+N,
                               min(8,max(.1,stop-time.monotonic())),system)
            print(domain,n,N,"residual",format(error,".3e"),flush=True)
            if result is not None:
                best = result
                # A higher count cannot improve this fit. Try all smaller ones
                # with fresh seeds on the following pass.
                break
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=("shell","torus"),required=True)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--tries",type=int,default=4)
    parser.add_argument("--seconds",type=float,default=90)
    parser.add_argument("--family",choices=("equal_weights","theoretical_weights"),default="equal_weights")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.family == "theoretical_weights" and args.domain != "torus":
        parser.error("the shell density is not constant; use gap_search.py shell ... TW")
    result = search(args.domain,args.degree,args.seed,args.seconds,args.tries)
    if result is None:
        return
    X,W = result
    domain,n = args.domain,args.degree
    tag = "EQW" if args.family=="equal_weights" else "TW"
    rid = f"CA-{atlas.SYM[domain]}-{n:02d}-{len(W)}-PI-{tag}"
    record = dict(id=rid,family=args.family,domain=domain,dimension=3,degree=n,points=len(W),quality="PI",
                  status="proposed",origin="found",author="Cubature Atlas numerical search",
                  symmetry=atlas.rule_symmetry_key(dict(domain=domain,nodes=X,weights=W)),
                  method="Antipodal equal-mass fit of whitened independent even polynomial moments; constrained shell or torus surface coordinates and smaller point-count trials.",
                  reproduce=dict(script="code/round_equal_search.py",seed=args.seed,
                                 command=f"python code/round_equal_search.py --domain {domain} --degree {n} --family {args.family} --seed {args.seed} --tries {args.tries} --seconds {args.seconds} --out results"),
                  nodes=X.tolist(),weights=W.tolist())
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/(rid+".json"),record)
    print(rid,flush=True)


if __name__=="__main__":
    main()
