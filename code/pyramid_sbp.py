"""Positive fully symmetric pyramid cubature with exact rules on all five faces.

Start with a collapsed Lobatto lattice (no zero-mass apex); simultaneously
retain feasible volume and face moments while deleting complete C4v orbits.
Face weights are independent of the volume weights.
"""
import argparse
import itertools
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.special import eval_jacobi, eval_legendre, roots_jacobi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import boundary_check as bc
from rule_io import load_rule, write_rule
from search_memory import dense_element_budget


def lobatto(m):
    return np.r_[-1., roots_jacobi(m - 2, 1, 1)[0] if m > 2 else [], 1.]


def orbit(u, v, z):
    a, b = (1-z)*u, (1-z)*v
    return np.array(sorted({(s*x, t*y, z) for x, y in ((a,b),(b,a))
                            for s,t in itertools.product((-1,1), repeat=2)}))


def lattice(n):
    face = bc.facet_degree("triangle", n)
    # Horizontal integrates the side polynomial through face degree.
    # Vertical includes the squared volume and linear side Jacobians.
    h = (max(n, face)+4)//2
    m = (max(n+2, face+1)+4)//2
    a = lobatto(h)
    a = np.unique(np.round(np.abs(a), 15))
    heights = (lobatto(m)[:-1]+1)/2
    return [orbit(u,v,z) for z in heights for i,u in enumerate(a) for v in a[:i+1]]


def compact_face_lattice(n, edge=False):
    """Reuse compact symmetric face nodes when a matching stored rule exists."""
    def face(domain, degree):
        folder = ROOT / "rules/atlas/sym/PI" / domain
        candidates = []
        for path in folder.glob("CA-*.json"):
            fields = path.stem.split("-")
            if int(fields[2]) >= degree and path.with_suffix(".proof").is_file():
                candidates.append((int(fields[3]),int(fields[2]),path))
        for _,_,path in sorted(candidates):
            data = load_rule(path)
            if data.get("status") == "proven" and data.get("symmetry") == "full":
                return np.array(data["nodes"])
        return None

    base = face("square", n)
    side = face("triangle", bc.facet_degree("triangle",n))
    if edge and n<=3:
        # Degree-four triangular trace: edge midpoints, centroid, and the
        # three permutations of (1/9,1/9,7/9). All trace weights are positive.
        side = np.array(sorted(set(itertools.permutations((0.,.5,.5))) |
                               set(itertools.permutations((1/9,1/9,7/9))) |
                               {(1/3,1/3,1/3)}))[:,:2]
        base = np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1]])
    if base is None or side is None:
        return None
    O = {}
    def add(u,v,z):
        u,v = sorted((abs(u),abs(v)),reverse=True)
        if abs(u-v)<1e-12:
            v = u
        if v<1e-12:
            v = 0.
        if abs(u-1)<1e-12:
            u = 1.
        if abs(v-1)<1e-12:
            v = 1.
        key = tuple(np.round([u,v,z],12))
        if key not in O:
            O[key] = orbit(u,v,z)
    for x,y in base:
        add(x,y,0.)
    for a,z in side:
        if z>=1-1e-12:
            # Compact PI face rules need not contain the apex.
            continue
        add(1.,2*a/(1-z)-1,z)
    # Interior Gaussian and staggered lattices support the volume fit.
    m = (n+3)//2
    uv = np.polynomial.legendre.leggauss(m+1)[0]
    h = (roots_jacobi(m+1,2,0)[0]+1)/2
    for z in h:
        for u,v in itertools.product(uv,repeat=2):
            add(u,v,z)
    for z in (lobatto(m+2)[1:-1]+1)/2:
        for u,v in itertools.product(lobatto(m+2)[1:-1],repeat=2):
            add(u,v,z)
    return list(O.values())


def volume_matrix(n, O):
    X = np.vstack(O)
    x,y,z = X.T
    s = 1-z
    u, v = x/s, y/s
    starts = np.r_[0,np.cumsum([len(o) for o in O])[:-1]]
    sizes = np.array([len(o) for o in O])
    rows = []
    for i in range(0,n+1,2):
        for j in range(0,min(i,n-i)+1,2):
            h = .5*(eval_legendre(i,u)*eval_legendre(j,v)+eval_legendre(j,u)*eval_legendre(i,v))*s**(i+j)
            for k in range(n-i-j+1):
                f = h * eval_jacobi(k,2*(i+j)+2,0,2*z-1)
                # Independent invariant polynomial moments, normalized for conditioning.
                scale = np.sqrt((2*i+1)*(2*j+1)*(2*k+2*(i+j)+3)/3)
                rows.append(scale*np.add.reduceat(f,starts)/sizes)
    A = np.array(rows)
    b = np.zeros(len(A))
    b[0] = 1.
    return A,b


def facet_matrix(n, O, side):
    kind = "simplex" if side else "box"
    if side:
        degree = bc.facet_degree("triangle", n)
    else:
        degree = n
    # Each complete volume orbit induces a symmetric trace on a
    # representative face. All other side faces are its C4v images.
    columns = []
    active = []
    normals, rhs = bc._norms_and_rhs(kind, 2, degree)
    volume = .5 if side else 4.
    for i, points in enumerate(O):
        if side:
            P = points[np.abs(points[:,0]+points[:,2]-1)<=bc.TOL]
            P = np.c_[(P[:,1]+1-P[:,2])/2, P[:,2]]
        else:
            P = points[np.abs(points[:,2])<=bc.TOL][:,:2]
        if len(P):
            active.append(i)
            columns.append(bc._basis(kind,2,degree,P).mean(axis=1)/normals*volume)
    return np.array(active,dtype=int), np.array(columns).T, rhs


def positive_mass(A,b):
    # Maximize the minimum orbit mass, not merely nonnegative feasibility.
    m = A.shape[1]
    if not m:
        return None
    fit = linprog(np.r_[np.zeros(m),-1.], A_ub=np.c_[-np.eye(m),np.ones(m)],
                  b_ub=np.zeros(m), A_eq=np.c_[A,np.zeros(len(b))], b_eq=b,
                  bounds=(0,None), method="highs",
                  options={"primal_feasibility_tolerance":1e-10,"dual_feasibility_tolerance":1e-10})
    if not fit.success or fit.x[-1] < 1e-10/m:
        return None
    w = fit.x[:-1]
    w += np.linalg.lstsq(A,b-A@w,rcond=None)[0]
    if min(w)<=1e-12/m or np.max(np.abs(A@w-b))>3e-12:
        return None
    return w


def compact(n, O, seed, seconds):
    A,b = volume_matrix(n,O)
    faces = [facet_matrix(n,O,side) for side in (False,True)]
    rng = np.random.default_rng(seed)
    stop = time.monotonic()+seconds

    def solve(ids):
        for idx,F,g in faces:
            keep = np.isin(idx,ids)
            if positive_mass(F[:,keep],g) is None:
                return None
        return positive_mass(A[:,ids],b)

    ids = np.arange(len(O))
    w = solve(ids)
    if w is None:
        return None
    while time.monotonic()<stop:
        # Prefer large orbits and weak masses, randomized for independent restarts.
        score = np.array([w[j]/len(O[i])**2 for j,i in enumerate(ids)])
        order = np.argsort(score*rng.uniform(.7,1.3,len(score)))
        for j in order:
            if time.monotonic()>=stop:
                break
            reduced = np.delete(ids,j)
            fit = solve(reduced)
            if fit is not None:
                ids,w = reduced,fit
                break
        else:
            break
        if time.monotonic()>=stop:
            break
    X = np.vstack([O[i] for i in ids])
    W = np.concatenate([np.full(len(O[i]),4./3.*m/len(O[i])) for i,m in zip(ids,w)])
    if not bc.is_boundary_collocated("pyramid",X,W,n,"full"):
        return None
    return X,W


def search(n,seed=42,seconds=60,tries=3):
    if n==1:
        # Side triangles carry their degree-2 edge-midpoint rule.
        # Both D4 orbits carry equal volume mass and integrate the centroid.
        X = np.vstack([orbit(1,0,0),orbit(1,1,.5)])
        W = np.full(8,1/6)
        best = X,W
    elif n==2:
        # Both sets of edge midpoints plus the base centroid and
        # one axial point. The base trace has degree two as well.
        X = np.vstack([orbit(1,0,0),orbit(1,1,.5),orbit(0,0,0),orbit(0,0,.25)])
        W = 4/3*np.repeat([1/16,3/40,1/20,2/5],[4,4,1,1])
        best = X,W
    else:
        best = None
    # Bound principal dense workspace using available memory, not a degree cap.
    h = (max(n,bc.facet_degree("triangle",n))+4)//2
    m = (max(n+2,bc.facet_degree("triangle",n)+1)+4)//2
    if ((n+1)*(n+2)*(n+3)//6)*h*h*m > dense_element_budget():
        return best
    O = lattice(n)
    face_start = compact_face_lattice(n)
    grids = [O] if face_start is None else [face_start,O]
    if n<=3:
        grids.insert(0,compact_face_lattice(n,edge=True))
    deadline = time.monotonic()+seconds
    for attempt in range(tries):
        remain = deadline-time.monotonic()
        if remain<=0:
            break
        candidate = compact(n,grids[attempt%len(grids)],seed+attempt,remain/(tries-attempt))
        if candidate is not None and (best is None or len(candidate[1])<len(best[1])):
            best = candidate
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree",type=int,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--seconds",type=float,default=60)
    parser.add_argument("--tries",type=int,default=3)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = search(args.degree,args.seed,args.seconds,args.tries)
    if result is None:
        print("No positive collocated pyramid lattice reduction found.")
        return
    X,W = result
    n = args.degree
    rid = f"CA-P3-{n:02d}-{len(W)}-PI-SBP"
    data = dict(id=rid,family="boundary_collocated",domain="pyramid",dimension=3,degree=n,
                points=len(W),quality="PI",status="proposed",symmetry="full",origin="found",
                author="Cubature Atlas numerical search",
                method="C4v edge-midpoint or compact face/lattice orbit construction and reduction, requiring positive volume weights and separate positive degree-exact rules on the square base and four triangular sides.",
                reproduce=dict(script="code/pyramid_sbp.py",seed=args.seed,
                               command=f"python code/pyramid_sbp.py --degree {n} --seed {args.seed} --tries {args.tries} --seconds {args.seconds} --out results"),
                nodes=X.tolist(),weights=W.tolist())
    args.out.mkdir(parents=True,exist_ok=True)
    write_rule(args.out/(rid+".json"),data)
    print(rid)


if __name__=="__main__":
    main()
