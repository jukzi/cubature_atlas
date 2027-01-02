#!/usr/bin/env python3
"""Jointly fit positive, partially or fully embedded degree (d-2)/d cubature pairs.

The first S high-rule nodes also carry low weights; E extra low-only nodes
follow the high rule, for a total of H+E distinct function evaluations.
Mapped physical coordinates enforce the domain and positive weight bounds
apply to both formulas. Both orthogonal moment residuals are fitted at the
same time; neither exactness condition is inferred from the other. An analytic Hermite Jacobian on the unbounded Gaussian domains leaves all
coordinates free. Elsewhere the
finite-difference Jacobian perturbs whole node-coordinate columns at once
(each basis evaluation is pointwise), rather than individual scalar unknowns.
A numerical solution is a proposal, not an interval proof.
"""
import argparse
from functools import lru_cache
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import add_interpolation as interp
import build_atlas as atlas
from rule_io import load_rule, write_rule
from rule_paths import domain_rule_files
from search_memory import workspace_budget_bytes

GAUSSIAN = {"plane_gauss", "space_gauss", "hyperspace_gauss"}
DOMAINS = tuple(d for d in atlas.DOMAINS if d not in ("interval", "line_gauss"))
SURFACE = {"sphere", "sphere3", "torus"}
BALL = {"disk", "ball", "hyperball", "shell"}
BOX = {"square", "cube", "tesseract"}
SIMPLEX = {"triangle", "tetra", "pentatope"}
EPS = 1e-12  # only guards angular / coordinate chart endpoints


class Deadline(Exception):
    """Stop a local fit at its soft deadline without discarding earlier fits."""


def intrinsic_dimension(domain):
    return atlas.DIM[domain] - int(domain in SURFACE)


def angular_map(p):
    theta = np.pi * p[:, :-1]
    azimuth = 2*np.pi*p[:, -1]
    prod = np.ones(len(p))
    axes = []
    for t in theta.T:
        axes.append(prod*np.cos(t))
        prod *= np.sin(t)
    axes.extend([prod*np.cos(azimuth), prod*np.sin(azimuth)])
    return np.column_stack(axes)


def angular_inverse(x):
    angles = []
    for j in range(x.shape[1]-2):
        angles.append(np.arctan2(np.linalg.norm(x[:, j+1:], axis=1), x[:, j])/np.pi)
    angles.append(np.mod(np.arctan2(x[:, -1], x[:, -2]), 2*np.pi)/(2*np.pi))
    return np.column_stack(angles)


def simplex_map(p):
    rest = np.ones(len(p))
    out = []
    for t in p.T:
        out.append(t*rest)
        rest *= 1-t
    return np.column_stack(out)


def simplex_inverse(x):
    rest = np.ones(len(x))
    out = []
    for t in x.T:
        out.append(t/np.maximum(rest, EPS))
        rest -= t
    return np.column_stack(out)


def map_nodes(domain, p):
    if domain in GAUSSIAN:
        return p
    if domain in BOX:
        return 2*p-1
    if domain in SIMPLEX:
        return simplex_map(p)
    if domain == "prism":
        return np.c_[simplex_map(p[:, :2]), 2*p[:, 2]-1]
    if domain == "pyramid":
        return np.c_[(2*p[:, :2]-1)*(1-p[:, 2,None]), p[:, 2]]
    if domain == "torus":
        u,v = (2*np.pi*p).T
        rho = 2+np.cos(v)
        return np.c_[rho*np.cos(u), rho*np.sin(u), np.sin(v)]
    if domain in SURFACE:
        return angular_map(p)
    if domain in BALL:
        radius = p[:, 0]
        if domain == "shell":
            radius = .5+.5*radius
        return angular_map(p[:, 1:])*radius[:, None]
    if domain in ("cylinder", "cone"):
        axial = 2*p[:, 2]-1 if domain == "cylinder" else p[:, 2]
        radius = p[:, 0] if domain == "cylinder" else p[:, 0]*axial
        phi = 2*np.pi*p[:, 1]
        return np.c_[radius*np.cos(phi), radius*np.sin(phi), axial]
    raise ValueError(f"Unsupported domain {domain}")


def chart(domain, x):
    """Inverse chart for a warm start, with tiny clipping at chart endpoints."""
    if domain in GAUSSIAN:
        return x.copy()
    if domain in BOX:
        p = (x+1)/2
    elif domain in SIMPLEX:
        p = simplex_inverse(x)
    elif domain == "prism":
        p = np.c_[simplex_inverse(x[:, :2]), (x[:,2]+1)/2]
    elif domain == "pyramid":
        p = np.c_[(x[:, :2]/np.maximum(1-x[:, 2,None], EPS)+1)/2, x[:,2]]
    elif domain == "torus":
        p = np.mod(np.c_[np.arctan2(x[:,1],x[:,0]),
                         np.arctan2(x[:,2],np.hypot(x[:,0],x[:,1])-2)], 2*np.pi)/(2*np.pi)
    elif domain in SURFACE:
        p = angular_inverse(x)
    elif domain in BALL:
        radius = np.linalg.norm(x, axis=1)
        p = np.c_[2*radius-1 if domain == "shell" else radius, angular_inverse(x)]
    elif domain in ("cylinder", "cone"):
        radius = np.hypot(x[:,0],x[:,1])
        if domain == "cone":
            radius /= np.maximum(x[:,2],EPS)
        p = np.c_[radius, np.mod(np.arctan2(x[:,1],x[:,0]),2*np.pi)/(2*np.pi),
                  (x[:,2]+1)/2 if domain == "cylinder" else x[:,2]]
    else:
        raise ValueError(f"Unsupported domain {domain}")
    return np.clip(p, EPS, 1-EPS)


def moment_system(domain, degree, p):
    """Orthogonal basis and exact normalized moments for a parameterized set."""
    if domain == "torus":
        return interp.torus_basis(degree, 2*np.pi*p)
    b = interp.evaluation_matrix(domain, degree, map_nodes(domain,p)).T
    b *= math.sqrt(atlas.VOL[domain])
    rhs = np.zeros(len(b))
    rhs[0] = b[0,0]
    return b, rhs


@lru_cache(maxsize=64)
def hermite_derivative_rows(degree, dimension):
    """Row indices and factors from h_k' = sqrt(2 k) h_(k-1)."""
    exponents = list(interp.indices(degree, dimension))
    index = {e:i for i,e in enumerate(exponents)}
    rows = []
    factors = []
    for axis in range(dimension):
        rows.append(np.array([index[tuple(k-int(j==axis) for j,k in enumerate(e))]
                              if e[axis] else 0 for e in exponents]))
        factors.append(np.sqrt(2*np.array([e[axis] for e in exponents])))
    return tuple(rows), tuple(factors)


def hermite_derivatives(degree, basis, dimension):
    rows, factors = hermite_derivative_rows(degree, dimension)
    return [basis[row]*factor[:,None] for row,factor in zip(rows,factors)]


def guard_chart(domain, p):
    return p if domain in GAUSSIAN else np.clip(p, EPS, 1-EPS)


def random_chart(domain, n, rng):
    shape = n,intrinsic_dimension(domain)
    if domain in GAUSSIAN:
        return rng.normal(0, math.sqrt(.5), shape)
    return rng.uniform(.05,.95,shape)


def pair_parts(result):
    """Keep the old three-array full-pair API; partial pairs append S."""
    x,wh,wl = result[:3]
    shared = result[3] if len(result)>3 else len(wl)
    return x,wh,wl,int(shared)


def pair_cost(result):
    x,_,wl,_ = pair_parts(result)
    return len(x),len(wl)


def pair_result(x,wh,wl,shared):
    return (x,wh,wl) if shared==len(wl) else (x,wh,wl,shared)


class PairSystem:
    def __init__(self, domain, degree, n, k, deadline=float("inf"), extra=0):
        shared = k-extra
        if not (degree>=3 and 0<k<n and 0<shared<=k and extra>=0):
            raise ValueError("a genuinely overlapping pair of positive degree is required")
        self.domain = domain
        self.degree = degree
        self.n = n
        self.k = k
        self.extra = extra
        self.shared = shared
        self.total = n+extra
        self.low_nodes = np.r_[np.arange(shared), np.arange(n,self.total)]
        self.d = intrinsic_dimension(domain)
        self.high_dim = interp.space_dimension(domain,degree)
        self.low_dim = interp.space_dimension(domain,degree-2)
        self.offset = self.total*self.d
        self.unknowns = self.offset+n+k
        self.equations = self.high_dim+self.low_dim
        # Count TRF work arrays (dense SVD, Jacobian copies) as well as both bases.
        bytes_needed = 8*(8*self.equations*self.unknowns + 5*self.equations*self.total
                          + 3*min(self.equations,self.unknowns)**2)
        if bytes_needed > workspace_budget_bytes():
            raise MemoryError("embedded pair system exceeds current memory budget")
        self.deadline = deadline

    def unpack(self, z):
        return (z[:self.offset].reshape(self.total,self.d),
                z[self.offset:self.offset+self.n]/self.n, z[-self.k:]/self.k)

    def pack(self, p, wh, wl):
        return np.r_[p.ravel(), wh*self.n, wl*self.k]

    def evaluate(self, z, jac=False):
        if time.monotonic() > self.deadline:
            raise Deadline
        p, wh, wl = self.unpack(z)
        ah, rh = moment_system(self.domain,self.degree,p[:self.n])
        al, rl = moment_system(self.domain,self.degree-2,p[self.low_nodes])
        if not jac:
            return np.r_[ah@wh-rh, al@wl-rl]
        out = np.zeros((self.equations,self.unknowns))
        m = self.high_dim
        out[:m,self.offset:self.offset+self.n] = ah/self.n
        out[m:,-self.k:] = al/self.k
        if self.domain in GAUSSIAN:
            high_derivatives = hermite_derivatives(self.degree,ah,self.d)
            low_derivatives = hermite_derivatives(self.degree-2,al,self.d)
            for j,(bh,bl) in enumerate(zip(high_derivatives,low_derivatives)):
                out[:m,j:self.n*self.d:self.d] = bh*wh
                out[m:,self.low_nodes*self.d+j] = bl*wl
            return out
        # Each basis column depends on only its corresponding node. One
        # batch perturbation per chart dimension yields the entire block.
        h = 2e-6
        for j in range(self.d):
            plus = p.copy()
            minus = p.copy()
            plus[:,j] = np.minimum(1-EPS, plus[:,j]+h)
            minus[:,j] = np.maximum(EPS, minus[:,j]-h)
            delta = plus[:,j]-minus[:,j]
            bh = (moment_system(self.domain,self.degree,plus[:self.n])[0]-
                  moment_system(self.domain,self.degree,minus[:self.n])[0])/delta[:self.n]
            bl = (moment_system(self.domain,self.degree-2,plus[self.low_nodes])[0]-
                  moment_system(self.domain,self.degree-2,minus[self.low_nodes])[0])/delta[self.low_nodes]
            out[:m,j:self.n*self.d:self.d] = bh*wh
            out[m:,self.low_nodes*self.d+j] = bl*wl
        return out

    def constraints(self):
        lower, upper = (-np.inf,np.inf) if self.domain in GAUSSIAN else (EPS,1-EPS)
        return (np.r_[np.full(self.offset,lower), np.zeros(self.n+self.k)],
                np.r_[np.full(self.offset,upper), np.full(self.n+self.k,np.inf)])

    def solve(self, p, wh, wl, max_evaluations=250):
        z = self.pack(p,wh,wl)
        best_norm = float("inf")
        best_z = None

        def residual(y):
            nonlocal best_norm,best_z
            value = self.evaluate(y)
            norm = np.linalg.norm(value,np.inf)
            if norm < best_norm:
                best_norm,best_z = norm,y.copy()
            return value

        try:
            least_squares(residual, z, jac=lambda y:self.evaluate(y,True),
                          bounds=self.constraints(), max_nfev=max_evaluations,
                          ftol=1e-13, xtol=1e-13, gtol=1e-13)
        except Deadline:
            pass
        if best_z is None:
            return None
        p, wh, wl = self.unpack(best_z)
        err = best_norm
        print(f"joint q{self.degree-2}/{self.degree} {self.k}/{self.n}, shared {self.shared}, evaluations {self.total}: residual {err:.3e}",flush=True)
        if err>atlas.RES_TOL:
            return None
        x = map_nodes(self.domain,p)
        v = atlas.VOL[self.domain]
        result = pair_result(x,v*wh,v*wl,self.shared)
        return result if valid_pair(self.domain,self.degree,*result) else None


def valid_pair(domain, degree, x, wh, wl, shared=None):
    n,k = len(wh),len(wl)
    shared = k if shared is None else shared
    extra = k-shared
    if not (0<k<n and 0<shared<=k and extra>=0 and len(x)==n+extra):
        return False
    low = np.r_[np.arange(shared),np.arange(n,n+extra)]
    return (np.all(np.isfinite(x)) and np.all(np.isfinite(wh)) and np.all(np.isfinite(wl))
            and np.min(wh)>0 and np.min(wl)>0 and atlas.margin(domain,x)>=-atlas.INSIDE_TOL
            and cKDTree(x).query(x,k=2)[0][:,1].min()>1e-10
            and atlas.moment_residual(domain,degree,x[:n],wh)<=atlas.RES_TOL
            and atlas.moment_residual(domain,degree-2,x[low],wl)<=atlas.RES_TOL
            and distinct_lower_degree(domain, degree-1, x[low], wl))



def distinct_lower_degree(domain, next_degree, x, w):
    """Match the stock embedding validator's next-degree test.

    Absolute monomials can have tiny moments on high-degree simplices;
    retain the exact same numerical tolerance in the orthonormal basis.
    Both original exactness checks and all subsequent proofs are unchanged.
    """
    raw = atlas.moment_residual(domain, next_degree, x, w)
    if not math.isfinite(raw):
        return False
    if raw > atlas.RES_TOL:
        return True
    from embedding import _orthonormal_residual
    return _orthonormal_residual(domain, next_degree, x, w) > atlas.RES_TOL


def candidate_sources(domain, degree, rules):
    """Smallest stored positive rules first; other families are read-only."""
    paths = sorted(domain_rule_files(rules,domain,f"CA-{atlas.SYM[domain]}-{degree:02d}-*-PI-*.json"),
                   key=lambda p:(int(p.stem.split("-")[3]),str(p)))
    for path in paths[:5]:
        try:
            rule = load_rule(path)
            if rule["degree"] != degree or rule["quality"] != "PI":
                continue
            x,w = np.array(rule["nodes"]),np.array(rule["weights"])
            if np.min(w)>0 and atlas.margin(domain,x)>=-atlas.INSIDE_TOL:
                yield path,rule,x,w/atlas.VOL[domain]
        except (ValueError, KeyError, OSError):
            continue


def resize(x,w,n,rng,domain=None):
    """Delete light nodes or split a warm point without moving its neighbours."""
    x,w = x.copy(), w.copy()
    while len(w)>n:
        i = int(np.argmin(w))
        near = np.sum((x-x[i])**2,axis=1)
        near[i] = np.inf
        j = int(np.argmin(near))
        w[j] += w[i]
        x = np.delete(x,i,axis=0)
        w = np.delete(w,i)
    while len(w)<n:
        i = int(np.argmax(w))
        x = np.vstack([x,guard_chart(domain,x[i]+rng.normal(0,.015,x.shape[1]))])
        w[i] *= .5
        w = np.r_[w,w[i]]
    return x,w/w.sum()


def expected_counts(domain, degree, low_count=None):
    """DOF heuristic, not a proof or feasibility cut."""
    d = intrinsic_dimension(domain)
    if domain in GAUSSIAN and degree==3:
        # The axial rule uses 2d points, with an opposite pair for degree 1.
        return 2*d,2
    low = interp.space_dimension(domain,degree-2)
    high = interp.space_dimension(domain,degree)
    low_count = low_count or max(interp.space_dimension(domain,(degree-2)//2),math.ceil(low/(d+1)))
    n = max(low_count+1, interp.space_dimension(domain,degree//2), math.ceil((high+low-low_count)/(d+1)))
    return n,low_count


def stored_start(domain, degree, rule, seconds=10):
    """An existing valid pair is an incumbent, not a new numerical rule."""
    from embedding import compute, validate
    if rule.get("embedding",{}).get("status") != "found":
        if rule.get("embedding",{}).get("status") == "no_reduction":
            return None
        max_work = max(1e6, seconds*4e7)
        rule = dict(rule,embedding=compute(rule,trials=1,max_work=max_work))
    info = rule.get("embedding") or {}
    if info.get("status")!="found" or validate(rule) or info.get("degree")!=degree-2:
        return None
    indices = [row[0] for row in info["weights"]]
    other = sorted(set(range(rule["points"]))-set(indices))
    order = indices+other
    x = np.array(rule["nodes"])[order]
    wh = np.array(rule["weights"])[order]
    wl = np.array([row[1] for row in info["weights"]])
    for row in info.get("extra_nodes",[]):
        x = np.vstack([x,np.asarray(row[:-1])])
        wl = np.r_[wl,row[-1]]
    result = pair_result(x,wh,wl,len(indices))
    return result if info["points"]==len(wl) and valid_pair(domain,degree,*result) else None


def warm_pair(domain,n,k,shared,rng,upper=None,lower=None):
    """Use distinct high/low warm rules, coalescing only designated shared nodes."""
    if upper:
        _,_,x,w = upper
        ph,wh = resize(chart(domain,x),w,n,rng,domain)
    else:
        ph = random_chart(domain,n,rng)
        wh = np.full(n,1/n)
    if lower:
        _,_,x,w = lower
        pl,wl = resize(chart(domain,x),w,k,rng,domain)
    else:
        pl = random_chart(domain,k,rng)
        wl = np.full(k,1/k)
    # Choose the closest distinct cross-rule pairs to share. Other lower
    # nodes remain independent physical points after the high array.
    distances = np.linalg.norm(ph[:,None,:]-pl[None,:,:],axis=2)
    high_order,low_order = [],[]
    for _ in range(shared):
        i,j = np.unravel_index(np.argmin(distances),distances.shape)
        high_order.append(i)
        low_order.append(j)
        distances[i,:] = np.inf
        distances[:,j] = np.inf
    high_order += [i for i in range(n) if i not in high_order]
    low_order += [i for i in range(k) if i not in low_order]
    ph,wh = ph[high_order],wh[high_order]
    pl,wl = pl[low_order],wl[low_order]
    ph[:shared] = .5*(ph[:shared]+pl[:shared])
    return np.vstack([ph,pl[shared:]]),wh,wl


def elimination_starts(result):
    """Generate count-reducing layouts with overlap preserved.

    Prioritize deleting upper-only/extra/shared nodes (total evaluations),
    merging an extra lower node with a high-only point, then dropping a
    lower weight on a shared coordinate (same total, smaller lower count).
    """
    x,wh,wl,s = pair_parts(result)
    n,k,e = len(wh),len(wl),len(x)-len(wh)
    for i in sorted(range(s,n),key=lambda j:wh[j]):
        if k<n-1:
            yield pair_result(np.delete(x,i,axis=0),np.delete(wh,i),wl.copy(),s)
    for j in sorted(range(e),key=lambda j:wl[s+j]):
        if e>1 or s<n:
            yield pair_result(np.delete(x,n+j,axis=0),wh.copy(),np.delete(wl,s+j),s)
    if s>1:
        for i in sorted(range(s),key=lambda j:wh[j]+wl[j]):
            yield pair_result(np.delete(x,i,axis=0),np.delete(wh,i),np.delete(wl,i),s-1)
    # Merge a low-only node into a high-only node; retain both independent
    # masses at one coordinate. The nonlinear fit corrects the move.
    if e and s<n:
        pairs = sorted((np.linalg.norm(x[i]-x[n+j]),i,j)
                       for i in range(s,n) for j in range(e))
        for _,i,j in pairs:
            if e==1 and s+1==n:
                continue
            order = [*range(s),i,*[a for a in range(s,n) if a!=i]]
            other_extra = [n+a for a in range(e) if a!=j]
            xx = x[order+other_extra].copy()
            xx[s] = .5*(x[i]+x[n+j])
            ll = np.r_[wl[:s],wl[s+j],np.delete(wl[s:],j)]
            yield pair_result(xx,wh[order],ll,s+1)
    if s>1:
        for i in np.argsort(wl[:s]):
            order = [j for j in range(n) if j!=i]+[int(i)]+list(range(n,n+e))
            yield pair_result(x[order],wh[order[:n]],np.delete(wl,i),s-1)


def search(domain,degree,seed=42,tries=4,seconds=60,estimate=None,rules=None,on_result=None,max_evaluations=None):
    """Bounded joint search; optimize total evaluations, then lower support.

    Existing metadata is used without changing sources. Warm starts include
    fully embedded and partial layouts; a smaller union can outweigh a
    smaller high-rule point count. Save an actual fitted improvement early.
    """
    if degree<3 or domain not in DOMAINS:
        raise ValueError("embedded search requires a non-interval domain and upper degree >= 3")
    deadline = time.monotonic()+seconds
    rng = np.random.default_rng(seed)
    rules = rules or ROOT/"rules"
    from embedded_economy import working_limit
    limit = working_limit(rules, domain, degree)
    if limit is not None:
        max_evaluations = min(max_evaluations, limit[0]) if max_evaluations is not None else limit[0]
    if max_evaluations is not None and max_evaluations < 2:
        return None
    lower = list(candidate_sources(domain,degree-2,rules))
    higher = list(candidate_sources(domain,degree,rules))
    v = atlas.VOL[domain]
    total0,k0 = expected_counts(domain,degree,len(lower[0][3]) if lower else None)
    total0 = estimate or total0
    best = None
    best_source = None
    baseline = None
    baseline_certified = False
    # Prioritize the two independent, physically deduplicated proved
    # formulas before the possibly expensive fixed-upper companion scan.
    from embedded_union_warm import search_catalog
    remaining = max(0.,deadline-time.monotonic())
    warm = search_catalog(rules,domain,degree,remaining*.45,seed,max_evaluations)
    stored_deadline = min(deadline,time.monotonic()+max(0.,deadline-time.monotonic())*.35)
    for path,rule,x,w in higher:
        if time.monotonic()>=stored_deadline:
            break
        if max_evaluations is not None and len(w) > max_evaluations:
            continue
        found = stored_start(domain,degree,rule,(stored_deadline-time.monotonic())/max(2,len(higher)))
        if (found is not None and (max_evaluations is None or pair_cost(found)[0] <= max_evaluations)
                and (best is None or pair_cost(found)<pair_cost(best))):
            best, best_source = found, (path,rule)
            baseline = pair_cost(found)
            try:
                from verify_embedding import valid_certificate
                baseline_certified = valid_certificate(rule,path=path)
            except ImportError:
                baseline_certified = False
    def try_fit(n,k,p,wh,wl,shared,remaining):
        if not (0<shared<=k<n) or remaining<=0 or (max_evaluations is not None and n+k-shared > max_evaluations):
            return None
        try:
            system = PairSystem(domain,degree,n,k,min(deadline,time.monotonic()+remaining),extra=k-shared)
            return system.solve(p,wh,wl)
        except (MemoryError,interp.Unavailable,np.linalg.LinAlgError,ValueError) as error:
            print(f"embedded {k}/{n}, shared {shared}: {error}",flush=True)
            return None

    def accept(result,source):
        nonlocal best,best_source
        if result is None:
            return False
        key = pair_cost(result)
        if max_evaluations is not None and key[0] > max_evaluations:
            return False
        if best is not None and key >= pair_cost(best):
            return False
        best,best_source = result,source
        if on_result is not None:
            on_result(best,best_source)
        return True

    if warm is not None:
        accept(*warm)

    if domain in GAUSSIAN and degree==3 and best is None:
        # A compact axial warm start gives degree three in every Gaussian
        # dimension, instead of asking the random fitter to discover the
        # tight antipodal pattern from scratch.
        d = intrinsic_dimension(domain)
        x = np.stack((np.eye(d),-np.eye(d)),axis=1).reshape(2*d,d)*math.sqrt(d/2)
        remaining = (deadline-time.monotonic())/2
        accept(try_fit(2*d,2,x,np.full(2*d,1/(2*d)),np.full(2,.5),2,remaining),None)

    # If the existing full pair cannot reduce, partial starts at one fewer
    # total evaluation can still win. Keep varying the count/layout, not
    # simply retrying the same full pair.
    for j in range(tries):
        if time.monotonic()>=deadline:
            break
        if best is None:
            total = max(2,total0+(j//3))
        else:
            total = pair_cost(best)[0]-1
        if max_evaluations is not None:
            total = min(total, max_evaluations)
        k = max(1,k0+(j%3==2))
        k = min(k,total-1)
        if total<2 or k<1:
            break
        e = min(k-1,j%3)
        n = total-e
        s = k-e
        if n<=k or n<interp.space_dimension(domain,degree//2):
            continue
        up = higher[j%len(higher)] if higher else None
        down = lower[j%len(lower)] if lower else None
        p,wh,wl = warm_pair(domain,n,k,s,rng,up,down)
        source = up[:2] if up else None
        remaining = (deadline-time.monotonic())/max(2,tries-j+1)
        accept(try_fit(n,k,p,wh,wl,s,remaining),source)
    attempts = 0
    while best is not None and attempts<max(2,2*tries) and time.monotonic()<deadline:
        changed = False
        for start in elimination_starts(best):
            if attempts>=max(2,2*tries) or time.monotonic()>=deadline:
                break
            if pair_cost(start)>=pair_cost(best):
                continue
            x,wh,wl,s = pair_parts(start)
            n,k = len(wh),len(wl)
            if n<interp.space_dimension(domain,degree//2):
                continue
            attempts += 1
            remaining = (deadline-time.monotonic())/max(1,2*tries-attempts+1)
            result = try_fit(n,k,chart(domain,x),wh/wh.sum(),wl/wl.sum(),s,remaining)
            if accept(result,best_source):
                changed = True
                break
        if not changed:
            break
    if baseline is not None and best is not None and pair_cost(best)>=baseline:
        if not baseline_certified and time.monotonic()<deadline:
            x,wh,wl,s = pair_parts(best)
            p = guard_chart(domain,chart(domain,x)+rng.normal(0,.002,(len(x),intrinsic_dimension(domain))))
            result = try_fit(len(wh),len(wl),p,wh/v,wl/v,s,deadline-time.monotonic())
            if result is not None and not np.array_equal(result[0],x):
                return result,best_source
        print(f"Existing numerical embedded pair q{degree-2}/{degree}: {baseline[0]} distinct evaluations, {baseline[1]} lower nodes; no improvement.")
        return None
    return (best,best_source) if best is not None else None


def candidate_record(domain,degree,result,source,command,seed):
    x,wh,wl,s = pair_parts(result)
    rid = f"CA-{atlas.SYM[domain]}-{degree:02d}-{len(wh)}-PI-EMB"
    method = "Joint positive orthogonal-moment fit of embedded pair with shared physical nodes; minimize distinct evaluations before low-weight support reduction."
    if source:
        _,original = source[:2]
        if len(source)>2:
            method += " Warm independent lower rule: "+source[3]["id"]+" ("+str(source[2])+")."
        if original.get("method"):
            method += " Warm high rule: "+original["method"]
        reproduce = original.get("reproduce") or {}
        if reproduce.get("command"):
            command = reproduce["command"]+" && "+command
        if reproduce.get("seed") is not None:
            seed = [*np.atleast_1d(reproduce["seed"]).tolist(),seed]
    record = dict(id=rid,family="embedded",domain=domain,dimension=atlas.DIM[domain],degree=degree,
                  points=len(wh),quality="PI",status="proposed",origin="found",
                  author="Cubature Atlas numerical search",method=method,
                  reproduce=dict(script="code/embedded_search.py",seed=seed,command=command),
                  nodes=x[:len(wh)].tolist(),weights=wh.tolist(),
                  embedding=dict(degree=degree-2,points=len(wl),weights=[[i,float(wl[i])] for i in range(s)],
                                 status="found",quality="PI"))
    if s<len(wl):
        record["embedding"]["extra_nodes"] = [list(map(float,p))+[float(w)] for p,w in zip(x[len(wh):],wl[s:])]
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain",choices=DOMAINS,required=True)
    p.add_argument("--degree",type=int,required=True,help="upper degree; lower degree is two less")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--tries",type=int,default=4)
    p.add_argument("--seconds",type=float,default=60)
    p.add_argument("--estimate",type=int)
    p.add_argument("--max-evaluations",type=int)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args(argv)
    if args.degree<3 or args.seconds<=0 or args.tries<1 or (args.estimate is not None and args.estimate<1) or (args.max_evaluations is not None and args.max_evaluations<1):
        p.error("degree >= 3 and positive time / search budget required")
    cmd = shlex.join(["python","code/embedded_search.py","--domain",args.domain,"--degree",str(args.degree),
                       "--seed",str(args.seed),"--tries",str(args.tries),"--seconds",str(args.seconds),
                       *( ["--estimate",str(args.estimate)] if args.estimate is not None else []),
                       *(["--max-evaluations",str(args.max_evaluations)] if args.max_evaluations is not None else []),"--out","results"])
    args.out.mkdir(parents=True,exist_ok=True)
    def save(result,source):
        record = candidate_record(args.domain,args.degree,result,source,cmd,args.seed)
        # Keep only the best fit produced by this invocation in its own
        # output directory. Dispatcher isolates each child process.
        for path in args.out.glob(f"CA-{atlas.SYM[args.domain]}-{args.degree:02d}-*-PI-EMB.json"):
            existing = load_rule(path)
            old_cost = existing["points"]+len(existing["embedding"].get("extra_nodes",[])),existing["embedding"]["points"]
            if old_cost <= pair_cost(result):
                return
        write_rule(args.out/(record["id"]+".json"),record)
        print(record["id"],record["embedding"]["points"],"distinct evaluations",pair_cost(result)[0],flush=True)
    result = search(args.domain,args.degree,args.seed,args.tries,args.seconds,args.estimate,on_result=save,max_evaluations=args.max_evaluations)
    if result is None:
        print("No new positive embedded pair found.")
    else:
        save(*result)


if __name__ == "__main__":
    main()
