"""Fixed-equal-weight C5 pentatope proof in a homogenized Jacobi basis.

For a complete five-cycle orbit, invariant moments suffice. On the simplex,
homogeneous barycentric monomials of degree d form a basis of P_d, so Burnside's
lemma gives (binom(d+4,4)+4*[5 divides d])/5 invariant equations. The constant
is exact with physical weights 1/(24*N). Every nonconstant Dubiner polynomial
has integral zero. Their C5 averages span the zero-integral invariant space.
A nonsingular square coordinate Jacobian for that many selected averages
certifies their independence, hence their spanning property, without relying
on numerical rank estimates. All polynomial coefficients and interval
evaluations in the Krawczyk test are exact rational/Arb. Float QR merely
proposes rows and columns. No stored moment tolerance is changed.
"""
from fractions import Fraction
import itertools
import math

import numpy as np
from scipy.linalg import qr
from scipy.special import eval_jacobi
from scipy.spatial import cKDTree
from flint import arb, arb_mat, ctx

from verify_embedding import (ball, krawczyk_box_float, support_disjoint,
                              upper_float, workspace_ok)

PERMS = [tuple(range(i, 5)) + tuple(range(i)) for i in range(5)]


def orbit_centres(X):
    """Match complete cycles, independent of stored row order; exact check."""
    B = [tuple(x) + (1-sum(x),) for x in X]
    Xf = np.array(B, dtype=float)
    tree = cKDTree(Xf)
    unused = set(range(len(B)))
    centres, matches = [], []
    tol = Fraction(1, 10**12)
    while unused:
        i = min(unused)
        ref = B[i]
        cycle = [tuple(ref[j] for j in p) for p in PERMS]
        _, idx = tree.query(np.array(cycle, dtype=float), p=np.inf)
        idx = list(map(int, idx))
        if (len(set(idx)) != 5 or any(k not in unused for k in idx)
                or any(max(abs(a-b) for a,b in zip(B[k], c)) > tol
                       for k,c in zip(idx, cycle))):
            return None
        # The mean of the five inverse-permuted stored points is rational,
        # and minimizes the influence of stored decimal roundoff.
        cen = [sum(B[k][p.index(j)] for k,p in zip(idx, PERMS))/5 for j in range(4)]
        centres.append(cen)
        matches.append(idx)
        unused.difference_update(idx)
    return centres, matches


def invariant_count(d):
    return (math.comb(d+4, 4)+4*int(d%5 == 0))//5 - 1


def float_gradient(x, exps):
    """Only for proposing a square subsystem, not used as a proof bound."""
    n = len(x)
    value = np.ones((len(exps), n))
    deriv = np.zeros((len(exps), n, 4))
    rest = np.ones(n)
    for k in range(4):
        t = 2*x[:,k]/rest-1
        tail = exps[:,k+1:].sum(axis=1)
        for a in np.unique(tail):
            for degree in np.unique(exps[tail == a,k]):
                if degree == 0:
                    continue
                rows = np.flatnonzero((tail == a) & (exps[:,k] == degree))
                alpha = 2*int(a)+3-k
                p = eval_jacobi(degree,alpha,0,t)
                dp = (degree+alpha+1)/2*eval_jacobi(degree-1,alpha+1,1,t)
                h = rest**degree*p
                dx = 2*rest**(degree-1)*dp
                dr = rest**(degree-1)*(degree*p-(t+1)*dp)
                deriv[rows] *= h[None,:,None]
                deriv[rows,:,k] += value[rows]*dx[None,:]
                deriv[rows,:,:k] -= (value[rows]*dr[None,:])[:,:,None]
                value[rows] *= h[None,:]
        rest -= x[:,k]
    return deriv


def propose_rows(centres, d, N, m):
    exps = np.array([a for a in itertools.product(range(d+1),repeat=4)
                     if 0 < sum(a) <= d])
    B = np.array(centres, dtype=float)
    B = np.column_stack((B,1-B.sum(axis=1)))
    A = np.zeros((len(exps),len(centres),4))
    for p in PERMS:
        grad = float_gradient(B[:,p[:4]],exps)
        grad = np.concatenate((grad,np.zeros(grad.shape[:-1]+(1,))),axis=-1)
        inv = np.argsort(p)
        A += grad[:,:,inv[:4]]-grad[:,:,inv[4],None]
    A = A.reshape(len(exps),-1)/N
    norms = np.linalg.norm(A,axis=1)
    scales = np.exp2(np.round(np.log2(np.clip(1/np.maximum(norms,1e-300),2.**-20,2.**20))))
    _,_,piv = qr((A*scales[:,None]).T,mode='economic',pivoting=True)
    ix = piv[:m]
    scale = scales[ix]
    return exps[ix], scale, A[ix]*scale[:,None]


class HomogeneousJacobi:
    """Interval evaluation of the rational homogeneous Jacobi recurrence."""
    def __init__(self, exps, d):
        self.terms = [[(2*sum(e[k+1:])+3-k,int(e[k])) for k in range(4)]
                      for e in exps]
        self.needs = [{} for _ in range(4)]
        for term in self.terms:
            for k,(a,n) in enumerate(term):
                self.needs[k][a] = max(self.needs[k].get(a,0),n)
        self.coeff = {}
        for needs in self.needs:
            for a,l in needs.items():
                a = int(a)
                for n in range(1,l):
                    c = 2*(n+1)*(n+a+1)*(2*n+a)
                    self.coeff[a,n] = tuple(ball(Fraction(v,c)) for v in
                        ((2*n+a+1)*(2*n+a+2)*(2*n+a),
                         (2*n+a+1)*a*a, 2*(n+a)*n*(2*n+a+2)))

    def table(self, x, grad=False):
        out = []
        rest = arb(1)
        for k in range(4):
            u = 2*x[k]-rest
            terms = {}
            for a,l in self.needs[k].items():
                a = int(a)
                h, dx, dr = [arb(1)], [arb(0)], [arb(0)]
                if l:
                    h.append((a+2)*x[k]-rest)
                    dx.append(arb(a+2))
                    dr.append(arb(-1))
                for n in range(1,l):
                    c1,c2,c3 = self.coeff[a,n]
                    lin = c1*u+c2*rest
                    h.append(lin*h[n]-c3*rest*rest*h[n-1])
                    if grad:
                        dx.append(2*c1*h[n]+lin*dx[n]-c3*rest*rest*dx[n-1])
                        dr.append((c2-c1)*h[n]+lin*dr[n] -
                                  c3*(2*rest*h[n-1]+rest*rest*dr[n-1]))
                for n in range(l+1):
                    terms[a,n] = (h[n],dx[n],dr[n]) if grad else h[n]
            out.append(terms)
            rest -= x[k]
        return out

    @staticmethod
    def value(t, term):
        return t[0][term[0]]*t[1][term[1]]*t[2][term[2]]*t[3][term[3]]

    @staticmethod
    def gradient(t, term):
        h0,x0,_ = t[0][term[0]]
        h1,x1,r1 = t[1][term[1]]
        h2,x2,r2 = t[2][term[2]]
        h3,x3,r3 = t[3][term[3]]
        f0,f1 = x0*h1*h2*h3, x1*h0*h2*h3
        f2,f3 = x2*h0*h1*h3, x3*h0*h1*h2
        g1,g2,g3 = r1*h0*h2*h3, r2*h0*h1*h3, r3*h0*h1*h2
        return [f0-g1-g2-g3,f1-g2-g3,f2-g3,f3,arb(0)]


def prove_equal_cyclic(d, X, W):
    N = len(X)
    if not N or N%5 not in (0,1) or d < 1 or len(W)!=N or any(min(p)<=0 or sum(p)>=1 for p in X):
        return None
    w = Fraction(1,24*N)
    # This route must not be used for arbitrary non-equal-weight rules.
    if (max(W)-min(W)>max(W)/10**15 or
            any(abs(v-w)>w/Fraction(10**12) for v in W)):
        return None
    m = invariant_count(d)
    R = N//5
    # The full proposal matrix is float64, not an Arb matrix. Bound
    # actual float workspace separately from the square Arb certificate.
    from add_interpolation import memory_budget
    budget = memory_budget()
    float_bytes = 12*math.comb(d+4,4)*4*R*8
    if (m == 0 or 4*R<m or not workspace_ok(m,m,precision=192)
            or (budget is not None and float_bytes>budget)):
        return None
    # A C5 orbit has size five or is the fixed centroid. Match at
    # most one centroid independently and rigorously enclose its exact
    # coordinates (duplicate fixed points are not admissible).
    fixed = None
    moving = list(range(N))
    if N % 5 == 1:
        centroid = [i for i,p in enumerate(X)
                    if max(abs(x-Fraction(1,5)) for x in p) <= Fraction(1,10**12)
                    and abs(1-sum(p)-Fraction(1,5)) <= Fraction(1,10**12)]
        if len(centroid) != 1:
            return None
        fixed = centroid[0]
        moving.remove(fixed)
    match = orbit_centres([X[i] for i in moving])
    if match is None:
        return None
    centres, matches = match
    matches = [[moving[j] for j in indices] for indices in matches]
    E, scale, J = propose_rows(centres,d,N,m)
    if not np.all(np.isfinite(J)):
        return None
    cen = list(itertools.chain.from_iterable(centres))
    with ctx.workprec(192):
        basis = HomogeneousJacobi(E,d)
        factors = [arb(float(s))/N for s in scale]

        def residual(c):
            if fixed is None:
                f = [arb(0) for _ in E]
            else:
                t = basis.table([ball(Fraction(1,5))]*4)
                f = [basis.value(t,term) for term in basis.terms]
            for i in range(R):
                b = list(c[4*i:4*i+4]); b.append(1-sum(b))
                for p in PERMS:
                    t = basis.table([b[j] for j in p[:4]])
                    for k,term in enumerate(basis.terms):
                        f[k] += basis.value(t,term)
            return arb_mat(m,1,[v*s for v,s in zip(f,factors)])

        def jacobian(c,sel,sb):
            cols_by_orbit = {}
            for col,j in enumerate(sel):
                cols_by_orbit.setdefault(j//4,[]).append((col,j%4))
            arr = [[arb(0) for _ in sel] for term in E]
            for i,cols in cols_by_orbit.items():
                b = list(c[4*i:4*i+4]); b.append(1-sum(b))
                for p in PERMS:
                    t = basis.table([b[j] for j in p[:4]],True)
                    inv = np.argsort(p)
                    for k,term in enumerate(basis.terms):
                        grad = basis.gradient(t,term)
                        for col,j in cols:
                            arr[k][col] += grad[inv[j]]-grad[inv[4]]
            return arb_mat([[v*factors[k]*sb[j] for j,v in enumerate(row)]
                            for k,row in enumerate(arr)])

        box = krawczyk_box_float(cen,J,residual,jacobian)
        if box is None:
            return None
        dist = max(abs(v-w) for v in W)
        dev = dist
        if fixed is not None:
            dev = max(dev,*(abs(x-Fraction(1,5)) for x in X[fixed]))
            dist = max(dist,dev)
        for i,idx in enumerate(matches):
            b = box[4*i:4*i+4]; b.append(1-sum(b))
            if not all(v>0 for v in b):
                return None
            c = centres[i]+[1-sum(centres[i])]
            for p,k in zip(PERMS,idx):
                # Exact stored-to-witness distance, including dependent
                # barycentric coordinates appearing under cyclic shifts.
                dist = max(dist,*(Fraction(upper_float(abs(b[j]-ball(v))))
                                  for j,v in zip(p[:4],X[k])))
                dev = max(dev,*(abs(c[j]-v) for j,v in zip(p[:4],X[k])))
        if not support_disjoint(X,dist):
            return None
        from verify_4d import up
        return dict(proved=True, mode='fixed-equal-weight-c5-orthogonal-krawczyk',
                    dist=up(dist), dist_exact=dist, equations=m, unknowns=4*R,
                    orbits=R, pos=True, neg=False, dev=up(dev), wsum=sum(W),
                    exact_weight=str(w), fixed_centroid=fixed is not None)
