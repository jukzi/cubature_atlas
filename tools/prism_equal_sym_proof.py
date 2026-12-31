"""Bounded interval existence proof for full D3h triangular prisms.

Every invariant polynomial is a polynomial in the elementary symmetric
barycentric invariants e2,e3 and even powers of z. Their weighted degrees are
2,3,2. A basis of that space is selected from symmetrized orthogonal triangle
rows times even Legendre modes. The dimension is exact. A successful square
Krawczyk test implies independence of the selected nonconstant invariant rows
(their integrals vanish), hence proves every invariant, and therefore every
polynomial of the requested degree, by averaging over D3h.

For equal weights, weights are exactly 1/N and the constant equation is
automatic. Variable weights have one additional independent weight
per orbit and include the constant equation. Stored points and weights are
matched one-to-one to exact rational symmetric orbits.
Neither the input rule nor the generic proof tolerance is changed.
"""
from fractions import Fraction
from itertools import permutations
import math
import time

import numpy as np
from scipy.linalg import qr
from scipy.spatial import cKDTree

from prism_proof import _flint, triangle_basis, legendre_z, row_scale, krawczyk_row_sums
from prism_basis_enclosure import centered_triangle_basis, centered_legendre_z
from search_memory import workspace_budget_bytes

TOL = Fraction(1, 10**10)
COLUMN_BLOCK = 128


def system_workspace_bytes(equations, unknowns, *, exact_product=False):
    """Estimate peak memory for QR/inversion and streamed interval columns.

    Float Jacobian/QR arrays are released before the interval check. Allow
    for simultaneous LAPACK copies, inverse, midpoint/radius blocks, and
    Arb objects (including the optional exact matrix-product fallback).
    """
    m, q = equations, unknowns
    width = min(m, COLUMN_BLOCK)
    float_bytes = 8 * (5*m*q + 5*m*m + 12*m*width)
    arb_bytes = 192 * (4*m*width + (m*m if exact_product else 0))
    return float_bytes + arb_bytes


def system_fits(equations, unknowns, *, exact_product=False):
    return equations <= unknowns and system_workspace_bytes(
        equations, unknowns, exact_product=exact_product) <= workspace_budget_bytes()


def float_row_sums(inverse, blocks):
    """Certified outward row bounds for |I - C J|, in column blocks.

    The Arb endpoints are widened to binary64 intervals. Use the same
    outward BLAS product enclosure (gamma bound) as verify_rigorous.py.
    No approximate product is used without its rounding and width bounds.
    """
    import verify_rigorous as V
    m = inverse.shape[0]
    sums = np.zeros(m)
    offset = 0
    for start, block in blocks:
        width = block.ncols()
        if start != offset or block.nrows() != m or not 0 < width <= m - start:
            raise ValueError("Jacobian blocks must partition consecutive columns")
        # Read each block once and widen the converted endpoints in arrays,
        # rather than making two scalar NumPy calls per matrix element.
        rows = block.tolist()
        lo = np.fromiter((float(v.lower()) for row in rows for v in row),
                         dtype=float, count=m*width).reshape(m, width)
        hi = np.fromiter((float(v.upper()) for row in rows for v in row),
                         dtype=float, count=m*width).reshape(m, width)
        del rows
        lo = np.nextafter(lo, -np.inf)
        hi = np.nextafter(hi, np.inf)
        mid, rad = V.to_midrad(lo, hi)
        # (J^T C^T)^T; mm_iv encloses interval by exact float matrix.
        P, W = V.mm_iv(mid.T, rad.T, inverse.T)
        P = -P.T
        W = W.T
        P[np.arange(start, start+width), np.arange(width)] += 1.
        terms = V.up(V.up(np.abs(P)) + W)
        sums = V.up(sums + V.up(terms.sum(axis=1)*(1+V.gamma(width+2)) + width*V.TINY))
        offset += width
    if offset != m:
        raise ValueError("incomplete Jacobian partition")
    return sums


def triangle_orbit_factors(n, pairs, lam, orbit, one, by_q, need, *, box=False):
    """Sum the triangle factor over exact barycentric permutations first.

    The height factor is common to every permutation. Differentiating this
    product after summing is algebraically identical to the expanded orbit,
    and avoids repeating the same interval operations for each height mode.
    """
    zero = one*0
    vals = [zero]*len(pairs)
    gradients = {j: [zero]*len(pairs) for j in need if j < orbit.n_bary}
    for p in orbit.points:
        basis = centered_triangle_basis if box else triangle_basis
        Q, R = basis(n, lam[p[1]], lam[p[2]], one, zero)
        chains = {j: (by_q(orbit.derivative(p[1],j)), by_q(orbit.derivative(p[2],j)))
                  for j in gradients}
        for a,(i,j) in enumerate(pairs):
            q,r = Q[i],R[i][j]
            vals[a] += q.v*r.v
            if chains:
                gx = q.x*r.v + q.v*r.x
                gy = q.y*r.v + q.v*r.y
                for col,(dx,dy) in chains.items():
                    gradients[col][a] += gx*dx+gy*dy
    return vals,gradients


class Orbit:
    def __init__(self, vals, mult, z, active_z, points, match):
        self.vals, self.mult, self.z, self.active_z = vals, mult, z, active_z
        self.points, self.match = points, match
        self.n_bary = len(mult) - 1
        self.params = vals[:-1] + ([z] if active_z else [])

    def bary(self, params, one):
        lam = list(params[:self.n_bary])
        lam.append((one - sum((m*v for m, v in zip(self.mult, lam)), one*0)) / self.mult[-1])
        return lam

    def derivative(self, cls, j):
        if cls == self.n_bary:
            return Fraction(-self.mult[j], self.mult[-1])
        return Fraction(cls == j)


def detect_orbits(Xq):
    """Reconstruct rational D3h orbits and match each supplied point exactly once.

    Float neighbor queries only propose matching candidates; acceptance uses
    rational coordinate differences and the full combinatorial orbit size.
    """
    if not Xq:
        return None
    bary = [[1-x-y, x, y] for x, y, _ in Xq]
    sorted_lam = [sorted(v) for v in bary]
    signatures = np.array([list(map(float, s)) + [float(abs(x[2]))] for x, s in zip(Xq, sorted_lam)])
    tree = cKDTree(signatures)
    used = set()
    orbits = []
    for i, key in enumerate(signatures):
        if i in used:
            continue
        ids = sorted(tree.query_ball_point(key, float(TOL), p=np.inf))
        if any(j in used for j in ids):
            return None
        means = [sum(sorted_lam[j][c] for j in ids)/len(ids) for c in range(3)]
        groups = [[0]]
        for c in range(1, 3):
            if means[c] - means[groups[-1][0]] <= TOL:
                groups[-1].append(c)
            else:
                groups.append([c])
        mult = [len(g) for g in groups]
        vals = [sum(means[c] for c in g)/len(g) for g in groups]
        z = sum(abs(Xq[j][2]) for j in ids)/len(ids)
        active_z = z > TOL
        if not active_z:
            z = Fraction(0)
        class_ids = [k for k, count in enumerate(mult) for _ in range(count)]
        perms = sorted(set(permutations(class_ids)))
        images = [(p, sign) for p in perms for sign in ((-1, 1) if active_z else (0,))]
        if len(images) != len(ids):
            return None
        # All reconstructed representatives must give genuinely distinct images.
        expected = [(vals[p[1]], vals[p[2]], sign*z) for p, sign in images]
        if len(set(expected)) != len(images):
            return None
        remaining = set(ids)
        match = []
        for image, q in zip(images, expected):
            candidates = [j for j in remaining if max(abs(a-b) for a,b in zip(Xq[j],q)) <= TOL]
            if len(candidates) != 1:
                return None
            j = candidates[0]
            remaining.remove(j)
            match.append((image, Xq[j]))
        if remaining:
            return None
        orbits.append(Orbit(vals, mult, z, active_z, perms, match))
        used.update(ids)
    return orbits if len(used) == len(Xq) else None


def invariant_rows(n):
    """Propose orthogonal invariant rows and check their exact expected dimension.

    If the chosen rows were dependent, every invariant Jacobian would have a
    null row combination and a strict Krawczyk inverse could not be verified.
    """
    import verify_rigorous as V
    pairs = V.choose_equations_by_degree(list(permutations(range(3))), 2, n)
    if pairs is None:
        return None
    rows = [(i,j,k) for i,j in pairs for k in range(0,n-i-j+1,2) if i+j+k]
    count = sum(1 for a in range(n//2+1) for b in range(n//3+1) for c in range(n//2+1)
                if 2*a+3*b+2*c <= n) - 1
    return rows if len(rows) == count and len(set(rows)) == count else None


def prove(n, Xq, Wq, *, variable_weights=False):
    """Return strict existence result, or a conservative failure reason."""
    mode = "prism-d3h-variable" if variable_weights else "prism-d3h-equal"
    bad = lambda why, **kw: dict(proved=False, mode=mode, reason=why, **kw)
    if not Wq or len(Xq) != len(Wq) or 0 in Wq:
        return bad("missing or zero stored weights")
    if not variable_weights:
        if min(Wq) <= 0:
            return bad("not a positive-weight stored rule")
        if len(set(Wq)) != 1:
            return bad("not an exactly equal positive-weight stored rule")
        weight = Fraction(1, len(Wq))
        if abs(Wq[0]-weight) > TOL:
            return bad("stored equal weights do not match prism volume")
    else:
        stored_weight = {tuple(p): w for p, w in zip(Xq, Wq)}
        if len(stored_weight) != len(Xq):
            return bad("duplicate stored points")
    try:
        F = _flint()
    except ImportError:
        return bad("python-flint is not installed")
    arb, arb_mat = F.arb, F.arb_mat
    one = arb(1)
    t0 = time.time()
    orbits = detect_orbits(Xq)
    if orbits is None:
        return bad("no complete rationally matched D3h orbit decomposition")
    idx = invariant_rows(n)
    if idx is None:
        return bad("could not select invariant basis rows")
    if variable_weights:
        idx = [(0, 0, 0)] + idx
        orbit_weights = []
        for o in orbits:
            supplied = [stored_weight[tuple(stored)] for _, stored in o.match]
            mean = sum(supplied)/len(supplied)
            if any(abs(w-mean) > TOL for w in supplied):
                return bad("weights differ inside a reconstructed D3h orbit")
            orbit_weights.append(mean)
    M = len(idx)
    offsets = np.cumsum([0]+[len(o.params)+int(variable_weights) for o in orbits])
    q = int(offsets[-1])
    info = dict(equations=M, unknowns=q, orbits=len(orbits))
    if not system_fits(M, q):
        return bad("invariant system exceeds available workspace or has too few variables", **info)
    if M == 0:
        return bad("constant case handled by generic proof", **info)
    scales = row_scale(idx)
    by_q = lambda x: arb(F.fmpq(x.numerator, x.denominator))
    if variable_weights:
        centre = [arb(by_q(v).mid()) for o, w0 in zip(orbits, orbit_weights)
                  for v in o.params+[w0]]
    else:
        w = by_q(weight)
        centre = [arb(by_q(v).mid()) for o in orbits for v in o.params]

    pairs = sorted(set((i,j) for i,j,_ in idx))
    pair_index = {p:a for a,p in enumerate(pairs)}
    rows = [(pair_index[i,j], k, sc) for (i,j,k),sc in zip(idx,scales)]

    def evaluate(params, jac=False, selected=None):
        # Centre: float Jacobian proposal, rigorous residual. Box: only the
        # requested interval columns; no dense Python matrix of Arb objects.
        residual = [arb(0) for _ in idx] if selected is None else None
        matrix = (np.empty((M,q)) if jac and selected is None else
                  arb_mat(M,len(selected)) if selected is not None else None)
        for oi,o in enumerate(orbits):
            start,end=int(offsets[oi]),int(offsets[oi+1])
            need = (list(range(end-start)) if selected is None and jac else
                    [j for j in range(end-start) if start+j in selected]
                    if selected is not None else [])
            if residual is None and not need:
                continue
            op=params[start:end]
            lam=o.bary(op,one)
            z=op[o.n_bary] if o.active_z else arb(0)
            copies=2 if o.active_z else 1
            weight_here=op[-1] if variable_weights else w
            mult=weight_here*copies
            vals,gradients=triangle_orbit_factors(n,pairs,lam,o,one,by_q,need,box=selected is not None)
            L=(centered_legendre_z if selected is not None else legendre_z)(n,z,one,arb(0))
            for k,(a,h,sc) in enumerate(rows):
                v=vals[a]*L[h][0]*sc
                if residual is not None:
                    residual[k] += mult*v
                for j in need:
                    if variable_weights and j==len(o.params):
                        term=copies*v
                    elif j<o.n_bary:
                        term=mult*gradients[j][a]*L[h][0]*sc
                    else:
                        term=mult*vals[a]*L[h][1]*sc
                    if selected is None:
                        matrix[k,start+j]=float(term.mid())
                    else:
                        matrix[k,selected[start+j]]=term
        if residual is not None and variable_weights:
            # First invariant is the constant; its exact integral is 1.
            residual[0] -= 1
        return residual,matrix

    try:
        res,J=evaluate(centre,True)
        cn=np.linalg.norm(J,axis=0)
        cn[cn==0]=1
        _,R,piv=qr(J/cn,pivoting=True,mode="economic")
        sel=sorted(piv[:M].tolist())
        del _,R,piv,cn
        inverse=np.linalg.inv(J[:,sel])
        del J
        if not np.all(np.isfinite(inverse)):
            return bad("nonfinite invariant inverse", **info)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError,MemoryError) as exc:
        return bad("initial invariant Jacobian: %s"%exc, **info)

    def vector(f):
        # Keep the precise Arb residual through centre refinement; even
        # the preconditioner columns are streamed rather than a full Arb copy.
        column=arb_mat(M,1,f)
        result=[]
        for start in range(0,M,COLUMN_BLOCK):
            cb=inverse[start:start+COLUMN_BLOCK]
            a=arb_mat(len(cb),M,map(float,cb.ravel()))*column
            result.extend(a[i,0] for i in range(len(cb)))
        return result

    def upper_float(a):
        return float(np.nextafter(float(abs(a).upper()),math.inf))

    cf=vector(res)
    for _ in range(3):
        if max(map(upper_float,cf)) < 1e-24:
            break
        for col,val in zip(sel,cf):
            centre[col]=arb((centre[col]-val).mid())
        res,_=evaluate(centre)
        cf=vector(res)
    step=max(map(upper_float,cf))
    if not math.isfinite(step):
        return bad("nonfinite invariant correction", **info)
    last=math.inf
    # The binary64 interval products are rigorous and fast. On a tight
    # enclosure the exact Arb product remains available if RAM permits it.
    backends = [False] if M >= COLUMN_BLOCK else []
    if system_fits(M,q,exact_product=True):
        backends.append(True)
    if not backends:
        backends.append(False)
    for exact_product in backends:
        C = arb_mat(M,M,map(float,inverse.ravel())) if exact_product else None
        for factor in (4.,40.,4000.):
            radius=max(step*factor,1e-40)
            rb=arb(radius)
            box=list(centre)
            for col in sel:
                box[col]=arb(centre[col].mid(),rb)
            def jacobian_blocks():
                for start in range(0,M,COLUMN_BLOCK):
                    selected={col:j for j,col in enumerate(sel[start:start+COLUMN_BLOCK])}
                    yield start,evaluate(box,True,selected)[1]
            if exact_product:
                row_sums=krawczyk_row_sums(C,jacobian_blocks())
            else:
                row_sums=float_row_sums(inverse,jacobian_blocks())
                if not np.all(np.isfinite(row_sums)):
                    continue
            ratios=[]
            ok=True
            for i in range(M):
                lhs=abs(cf[i])+arb(row_sums[i])*rb
                ratios.append(upper_float(lhs/rb))
                if not lhs < rb:
                    ok=False
            last=max(ratios)
            if not ok:
                continue
            # Bound distance of *all* generated coordinates including dependent
            # barycentric values, not just independent selected parameters.
            distance=0. if variable_weights else upper_float(by_q(abs(Wq[0]-weight)))
            pos, neg = True, False
            for oi,o in enumerate(orbits):
                start,end=int(offsets[oi]),int(offsets[oi+1])
                op = box[start:end]
                lam=o.bary(op,one)
                z=op[o.n_bary] if o.active_z else arb(0)
                if variable_weights:
                    weight_box=op[-1]
                    pos = pos and bool(weight_box > 0)
                    neg = neg or bool(weight_box < 0)
                for (p,sg),stored in o.match:
                    coords=(lam[p[1]],lam[p[2]],sg*z)
                    distance=max(distance,*(upper_float(a-by_q(b)) for a,b in zip(coords,stored)))
                    if variable_weights:
                        distance=max(distance,upper_float(weight_box-by_q(stored_weight[tuple(stored)])))
            # Prove the stored sign class over the exact solution box.
            if (min(Wq)>0 and not pos) or (min(Wq)<0 and not neg):
                return bad("strict weight sign enclosure failed", **info)
            return dict(proved=True,mode=mode,dist=distance,pos=pos,neg=neg,
                        weights_proved="P" if pos else "N",
                        seconds=round(time.time()-t0,2),**info)
    return bad("invariant Krawczyk test failed (ratio %.3g)"%last, **info)
