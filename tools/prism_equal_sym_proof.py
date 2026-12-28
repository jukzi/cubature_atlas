"""Bounded interval existence proof for full D3h triangular prisms.

Every invariant polynomial is a polynomial in the elementary symmetric
barycentric invariants e2,e3 and even powers of z. Their weighted degrees are
2,3,2. A basis of that space is selected from symmetrized orthogonal triangle
rows times even Legendre modes. The dimension is exact. A successful square
Krawczyk test implies independence of the selected nonconstant invariant rows
(their integrals vanish), hence proves every invariant, and therefore every
polynomial of the requested degree, by averaging over D3h.

For equal weights, weights are exactly 1/N and the constant equation is
automatic. Variable positive weights have one additional independent weight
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

from prism_proof import _flint, node_rows, row_scale

TOL = Fraction(1, 10**10)
MAX_ENTRIES = 5_000_000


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
    if not Wq or len(Xq) != len(Wq) or min(Wq) <= 0:
        return bad("not a positive-weight stored rule")
    if not variable_weights:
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
    if q < M or q*M > MAX_ENTRIES:
        return bad("invariant system outside bounded size", **info)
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

    def evaluate(params, jac=False, selected=None):
        # Jacobian is a float proposal at centre; selected interval columns on a box.
        residual = [arb(0) for _ in idx] if selected is None else None
        matrix = np.zeros((M,q)) if jac and selected is None else (
            [[arb(0) for _ in idx] for _ in idx] if selected is not None else None)
        for oi,o in enumerate(orbits):
            start, end = int(offsets[oi]), int(offsets[oi+1])
            need = list(range(end-start)) if selected is None else [j for j in range(end-start) if start+j in selected]
            if selected is not None and not need:
                continue
            op = params[start:end]
            lam = o.bary(op, one)
            z = op[o.n_bary] if o.active_z else arb(0)
            copies = 2 if o.active_z else 1
            weight_here = op[-1] if variable_weights else w
            mult = weight_here * copies
            for p in o.points:
                val, gr = node_rows(n,idx,lam[p[1]],lam[p[2]],z,jac)
                chains = {j: (by_q(o.derivative(p[1],j)), by_q(o.derivative(p[2],j)))
                          for j in need if jac and j < o.n_bary}
                for k,sc in enumerate(scales):
                    if residual is not None:
                        residual[k] += mult*val[k]*sc
                    if not jac:
                        continue
                    gx,gy,gz=gr[k]
                    for j in need:
                        if variable_weights and j == len(o.params):
                            term = copies*val[k]*sc
                        else:
                            if j < o.n_bary:
                                dx,dy=chains[j]
                                g=gx*dx+gy*dy
                            else:
                                g=gz
                            term=mult*g*sc
                        if selected is None:
                            matrix[k,start+j] += float(term.mid())
                        else:
                            matrix[k][selected[start+j]] += term
        if residual is not None and variable_weights:
            # First invariant is the constant; its exact integral is 1.
            residual[0] -= 1
        return residual,matrix

    try:
        res,J=evaluate(centre,True)
        cn=np.linalg.norm(J,axis=0)
        cn[cn==0]=1
        _,_,piv=qr(J/cn,pivoting=True,mode="economic")
        sel=sorted(piv[:M].tolist())
        inverse=np.linalg.inv(J[:,sel])
        C=arb_mat(M,M,[arb(float(x)) for x in inverse.ravel()])
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return bad("initial invariant Jacobian: %s"%exc, **info)
    selected={col:j for j,col in enumerate(sel)}

    def vector(f):
        a=C*arb_mat(M,1,f)
        return [a[i,0] for i in range(M)]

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
    identity=arb_mat(M,M,[arb(int(i==j)) for i in range(M) for j in range(M)])
    last=math.inf
    for factor in (4.,40.,4000.):
        radius=max(step*factor,1e-40)
        rb=arb(radius)
        box=list(centre)
        for col in sel:
            box[col]=arb(centre[col].mid(),rb)
        _,mat=evaluate(box,True,selected)
        E=identity-C*arb_mat(M,M,[v for row in mat for v in row])
        ratios=[]
        ok=True
        for i in range(M):
            lhs=abs(cf[i])+sum((abs(E[i,j]) for j in range(M)),arb(0))*rb
            ratios.append(upper_float(lhs/rb))
            if not lhs < rb:
                ok=False
        last=max(ratios)
        if not ok:
            continue
        # Bound distance of *all* generated coordinates including dependent
        # barycentric values, not just independent selected parameters.
        distance=0. if variable_weights else upper_float(by_q(abs(Wq[0]-weight)))
        for oi,o in enumerate(orbits):
            start,end=int(offsets[oi]),int(offsets[oi+1])
            op = box[start:end]
            lam=o.bary(op,one)
            z=op[o.n_bary] if o.active_z else arb(0)
            if variable_weights:
                weight_box=op[-1]
                if not weight_box > 0:
                    return bad("strict positive weight enclosure failed", **info)
            for (p,sg),stored in o.match:
                coords=(lam[p[1]],lam[p[2]],sg*z)
                distance=max(distance,*(upper_float(a-by_q(b)) for a,b in zip(coords,stored)))
                if variable_weights:
                    distance=max(distance,upper_float(weight_box-by_q(stored_weight[tuple(stored)])))
        return dict(proved=True,mode=mode,dist=distance,pos=True,neg=False,weights_proved="P",
                    seconds=round(time.time()-t0,2),**info)
    return bad("invariant Krawczyk test failed (ratio %.3g)"%last, **info)
