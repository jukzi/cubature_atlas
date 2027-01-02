"""Interval proof of cubature rules on the tesseract, pentatope and 4D unit ball.

For the 4D ball and 3-sphere the normalized monomial moments are rational.
The ball uses the same Krawczyk machinery, with a radial interiority check;
the sphere uses exact algebraic surface designs in verify_sphere3.py.
A proved rational enclosure of pi converts normalized results to physical weights.

Like the other proofs of the atlas it shows that an exact rule exists within a certified distance of the stored numbers and
that its weights have the stored signs; where the nodes lie is checked numerically (exact rational margin, tolerance INSIDE_TOL).

The tesseract also admits exact four-point orbits under simultaneous quarter turns in both planes and central inversion pairs (plus the origin).
For hyperball rules an exact coordinate-plane reflection can also reduce the independent monomial system.
For small-degree pentatope rules the verifier also checks exact orbits under one or two independent barycentric coordinate swaps; one representative
of each homogeneous barycentric monomial orbit suffices because the rule and exact measure share this symmetry.
Otherwise the stored rule must be invariant under the full group of the domain (hyperoctahedral group of order 384 on the tesseract, S5 of
order 120 on the pentatope, acting on the barycentric coordinates lambda = (x_1, .., x_4, 1 - sum x)); the proof is a Krawczyk test
in exact rational arithmetic (Python fractions, no rounding):
  * Unknowns: weight w_k and the free parameters p_k of every orbit k.  The orbit of the parameter vector p_k is generated from a
    template (tesseract: sorted absolute values, equal values and zeros as in the stored orbit; pentatope: the multiset of the five
    barycentric coordinates with the multiplicities of the stored orbit, the last value follows from sum lambda = 1), so the
    symmetric structure is kept exactly.  Every orbit point is an affine function of p_k.
  * Equations: the rule is exact for every polynomial of the degree <= n iff it is exact for a basis of the invariant polynomials
    of the group: on the tesseract the monomials x^a with sorted even exponents (sum a <= n), on the pentatope the products
    e_2^a e_3^b e_4^c e_5^d with 2a + 3b + 4c + 5d <= n of the elementary symmetric polynomials of the five barycentric coordinates
    (they generate the invariants, sum lambda = 1 is used).  The exact integrals are computed in rational arithmetic.
  * If there are more unknowns than equations, the unknowns of an affine subspace through the stored rule are fixed (pivoted QR of
    the float Jacobian chooses which ones), which gives a square system.
  * Krawczyk: with an approximate inverse Y of the Jacobian J(c) at the centre c (rational numbers, equal to the stored values up to
    the distance dev), the operator K(U) = c - Y f(c) + (I - Y J(U)) (U - c) maps the box U = c + [-rho, rho]^q into itself if
    z + (A + Y L) rho <= rho componentwise, z = |Y f(c)|, A = |I - Y J(c)|, L bounds |J(u) - J(c)| over U.  L follows from bounds
    of the first and second derivatives of the basis functions on the enlarged domain (Maclaurin bounds for the elementary
    symmetric polynomials), no interval evaluation on boxes is needed.
Result: an exact rule of the same structure (positive weights, same orbit structure) within the distance dist of the stored numbers
and a bound of the residual of the stored numbers: for all monomials |x^a| <= 1 and the sum norm of the gradient is <= n on the
domain, so the residual is at most (sum |dw| + n sum w |dx|_inf-sum) / volume; the largest deviation of node coordinates and weights
from the proven rule is dist.
"""
import itertools
import math
import os
from fractions import Fraction

import numpy as np

RES_TOL = 1e-11
INSIDE_TOL = 1e-12
INF = float("inf")
CLASS_TOL = 1e-9
VOLUME = {"tesseract": Fraction(16), "pentatope": Fraction(1, 24)}


def up(x):
    """Smallest float >= the fraction x."""
    f = float(x)
    if Fraction(f) < x:
        f = float(np.nextafter(f, INF))
    return f


# ---------------------------------------------------------------- orbits


def classes(values):
    """Group the values sorted in descending order into classes of equal values: (list of class ids per value, class means)."""
    ids, mean_items = [], []
    for v in values:
        if mean_items and abs(mean_items[-1][-1] - v) < CLASS_TOL:
            mean_items[-1].append(v)
        else:
            mean_items.append([v])
        ids.append(len(mean_items) - 1)
    return ids, mean_items


class Orbit:
    """Points of one orbit as affine functions of the parameters: coordinate c of point t is const[t][c] + sum_j D[t][c][j] p_j."""

    def __init__(self, dom, template, mult, nparam):
        self.dom = dom
        self.nparam = nparam
        self.mult = mult
        self.template = template
        self.points = []          # list of (const tuple, D tuple of tuples)


def tesseract_orbit(template, nparam):
    """template: class id (>= 0) or -1 (zero) per coordinate, sorted by descending value."""
    orb = Orbit("tesseract", template, None, nparam)
    seen = set()
    for perm in set(itertools.permutations(template)):
        nz = [c for c in range(4) if perm[c] >= 0]
        for signs in itertools.product((1, -1), repeat=len(nz)):
            sg = [0] * 4
            for c, s in zip(nz, signs):
                sg[c] = s
            key = (perm, tuple(sg))
            if key in seen:
                continue
            seen.add(key)
            const = tuple(Fraction(0) for _ in range(4))
            D = tuple(tuple(Fraction(sg[c]) if perm[c] == j else Fraction(0) for j in range(nparam)) for c in range(4))
            orb.points.append((const, D))
    return orb


def pentatope_orbit(mult):
    """mult: multiplicities of the classes (descending values); free parameters: the values of all classes but the last."""
    k = len(mult)
    nparam = k - 1
    template = [i for i, m in enumerate(mult) for _ in range(m)]
    orb = Orbit("pentatope", tuple(template), mult, nparam)
    for perm in sorted(set(itertools.permutations(template))):
        const, D = [], []
        for c in range(5):
            i = perm[c]
            if i < k - 1:
                const.append(Fraction(0))
                D.append(tuple(Fraction(1) if j == i else Fraction(0) for j in range(nparam)))
            else:
                const.append(Fraction(1, mult[-1]))
                D.append(tuple(Fraction(-mult[j], mult[-1]) for j in range(nparam)))
        orb.points.append((tuple(const), tuple(D)))
    return orb


def detect_orbits(dom, X, W, Xq):
    """Orbits of the stored rule: list of (Orbit, parameter centre, weight centre, [(stored point index, generated point index)]).
    Returns None with a reason if the rule is not invariant under the full group."""
    n = len(W)
    if dom in ("tesseract", "hyperball"):
        keyvals = np.sort(np.abs(X), axis=1)[:, ::-1]
    else:
        lam = np.hstack([X, 1.0 - X.sum(1, keepdims=True)])
        keyvals = np.sort(lam, axis=1)[:, ::-1]
    order = np.lexsort(np.round(keyvals, 7).T[::-1])
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if np.abs(keyvals[a] - keyvals[b]).max() < CLASS_TOL:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)
    out = []
    for g in groups:
        rep = keyvals[g].mean(axis=0)
        if dom in ("tesseract", "hyperball"):
            ids, items = classes([v if v >= CLASS_TOL else 0.0 for v in rep])
            zero = [i for i, items_i in enumerate(items) if items_i[0] == 0.0]
            cid, nxt = {}, 0
            for i in range(len(items)):
                if i in zero:
                    cid[i] = -1
                else:
                    cid[i] = nxt
                    nxt += 1
            template = tuple(cid[i] for i in ids)
            orb = tesseract_orbit(template, nxt)
        else:
            ids, items = classes(list(rep))
            mult = tuple(len(it) for it in items)
            orb = pentatope_orbit(mult)
        if len(orb.points) != len(g) or np.ptp(W[g]) > 1e-9 * max(1.0, abs(W[g]).max()):
            return None, "orbit of %d points with pattern %s has %d stored points or unequal weights" % (len(orb.points), orb.template, len(g))
        # exact centre: class means of the stored values (Fractions)
        sub = [Xq[i] for i in g]
        if dom in ("tesseract", "hyperball"):
            vals = []
            nclass = max(orb.template) + 1 if max(orb.template) >= 0 else 0
            acc = [[] for _ in range(nclass)]
            for p in sub:
                srt = sorted((abs(v) for v in p), reverse=True)
                for c, cl_id in enumerate(orb.template):
                    if cl_id >= 0:
                        acc[cl_id].append(srt[c])
            vals = [sum(a) / len(a) for a in acc]
        else:
            lam_sub = [tuple(p) + (1 - sum(p),) for p in sub]
            acc = [[] for _ in orb.mult]
            for p in lam_sub:
                srt = sorted(p, reverse=True)
                pos = 0
                for i, m in enumerate(orb.mult):
                    acc[i].extend(srt[pos:pos + m])
                    pos += m
            vals = [sum(a) / len(a) for a in acc[:-1]]
        w0 = sum(Fraction(float(w)) for w in W[g]) / len(g)
        out.append((orb, vals, w0, g))
    return out, None


def point_coords(orb, t, p):
    const, D = orb.points[t]
    return [const[c] + sum(D[c][j] * p[j] for j in range(orb.nparam)) for c in range(len(const))]


# ---------------------------------------------------------------- bases


class Tesseract:
    dim = 4
    ncoord = 4
    invariant = False

    def __init__(self, n):
        self.n = n
        self.exps = [a for a in itertools.product(range(0, n + 1, 2), repeat=4) if sum(a) <= n and list(a) == sorted(a, reverse=True)]
        self.integrals = []
        for a in self.exps:
            v = Fraction(1)
            for e in a:
                v *= Fraction(2, e + 1)
            self.integrals.append(v)

    def value_grad(self, x, grad=True):
        """Values of the basis functions and their gradients (lists per function) at the point x (Fractions)."""
        pw = [[Fraction(1)] for _ in range(4)]
        for c in range(4):
            for _ in range(self.n):
                pw[c].append(pw[c][-1] * x[c])
        vals, grads = [], []
        for a in self.exps:
            f = [pw[c][a[c]] for c in range(4)]
            v = f[0] * f[1] * f[2] * f[3]
            g = []
            for c in range(4 if grad else 0):
                if a[c] == 0:
                    g.append(Fraction(0))
                else:
                    t = a[c] * pw[c][a[c] - 1]
                    for c2 in range(4):
                        if c2 != c:
                            t *= f[c2]
                    g.append(t)
            vals.append(v)
            grads.append(g)
        return vals, grads

    def bounds(self, sup):
        """Upper bounds over the points with |x_c| <= sup (a Fraction >= 1) of the sum norm of the gradient and of the sum of
        the absolute second derivatives, per basis function."""
        g1, h = [], []
        for a in self.exps:
            d = sum(a)
            g1.append(d * sup ** max(d - 1, 0))
            h.append(d * d * sup ** max(d - 2, 0))
        return g1, h


def elementary(k, vals):
    """Elementary symmetric polynomial e_k of the list vals."""
    e = [Fraction(1)] + [Fraction(0)] * k
    for v in vals:
        for i in range(k, 0, -1):
            e[i] += e[i - 1] * v
    return e


class Pentatope:
    dim = 4
    ncoord = 5
    invariant = True       # every basis function is invariant under the group: one point per orbit suffices
    GEN = (2, 3, 4, 5)

    def __init__(self, n):
        self.n = n
        self.exps = [t for t in itertools.product(range(n // 2 + 1), range(n // 3 + 1), range(n // 4 + 1), range(n // 5 + 1))
                     if 2 * t[0] + 3 * t[1] + 4 * t[2] + 5 * t[3] <= n]
        self.integrals = self._integrals()

    def _integrals(self):
        e = {k: {} for k in self.GEN}
        for k in self.GEN:
            for s in itertools.combinations(range(5), k):
                e[k][tuple(1 if c in s else 0 for c in range(5))] = 1
        polys = {(0, 0, 0, 0): {(0, 0, 0, 0, 0): 1}}
        fact = [math.factorial(i) for i in range(self.n + 6)]

        def poly(t):
            if t in polys:
                return polys[t]
            i = next(i for i in range(4) if t[i] > 0)
            prev = list(t)
            prev[i] -= 1
            base = poly(tuple(prev))
            res = {}
            for ex, c in base.items():
                for ex2, c2 in e[self.GEN[i]].items():
                    key = tuple(a + b for a, b in zip(ex, ex2))
                    res[key] = res.get(key, 0) + c * c2
            polys[t] = res
            return res

        out = []
        for t in self.exps:
            total = Fraction(0)
            for ex, c in poly(t).items():
                num = 1
                for a in ex:
                    num *= fact[a]
                total += Fraction(c * num, fact[sum(ex) + 4])
            out.append(total)
        return out

    def value_grad(self, lam, grad=True):
        e = elementary(5, lam)                       # e[0..5]
        de = []                                      # de[c][k] = e_{k-1}(lam without c)
        for c in range(5 if grad else 0):
            rest = elementary(4, [lam[i] for i in range(5) if i != c])
            de.append(rest)
        ek = {k: e[k] for k in self.GEN}
        pw = {k: [Fraction(1)] for k in self.GEN}
        for k in self.GEN:
            for _ in range(self.n // k):
                pw[k].append(pw[k][-1] * ek[k])
        vals, grads = [], []
        for t in self.exps:
            fac = [pw[self.GEN[i]][t[i]] for i in range(4)]
            v = fac[0] * fac[1] * fac[2] * fac[3]
            g = []
            for c in range(5 if grad else 0):
                s = Fraction(0)
                for i in range(4):
                    if t[i] == 0:
                        continue
                    k = self.GEN[i]
                    term = t[i] * pw[k][t[i] - 1] * de[c][k - 1]
                    for i2 in range(4):
                        if i2 != i:
                            term *= fac[i2]
                    s += term
                g.append(s)
            vals.append(v)
            grads.append(g)
        return vals, grads

    def bounds(self, sup):
        """sup = bound of the sum |lambda_c| over the points (a Fraction >= 1)."""
        S = sup
        E = {k: Fraction(math.comb(5, k)) * (S / 5) ** k for k in self.GEN}
        D = {k: Fraction(math.comb(4, k - 1)) * (S / 4) ** (k - 1) for k in self.GEN}
        F = {k: (Fraction(math.comb(3, k - 2)) * (S / 3) ** (k - 2) if k >= 2 else Fraction(0)) for k in self.GEN}
        g1, h = [], []
        for t in self.exps:
            n = dict(zip(self.GEN, t))

            def prod(skip=()):
                r = Fraction(1)
                for k in self.GEN:
                    r *= E[k] ** (n[k] - sum(1 for s in skip if s == k))
                return r

            def pr(skip):
                r = Fraction(1)
                for k in self.GEN:
                    ex = n[k] - sum(1 for s in skip if s == k)
                    if ex < 0:
                        return Fraction(0)
                    r *= E[k] ** ex
                return r

            first = Fraction(0)
            for k in self.GEN:
                if n[k]:
                    first += n[k] * D[k] * pr((k,))
            second = Fraction(0)
            for k in self.GEN:
                if n[k]:
                    second += n[k] * F[k] * pr((k,))
                    if n[k] > 1:
                        second += n[k] * (n[k] - 1) * D[k] * D[k] * pr((k, k))
                for l in self.GEN:
                    if l != k and n[k] and n[l]:
                        second += n[k] * n[l] * D[k] * D[l] * pr((k, l))
            g1.append(5 * first)
            h.append(25 * second)
        return g1, h


# ---------------------------------------------------------------- the proof


NEWTON_STEPS = 3
PRECISION = Fraction(1, 2 ** 140)


def _central_integer_residual(basis, orbits):
    """Exact monomial residual with common coordinate/weight denominators.

    At fixed total degree d, every weighted monomial has denominator
    Dw*Dx**d.  Accumulate integer numerators, then reduce just once per
    equation instead of performing a rational gcd for every node/monomial.
    Arbitrary non-decimal inputs with huge LCMs use the rational fallback.
    """
    import flint
    Z = flint.fmpz
    dx = dw = 1
    for orb, vals, w, g in orbits:
        dw = math.lcm(dw, w.denominator)
        for v in vals:
            dx = math.lcm(dx, v.denominator)
        if max(dx.bit_length(), dw.bit_length()) > 512:
            return None
    n = basis.n
    exps = basis.exps
    # Pair products reuse the first two and last two powers.
    pairs = [(a,b) for a in range(n+1) for b in range(n+1-a)]
    index = {ab:i for i,ab in enumerate(pairs)}
    terms = [(index[a,b],index[c,d]) for a,b,c,d in exps]
    out = [Z(0) for _ in terms]
    for orb, vals, w, g in orbits:
        weight = Z(w.numerator*(dw//w.denominator)*len(orb.points))
        x = [Z(v.numerator*(dx//v.denominator)) for v in vals] if vals else [Z(0)]*4
        powers = [[Z(1)] for _ in range(4)]
        for i in range(4):
            for _ in range(n):
                powers[i].append(powers[i][-1]*x[i])
        left = [weight*powers[0][a]*powers[1][b] for a,b in pairs]
        right = [powers[2][c]*powers[3][d] for c,d in pairs]
        for m,(i,j) in enumerate(terms):
            out[m] += left[i]*right[j]
    den = [dw*dx**d for d in range(n+1)]
    return [Fraction(int(v),den[sum(a)])-I for v,a,I in zip(out,exps,basis.integrals)]


def _central_exact_fmpq(basis, orbits, want_jac):
    """Exact rational monomial moments for an inversion-invariant basis."""
    try:
        import flint
    except ImportError:
        return None
    if not want_jac:
        integer = _central_integer_residual(basis, orbits)
        if integer is not None:
            return integer, None
    Q=flint.fmpq
    def q(v):return Q(v.numerator,v.denominator)
    def f(v):return Fraction(int(v.numerator),int(v.denominator))
    M=len(basis.exps)
    out=[-q(v) for v in basis.integrals]
    cols=[]
    for orb,vals,w0,g in orbits:
        mult=len(orb.points); w=q(w0)*mult
        x=[q(v) for v in vals] if vals else [Q(0)]*4
        powers=[[Q(1)] for _ in range(4)]
        for i in range(4):
            for k in range(basis.n):powers[i].append(powers[i][-1]*x[i])
        W=[]; P=[[] for _ in vals]
        for m,a in enumerate(basis.exps):
            v=math.prod(powers[i][a[i]] for i in range(4)); out[m]+=w*v
            if want_jac:
                W.append(f(mult*v))
                for j in range(len(vals)):
                    P[j].append(f(w*a[j]*math.prod(powers[i][a[i]-(i==j)] for i in range(4))) if a[j] else Fraction(0))
        if want_jac:cols.extend([W]+P)
    return [f(v) for v in out],[list(r) for r in zip(*cols)] if want_jac else None


def residual_jacobian(basis, orbits, want_jac):
    """Residual f(c) of the equations at the centre and, if wanted, the Jacobian (rows: equations, columns: all unknowns)."""
    if isinstance(basis,(CentralBasis,GeneralBoxBasis)):
        fast=_central_exact_fmpq(basis,orbits,want_jac)
        if fast is not None:return fast
    M = len(basis.exps)
    S, T = [], []
    for k, (orb, vals, w0, g) in enumerate(orbits):
        Sk = [Fraction(0)] * M
        Tk = [[Fraction(0)] * orb.nparam for _ in range(M)]
        # an invariant basis function has the same value at all points of an orbit, and the orbit sum is N times the value at one
        # point as a function of the parameters, so its derivative is N times the derivative at that point
        pts = range(1) if basis.invariant else range(len(orb.points))
        mult = len(orb.points) if basis.invariant else 1
        for t in pts:
            x = point_coords(orb, t, vals)
            bv, bg = basis.value_grad(x, want_jac)
            D = orb.points[t][1]
            for m in range(M):
                Sk[m] += mult * bv[m]
                if want_jac:
                    for j in range(orb.nparam):
                        d = Fraction(0)
                        for c in range(basis.ncoord):
                            if D[c][j]:
                                d += bg[m][c] * D[c][j]
                        Tk[m][j] += mult * d
        S.append(Sk)
        T.append(Tk)
    f = [-basis.integrals[m] for m in range(M)]
    q = sum(1 + orb.nparam for (orb, vals, w0, g) in orbits)
    Jc = [[Fraction(0)] * q for _ in range(M)] if want_jac else None
    col = 0
    for k, (orb, vals, w0, g) in enumerate(orbits):
        for m in range(M):
            f[m] += w0 * S[k][m]
            if want_jac:
                Jc[m][col] = S[k][m]
                for j in range(orb.nparam):
                    Jc[m][col + 1 + j] = w0 * T[k][m][j]
        col += 1 + orb.nparam
    return f, Jc


def approximate_inverse(Jf, M, q, *, allow_precise=False):
    """(indices of the M unknowns that stay free, float approximate inverse of the square Jacobian) or (None, reason)."""
    from scipy.linalg import qr
    scale = np.abs(Jf).max(axis=0)
    scale[scale == 0] = 1.0
    if q > M:
        _, piv = qr(Jf / scale, mode="r", pivoting=True)
        free = sorted(int(i) for i in piv[:M])
    else:
        free = list(range(q))
    Jsf = Jf[:, free]
    rs = np.abs(Jsf).max(axis=1)
    rs[rs == 0] = 1.0
    cs = np.abs(Jsf / rs[:, None]).max(axis=0)
    cs[cs == 0] = 1.0
    Jn = Jsf / rs[:, None] / cs[None, :]
    cond = np.linalg.cond(Jn)
    if cond > 1e13:
        # A floating-point condition estimate cannot establish singularity.
        # Only the independently certified Arb inverse may pass this case.
        if allow_precise:
            return free, None
        return None, "Jacobian is numerically singular (condition %.1e)" % cond
    # J = Dr Jn Dc, so J^-1 = Dc^-1 Jn^-1 Dr^-1
    return free, (np.linalg.inv(Jn) / cs[:, None]) / rs[None, :]


def move_centre(orbits, free, delta):
    """Centre vector of all unknowns after the step -delta of the free unknowns (rounded to 2^-300)."""
    centre = []
    for (orb, vals, w0, g) in orbits:
        centre.append(w0)
        centre.extend(vals)
    for i, d in zip(free, delta):
        v = centre[i] - d
        centre[i] = Fraction(round(v / PRECISION)) * PRECISION
    return centre


def rebuild_orbits(orbits, centre):
    out, col = [], 0
    for (orb, vals, w0, g) in orbits:
        out.append((orb, centre[col + 1:col + 1 + orb.nparam], centre[col], g))
        col += 1 + orb.nparam
    return out


def _aq(v):
    import flint
    if isinstance(v,(float,np.floating)):
        # Arb's double constructor represents the exact binary64 value.
        # Avoid creating an intermediate fmpq for every inverse entry.
        return flint.arb(float(v))
    return flint.arb(flint.fmpq(v.numerator,v.denominator))


def _amat(rows):
    import flint
    return flint.arb_mat(len(rows),len(rows[0]),[_aq(x) for r in rows for x in r])


def _aup(v):
    m,e=abs(v).upper().man_exp()
    return Fraction(int(m))*Fraction(2)**int(e)



def central_jf(basis,orbits):
    """Float Jacobian ONLY to select the subsequently certified preconditioner."""
    E=np.array(basis.exps,dtype=int)
    cols=[]
    for orb,vals,w0,g in orbits:
        x=np.array(vals if vals else [0]*4,dtype=float)
        cols.append(len(orb.points)*np.prod(x[None,:]**E,axis=1))
        for j in range(len(vals)):
            powers=E.copy();powers[:,j]=np.maximum(powers[:,j]-1,0)
            cols.append(float(w0)*len(orb.points)*E[:,j]*np.prod(x[None,:]**powers,axis=1))
    return np.column_stack(cols)


def central_arb_columns(basis,orbits,unknowns,free):
    """Every entry rigorously encloses exact rational Jacobian at the centre."""
    import flint
    cols=[]; cache={}
    for i in free:
        kind,k,j=unknowns[i]
        if k not in cache:
            orb,vals,w0,g=orbits[k]
            x=[_aq(v) for v in vals] if vals else [flint.arb(0)]*4
            p=[]
            for v in x:
                pw=[flint.arb(1)]
                for _ in range(basis.n):pw.append(pw[-1]*v)
                p.append(pw)
            m=len(orb.points);cache[k]=(p,m,_aq(w0)*m)
        pw,m,w=cache[k];out=[]
        for a in basis.exps:
            if kind=="w":out.append(m*pw[0][a[0]]*pw[1][a[1]]*pw[2][a[2]]*pw[3][a[3]])
            elif a[j]:
                e=list(a);e[j]-=1
                out.append(w*a[j]*pw[0][e[0]]*pw[1][e[1]]*pw[2][e[2]]*pw[3][e[3]])
            else:out.append(flint.arb(0))
        cols.append(out)
    return flint.arb_mat(len(basis.exps),len(cols),[x for row in zip(*cols) for x in row])


def _dyadic_scaled_floor(v, precision):
    m,e=v.man_exp();m,e=int(m),int(e)+precision
    return m<<e if e>=0 else m>>(-e)


def _central_exact_integer_columns(basis, orbits, unknowns, free, precision):
    """Floor J*2**precision exactly, by common denominators per orbit.

    For a monomial of degree d, x=U/D makes its value prod(U**a)/D**d;
    a coordinate derivative has degree d-1 and a factor a[j]*w.
    This constructs B=floor(J*2**precision) without interval rounding,
    so the componentwise remainder F=J*2**precision-B lies in [0,1).
    """
    import flint
    Z = flint.fmpz
    M = len(basis.exps)
    n = basis.n
    scale_num = Z(1 << max(precision, 0))
    scale_den = Z(1 << max(-precision, 0))
    exps = basis.exps
    degrees = [sum(a) for a in exps]
    cols = []
    previous = None
    for i in free:
        kind, k, j = unknowns[i]
        if k != previous:
            orb, vals, w, g = orbits[k]
            D = math.lcm(*(v.denominator for v in vals))
            # The stored decimal and refined dyadic inputs are modest;
            # keep the Arb enclosure fallback for exotic large rationals.
            if max(D.bit_length(), w.denominator.bit_length()) > 512:
                return None
            x = [Z(v.numerator*(D//v.denominator)) for v in vals] if vals else [Z(0)]*4
            powers = [[Z(1)] for _ in range(4)]
            for c in range(4):
                for _ in range(n):
                    powers[c].append(powers[c][-1]*x[c])
            den = [scale_den*Z(D)**d for d in range(n+1)]
            pden = [v*w.denominator for v in den]
            m = scale_num*len(orb.points)
            wm = m*w.numerator
            previous = k
        p0,p1,p2,p3 = powers
        if kind == "w":
            col = [int(m*p0[a]*p1[b]*p2[c]*p3[d]//den[degree])
                   for (a,b,c,d),degree in zip(exps,degrees)]
        else:
            col = []
            for a,degree in zip(exps,degrees):
                if a[j]:
                    e0,e1,e2,e3 = a
                    if j == 0: e0 -= 1
                    elif j == 1: e1 -= 1
                    elif j == 2: e2 -= 1
                    else: e3 -= 1
                    col.append(int(wm*a[j]*p0[e0]*p1[e1]*p2[e2]*p3[e3]//pden[degree-1]))
                else:
                    col.append(0)
        cols.append(col)
    entries = [v for row in zip(*cols) for v in row]
    return flint.fmpz_mat(M,len(cols),entries), sum(map(abs,entries))


def central_integer_rows(Yq,basis,orbits,unknowns,free,block_size=768,column_block=768,precision=96,left_precision=48,cache_entries=8_000_000):
    """Exact dyadic product: Y=(A+E)/Sy, J=(B+F)/Sj, |E|<1, |F|<=r.
    Integer part computed exactly; row error bound width*r*(sum|A_i|+M)+sum|B|.
    """
    import flint
    M=len(free);den=1<<(precision+left_precision);totals=[0]*M
    def leftblock(start):
        data=[];sums=[]
        rows=Yq[start:start+block_size]
        if isinstance(rows,np.ndarray) and rows.dtype==np.float64 and left_precision>=0:
            with np.errstate(over="ignore"):
                scaled=np.ldexp(rows,left_precision)
            # Binary64 times a power of two is exact if finite (positive
            # exponent cannot underflow). floor is exact on its dyadic value;
            # convert to arbitrary integers, never fixed-width int64.
            if np.all(np.isfinite(scaled)):
                for row in np.floor(scaled):
                    a=list(map(int,row));sums.append(sum(map(abs,a)));data.extend(a)
                return flint.fmpz_mat(len(sums),M,data),sums
        for row in rows:
            a=[]
            for v in row:
                if isinstance(v,(float,np.floating)):num,d=float(v).as_integer_ratio()
                else:num,d=v.numerator,v.denominator
                a.append((num<<left_precision)//d)
            sums.append(sum(map(abs,a)));data.extend(a)
        return flint.fmpz_mat(len(sums),M,data),sums
    left=[leftblock(i) for i in range(0,M,block_size)] if M*M<=cache_entries else None
    with flint.ctx.workprec(180):
        for col in range(0,M,column_block):
            end=min(M,col+column_block);width=end-col
            exact = _central_exact_integer_columns(basis,orbits,unknowns,free[col:end],precision)
            r=1
            if exact is not None:
                B,bsum=exact
                del exact
            else:
                J=central_arb_columns(basis,orbits,unknowns,free[col:end]);vals=[]
                for i in range(M):
                    for j in range(width):
                        v=J[i,j];vals.append(_dyadic_scaled_floor(v.mid(),precision));r=max(r,_dyadic_scaled_floor(v.rad(),precision)+2)
                bsum=sum(map(abs,vals));B=flint.fmpz_mat(M,width,vals);del J,vals
            for k,start in enumerate(range(0,M,block_size)):
                A,asums=left[k] if left is not None else leftblock(start);P=A*B
                for i,asum in enumerate(asums,start):
                    total=sum(abs((den if i==j else 0)-int(P[i-start,j-col])) for j in range(col,end))
                    totals[i]+=total+width*r*(asum+M)+bsum
                del P,A
            del B
    return [Fraction(v,den) for v in totals]


def central_stream_rows(Yq,basis,orbits,unknowns,free,block_size=384,column_block=384):
    """Fallback Arb product with the same conservative interval row sum."""
    import flint
    M=len(free)
    with flint.ctx.workprec(180):
        total=[flint.arb(0) for _ in range(M)]
        def make_left(i):return _amat(Yq[i:i+block_size])
        left=[make_left(i) for i in range(0,M,block_size)] if M*M<=8_000_000 else None
        for col in range(0,M,column_block):
            stop=min(M,col+column_block);J=central_arb_columns(basis,orbits,unknowns,free[col:stop])
            for k,start in enumerate(range(0,M,block_size)):
                A=left[k] if left is not None else make_left(start);P=A*J
                for i in range(start,min(M,start+block_size)):
                    total[i]+=sum(abs((1 if i==j else 0)-P[i-start,j-col]) for j in range(col,stop))
                del P,A
            del J
        return [_aup(v) for v in total]


def central_integer_rows_adaptive(Yq,basis,orbits,unknowns,free):
    out=central_integer_rows(Yq,basis,orbits,unknowns,free)
    if max(out)>=Fraction(1,4):out=central_stream_rows(Yq,basis,orbits,unknowns,free)
    return out


def _arb_residual_rows(Yq,Js,M):
    import flint
    with flint.ctx.workprec(180):
        Y=_amat(Yq)
        total=[flint.arb(0) for _ in range(M)]
        for start in range(0,M,128):
            stop=min(M,start+128)
            P=Y*_amat([r[start:stop] for r in Js])
            for i in range(M):
                total[i]+=sum(abs((1 if i==j else 0)-P[i,j-start]) for j in range(start,stop))
        return [_aup(v) for v in total]


def _arb_apply(Yq,f,M):
    import flint
    with flint.ctx.workprec(180):
        P=_amat(Yq)*_amat([[x] for x in f]); mid=[]; upper=[]
        for i in range(M):
            v=P[i,0]; m,e=v.mid().man_exp()
            mid.append(Fraction(round(Fraction(int(m))*Fraction(2)**(int(e)+200)),1<<200));upper.append(_aup(v))
        return mid,upper


def _arb_l_rows(Ysum,Lrows):
    import flint
    with flint.ctx.workprec(180):
        P=_amat(Ysum)*_amat([[x] for x in Lrows]); return [_aup(P[i,0]) for i in range(len(Lrows))]


def residual_product(Yq, Js, M):
    """Exact Fraction upper bounds of |I - Y J| using Arb ball arithmetic."""
    import flint
    with flint.ctx.workprec(180):
        P = _amat(Yq) * _amat(Js)
        return [[_aup((1 if i == j else 0) - P[i, j]) for j in range(M)] for i in range(M)]


def apply_vector(Yq, f, M):
    """Rounded dyadic Newton step and certified upper bounds of |Y f|."""
    return _arb_apply(Yq, f, M)


def ysum_l(Ysum, L, M):
    """Exact Fraction upper bounds of Ysum L, entrywise, using Arb."""
    import flint
    with flint.ctx.workprec(180):
        P = _amat(Ysum) * _amat(L)
        return [[_aup(P[i, j]) for j in range(M)] for i in range(M)]


def _round_scaled_dyadic(m, shift):
    """Nearest integer to m*2**shift, with exact ties to even."""
    if shift >= 0:
        return m << shift
    divisor = 1 << (-shift)
    rounded, remainder = divmod(m, divisor)
    twice = 2 * remainder
    if twice > divisor or (twice == divisor and rounded % 2):
        rounded += 1
    return rounded


def precise_inverse(Js, M, digits=70, bits=200, *, enclosed_matrix=None):
    """Compute an Arb inverse and round its midpoint to exact dyadics.

    The inverse is only a candidate preconditioner: the Krawczyk residual
    is independently enclosed with the rounded rational entries.
    """
    import flint
    # An ill-conditioned but nonsingular exact Jacobian may need more
    # guard digits before Arb can certify the inverse enclosure.
    for precision in (digits, 2 * digits, 4 * digits):
        with flint.ctx.workdps(precision):
            try:
                B = (enclosed_matrix() if enclosed_matrix is not None else _amat(Js)).inv()
            except ZeroDivisionError:
                continue
            result = []
            for i in range(M):
                row = []
                for j in range(M):
                    m, e = B[i, j].mid().man_exp()
                    scaled = _round_scaled_dyadic(int(m), int(e) + bits)
                    row.append(Fraction(scaled, 1 << bits))
                result.append(row)
            return result
    raise ZeroDivisionError("Arb could not enclose the exact Jacobian inverse")


class QuarterTurnBasis(Tesseract):
    """Simultaneously rotate both coordinate pairs by 90 degrees.

    Odd total degrees cancel under the half turn. For even degrees a
    quarter turn swaps the two exponents in each pair with sign
    (-1)^(a+c). Keep one representative, dropping negative fixed points.
    """

    def __init__(self, n):
        self.n = n
        self.exps = []
        self.integrals = []
        for powers in itertools.product(range(n + 1), repeat=4):
            if sum(powers) > n or sum(powers) % 2:
                continue
            a, b, c, d = powers
            rotated = (b, a, d, c)
            if powers > rotated or (powers == rotated and (a + c) % 2):
                continue
            self.exps.append(powers)
            factors = [Fraction(0) if e % 2 else Fraction(2, e + 1) for e in powers]
            self.integrals.append(math.prod(factors))


def quarter_turn_orbits(Xq, Wq):
    """Require exact, distinct four-point orbits with equal decimal weights."""
    index = {tuple(p): i for i, p in enumerate(Xq)}
    if len(index) != len(Xq):
        return None
    orb = Orbit("tesseract", None, None, 4)
    rows = [tuple(Fraction(i == j) for j in range(4)) for i in range(4)]
    for _ in range(4):
        orb.points.append(((Fraction(0),) * 4, tuple(rows)))
        a, b, c, d = rows
        rows = [tuple(-v for v in b), a, tuple(-v for v in d), c]
    result = []
    for i, p in enumerate(Xq):
        if tuple(p) not in index:
            continue
        group = []
        for t in range(4):
            j = index.pop(tuple(point_coords(orb, t, p)), None)
            if j is None or Wq[j] != Wq[i]:
                return None
            group.append(j)
        result.append((orb, list(p), Wq[i], group))
    return result


class CentralBasis(Tesseract):
    """All even-total-degree monomials generate the invariants of inversion."""
    invariant = True

    def __init__(self, n):
        self.n = n
        self.exps = [a for a in itertools.product(range(n + 1), repeat=4)
                     if sum(a) <= n and sum(a) % 2 == 0]
        self.integrals = [math.prod(Fraction(0) if e % 2 else Fraction(2, e + 1) for e in a)
                          for a in self.exps]


def central_orbits(Xq, Wq):
    """Pair every stored point bijectively with a distinct near-antipode.
    Exact orbit centres are averaged, and the proof's final distance
    incorporates the full displacement from the stored decimals.
    """
    from scipy.spatial import cKDTree
    X = np.array(Xq, dtype=float)
    if len(set(map(tuple, Xq))) != len(Xq):
        return None
    tree = cKDTree(X)
    dist, match = tree.query(-X, p=np.inf)
    if np.max(dist) >= CLASS_TOL or any(match[match[i]] != i for i in range(len(Xq))):
        return None
    orb = Orbit("tesseract", None, None, 4)
    for sign in (1, -1):
        orb.points.append(((Fraction(0),) * 4,
                            tuple(tuple(Fraction(sign * (i == j)) for j in range(4)) for i in range(4))))
    orb.fixed_match = True
    center = Orbit("tesseract", None, None, 0)
    center.fixed_match = True
    center.points.append(((Fraction(0),) * 4, ((),) * 4))
    result = []
    for i, j in enumerate(match):
        if j < i:
            continue
        if j == i:
            if max(abs(x) for x in Xq[i]) >= Fraction(CLASS_TOL):
                return None
            result.append((center, [], Wq[i], [i]))
        else:
            if abs(Wq[i] - Wq[j]) >= Fraction(CLASS_TOL) * max(1, abs(Wq[i]), abs(Wq[j])):
                return None
            vals = [(x-y)/2 for x, y in zip(Xq[i], Xq[j])]
            result.append((orb, vals, (Wq[i]+Wq[j])/2, [i,j]))
    return result


class GeneralBoxBasis(Tesseract):
    invariant = True
    def __init__(self,n):
        self.n=n
        self.exps=[a for a in itertools.product(range(n+1),repeat=4) if sum(a)<=n]
        self.integrals=[math.prod(Fraction(0) if e%2 else Fraction(2,e+1) for e in a) for a in self.exps]

class GeneralSimplexBasis(GeneralBoxBasis):
    def __init__(self,n):
        super().__init__(n)
        self.integrals=[Fraction(math.prod(math.factorial(k) for k in a),math.factorial(sum(a)+4)) for a in self.exps]


class PairSimplexBasis:
    """Degree-n homogeneous barycentric monomials, one per swap orbit.

    The degree-n homogeneous monomials on sum(lambda)=1 span all polynomials
    of degree at most n, by insertion of powers of sum(lambda). Since the
    integral and the candidate rule are invariant under the selected coordinate
    swaps, verifying just one representative of each orbit is sufficient.
    """
    dim = 4
    ncoord = 5
    invariant = False

    def __init__(self, n, pairs):
        self.n = n
        self.exps = [a + (n-sum(a),) for a in itertools.product(range(n+1), repeat=4)
                     if sum(a) <= n]
        self.exps = [a for a in self.exps if all(a[i] <= a[j] for i,j in pairs)]
        self.integrals = [Fraction(math.prod(math.factorial(k) for k in a),
                                   math.factorial(n+4)) for a in self.exps]

    def value_grad(self, x, grad=True):
        pw = [[v**j for j in range(self.n+1)] for v in x]
        vals = [math.prod(pw[i][a[i]] for i in range(5)) for a in self.exps]
        grads = [[a[j]*math.prod(pw[i][a[i]-(i==j)] for i in range(5)) if a[j]
                  else Fraction(0) for j in range(5)] for a in self.exps] if grad else []
        return vals, grads

    def bounds(self, sup):
        # On sum(abs(lambda)) <= sup every |lambda_i| <= sup.
        # Row l1 gradient and Hessian bounds are the sum of monomial factors.
        d = self.n
        return ([d*sup**max(d-1, 0)]*len(self.exps),
                [d*d*sup**max(d-2, 0)]*len(self.exps))


class CyclicSimplexBasis(PairSimplexBasis):
    """Each cyclic shift of a homogeneous exponent gives the same moment
    on the simplex and on every full cyclic orbit, including after refinement.
    """
    def __init__(self, n):
        super().__init__(n, ())
        self.exps = [a for a in self.exps if a == min(a[i:] + a[:i] for i in range(5))]
        self.integrals = [Fraction(math.prod(math.factorial(k) for k in a),
                                   math.factorial(n+4)) for a in self.exps]


def paired_simplex_orbits(Xq, Wq, pairs, *, cyclic=False):
    """Reconstruct barycentric orbits for one or two swaps or a five-cycle.

    Each candidate must match every point and weight bijectively; accidental
    missing permutations are rejected. Only the equalities required by the
    selected subgroup are imposed. Matching tolerances are the existing class
    tolerance; final stored residual and certified distance are unchanged.
    """
    if any(w <= 0 for w in Wq):
        return None
    lambdas = [tuple(x)+(1-sum(x),) for x in Xq]
    if (cyclic or len(pairs) != 1) and any(min(lam) <= 0 for lam in lambdas):
        return None
    unused = set(range(len(Wq)))
    out = []
    tol = Fraction(CLASS_TOL)
    while unused:
        i = min(unused)
        ref = lambdas[i]
        ids = list(range(5))
        for a,b in pairs:
            if abs(ref[a]-ref[b]) < tol:
                ids[b] = ids[a]
        distinct = sorted(set(ids))
        ids = tuple(distinct.index(v) for v in ids)
        nparam = len(distinct)-1
        mult = tuple(ids.count(j) for j in range(len(distinct)))
        templates = {ids}
        if cyclic:
            if pairs:
                raise ValueError("Choose one symmetry group")
            templates = {ids[i:] + ids[:i] for i in range(5)}
        for a,b in pairs:
            for t in list(templates):
                u = list(t)
                u[a],u[b] = u[b],u[a]
                templates.add(tuple(u))
        # Match the representatives to distinct stored points and recover
        # shared class means. A template maps all equal-coordinate classes
        # through precisely the same permutation as the point.
        means = [[] for _ in distinct]
        matched = []
        orb = Orbit("pentatope", ids, mult, nparam)
        orb.fixed_match = True
        center = [sum(ref[c] for c in range(5) if ids[c]==j)/mult[j]
                  for j in range(len(distinct))]
        for t in sorted(templates):
            target = tuple(center[j] for j in t)
            candidates = [k for k in unused if max(abs(x-y) for x,y in zip(lambdas[k],target)) < tol
                          and abs(Wq[k]-Wq[i]) < tol*max(Fraction(1),abs(Wq[i]))]
            if len(candidates) != 1:
                return None
            k = candidates[0]
            unused.remove(k)
            matched.append(k)
            for c,j in enumerate(t):
                means[j].append(lambdas[k][c])
            const = tuple(Fraction(0) if j<nparam else Fraction(1,mult[-1]) for j in t)
            D = tuple(tuple(Fraction(j==q) if j<nparam else Fraction(-mult[q],mult[-1])
                            for q in range(nparam)) for j in t)
            orb.points.append((const,D))
        vals = [sum(v)/len(v) for v in means[:-1]]
        w0 = sum(Wq[k] for k in matched)/len(matched)
        out.append((orb, vals, w0, matched))
    return out


def detect_paired_simplex_orbits(Xq, Wq):
    # There are 15 ways to partition four of five coordinates into two pairs.
    # Require both swaps to move at least one node, rather than passing only
    # because a whole rule is contained in a reflection plane.
    lam = [tuple(x)+(1-sum(x),) for x in Xq]
    for single in range(5):
        a,b,c,d = [j for j in range(5) if j!=single]
        for pairs in (((a,b),(c,d)),((a,c),(b,d)),((a,d),(b,c))):
            if not all(any(abs(x[i]-x[j])>=CLASS_TOL for x in lam) for i,j in pairs):
                continue
            orbits = paired_simplex_orbits(Xq,Wq,pairs)
            if orbits is not None:
                return orbits,pairs
    # A single reflection also partitions the complete homogeneous basis.
    # The proof checks exterior separation after bounding the displacement.
    for i, j in itertools.combinations(range(5), 2):
        pairs = ((i, j),)
        orbits = paired_simplex_orbits(Xq, Wq, pairs)
        if orbits is not None:
            return orbits, pairs
    return None,None


def singleton_orbits(dom,Xq,Wq,*,allow_simplex_boundary=False,allow_exterior=False):
    if len(set(map(tuple,Xq)))!=len(Xq):return None
    if dom != "hyperball" and any(w<=0 for w in Wq):return None
    if dom=="pentatope":
        margin = min(min(min(p), 1 - sum(p)) for p in Xq)
        if margin < -INSIDE_TOL:
            if not allow_exterior:
                return None
        elif margin <= 0 and not allow_simplex_boundary:
            return None
    elif dom != "hyperball":
        extent = max(max(map(abs, p)) for p in Xq)
        if extent >= 1 and not (allow_exterior and extent - 1 > INSIDE_TOL):
            return None
    orb=Orbit(dom,None,None,4)
    orb.fixed_match=True
    orb.points.append(((Fraction(0),)*4,tuple(tuple(Fraction(i==j) for j in range(4)) for i in range(4))))
    return [(orb,list(p),w,[i]) for i,(p,w) in enumerate(zip(Xq,Wq))]


class ReflectionBasis(Tesseract):
    """All monomials even in the reflected coordinate, no other symmetry."""
    invariant = True

    def __init__(self,n,axis):
        self.n = n
        self.exps = [a for a in itertools.product(range(n+1),repeat=4)
                     if sum(a)<=n and a[axis]%2==0]
        self.integrals = [radial_moment(a,False) for a in self.exps]


def reflection_orbits(Xq,Wq):
    """Exact coordinate-plane reflection; no approximate matches or missing nodes."""
    by_point = {tuple(p):i for i,p in enumerate(Xq)}
    if len(by_point)!=len(Xq):
        return None,None
    for axis in range(4):
        if not any(p[axis] for p in Xq):
            continue
        partners=[]
        for i,p in enumerate(Xq):
            q=list(p);q[axis]=-q[axis]
            j=by_point.get(tuple(q))
            if j is None or Wq[j]!=Wq[i]:
                break
            partners.append(j)
        if len(partners)!=len(Xq):
            continue
        out=[]
        for i,j in enumerate(partners):
            if j<i:
                continue
            active=[k for k in range(4) if j!=i or k!=axis]
            orb=Orbit("hyperball",None,None,len(active))
            orb.fixed_match=True
            const=(Fraction(0),)*4
            D=tuple(tuple(Fraction(k==a) for a in active) for k in range(4))
            orb.points.append((const,D))
            group=[i]
            if j!=i:
                D2=tuple(tuple(-v if k==axis else v for v in row) for k,row in enumerate(D))
                orb.points.append((const,D2))
                group.append(j)
            out.append((orb,[Xq[i][k] for k in active],Wq[i],group))
        return out,axis
    return None,None


def lipschitz_rows(dom,basis,orbits,unknowns,free,radius,kap,g1,h):
    """Exactly the existing Jacobian-variation row bound, factored.

    The coefficients multiplying each basis gradient and Hessian bound
    depend only on the free unknown, orbit and box radius, never on the
    equation index. Sum these two rational coefficients once, then apply
    them to all equations. This is algebraically identical to adding a
    separate bound for each (unknown, equation) pair, not a weaker bound.
    """
    cg=Fraction(0)
    ch=Fraction(0)
    for i in free:
        kind,k,j=unknowns[i]
        orb,vals,w0,g=orbits[k]
        Nk=len(orb.points)
        if kind=="w":
            cg+=Nk*kap*radius
        else:
            dmax=max(abs(orb.points[t][1][c][j]) for t in range(Nk) for c in range(basis.ncoord))
            wbound=(abs(w0) if dom=="hyperball" else w0)+radius
            cg+=radius*Nk*dmax
            ch+=wbound*Nk*dmax*kap*radius
    return [cg*a+ch*b for a,b in zip(g1,h)]


def newton_proposal(Yq,f,M):
    """An uncertified Newton *centre proposal*, not a proof quantity.

    The exact residual and certified row bounds are recomputed at the
    resulting dyadic centre. A binary64 proposal can therefore only
    affect convergence, never the truth of the certificate.
    """
    if isinstance(Yq,np.ndarray):
        d=Yq@np.array(f,dtype=float)
        if np.all(np.isfinite(d)):
            return [Fraction(float(v)) for v in d]
    return apply_vector(Yq,f,M)[0]


def prove(dom, n, X, W, Xq, Wq, paired=False, reflected=False, accurate_steps=False, cyclic=False):
    if reflected:
        orbits, axis = reflection_orbits(Xq,Wq)
        if orbits is None or dom!="hyperball":
            return dict(proved=False, mode="orbit-krawczyk", reason="no bijective exact coordinate reflection")
        basis = ReflectionBasis(n,axis)
        why = None
    elif cyclic:
        if dom != "pentatope":
            raise ValueError("Cyclic barycentric orbits require a pentatope")
        orbits = paired_simplex_orbits(Xq, Wq, (), cyclic=True)
        if orbits is None:
            return dict(proved=False, mode="orbit-krawczyk", reason="no cyclic symmetry")
        basis = CyclicSimplexBasis(n)
        why = None
    elif paired:
        orbits, pairs = detect_paired_simplex_orbits(Xq,Wq)
        if orbits is None:
            return dict(proved=False, mode="orbit-krawczyk", reason="no bijective pair-swap symmetry")
        basis = PairSimplexBasis(n,pairs)
        why = None
    else:
        basis = Tesseract(n) if dom in ("tesseract", "hyperball") else Pentatope(n)
        orbits, why = detect_orbits(dom, X, W, Xq)
    M = len(basis.exps)
    if orbits is None and dom in ("tesseract", "hyperball"):
        orbits = quarter_turn_orbits(Xq, Wq)
        if orbits is not None:
            basis = QuarterTurnBasis(n)
            M = len(basis.exps)
    if orbits is None and dom in ("tesseract", "hyperball"):
        orbits = central_orbits(Xq, Wq)
        if orbits is not None:
            basis = CentralBasis(n)
            M = len(basis.exps)
    if orbits is None:
        orbits=singleton_orbits(dom,Xq,Wq,allow_simplex_boundary=dom=="pentatope", allow_exterior=True)
        if orbits is not None:
            basis=GeneralBoxBasis(n) if dom in ("tesseract", "hyperball") else GeneralSimplexBasis(n)
            M=len(basis.exps)
        else:
            return dict(proved=False, mode="orbit-krawczyk", reason=why)
    if dom == "hyperball":
        basis.integrals = [radial_moment(a, False) for a in basis.exps]
    # unknown vector u = (w_k, p_k...) of all orbits
    unknowns = []
    for k, (orb, vals, w0, g) in enumerate(orbits):
        unknowns.append(("w", k, 0))
        for j in range(orb.nparam):
            unknowns.append(("p", k, j))
    q = len(unknowns)
    centre = []
    for k, (orb, vals, w0, g) in enumerate(orbits):
        centre.append(w0)
        centre.extend(vals)
    # Singleton orbits also have direct monomial coordinates (identity map),
    # so the inversion-orbit streamed kernels apply without modification.
    streamed=isinstance(basis,(CentralBasis,GeneralBoxBasis))
    if streamed:
        f,_=residual_jacobian(basis,orbits,False);Jc=None;Jf0=central_jf(basis,orbits)
    else:
        f,Jc=residual_jacobian(basis,orbits,True);Jf0=np.array([[float(v) for v in row] for row in Jc])
    if q < M:
        return dict(proved=False, mode="orbit-krawczyk", reason="more equations (%d) than unknowns (%d)" % (M, q), equations=M, unknowns=q)
    free, Y = approximate_inverse(Jf0, M, q, allow_precise=not streamed)
    if free is None:
        return dict(proved=False, mode="orbit-krawczyk", reason=Y, equations=M, unknowns=q)
    orbits0=orbits
    Js=None if streamed else [[Jc[m][i] for i in free] for m in range(M)]
    precise_used = not streamed and (Y is None or accurate_steps)
    if precise_used:
        # Recognize the exact grid before an expensive near-singular
        # Newton solve. The separate witness checks all invariant moments,
        # positivity and distance, so it is a complete proof, not a bypass.
        if dom == "tesseract" and min(Wq) > 0:
            grid = exact_square_grid(n, Xq, Wq)
            if grid is not None:
                return grid
        try:
            Yq = precise_inverse(Js, M)
        except ZeroDivisionError as exc:
            return dict(proved=False, mode="orbit-krawczyk", reason=str(exc), equations=M, unknowns=q)
    else:
        Yq = Y if streamed else [[Fraction(float(v)) for v in row] for row in Y]
    A0sum=central_integer_rows_adaptive(Yq,basis,orbits,unknowns,free) if streamed else _arb_residual_rows(Yq,Js,M)
    a0=max(A0sum)
    if a0>=Fraction(1,4):
        try:
            if streamed:
                # Monomial columns rigorously enclose the exact Jacobian; no
                # dense Fraction matrix is needed for this candidate inverse.
                # Independently certify the inverse with the streamed row bound.
                try:
                    Yq = precise_inverse(None, M, enclosed_matrix=lambda: central_arb_columns(basis, orbits, unknowns, free))
                    A0sum = central_integer_rows_adaptive(Yq, basis, orbits, unknowns, free)
                    a0 = max(A0sum)
                except ZeroDivisionError:
                    pass
                # Preserve the exact-entry fallback if the enclosure is wider
                # than needed or the first inverse is not a good preconditioner.
                if a0 >= Fraction(1, 4):
                    f, Jc = residual_jacobian(basis, orbits, True)
                    Js = [[Jc[m][i] for i in free] for m in range(M)]
                    Yq = precise_inverse(Js, M)
                    A0sum = _arb_residual_rows(Yq, Js, M)
            else:
                Yq = precise_inverse(Js, M)
                precise_used = True
                A0sum = _arb_residual_rows(Yq, Js, M)
        except ZeroDivisionError as exc:
            return dict(proved=False, mode="orbit-krawczyk", reason=str(exc), equations=M, unknowns=q)
        a0 = max(A0sum)
    if a0 >= Fraction(1, 4):
        return dict(proved=False, mode="orbit-krawczyk", reason="|I - Y J| = %.2e is not small" % float(a0), equations=M, unknowns=q)
    # Newton steps of the centre with the exact residual: the box of the Krawczyk test then needs a tiny radius only
    # An ill-conditioned orbit system can require more centre refinements
    # even with a certified inverse. The residual is recomputed exactly.
    centre_steps = 8 if precise_used else NEWTON_STEPS
    for _ in range(centre_steps):
        delta = apply_vector(Yq, f, M)[0] if accurate_steps else newton_proposal(Yq, f, M)
        step = max(abs(d) for d in delta)
        if step < Fraction(1, 10 ** 30):
            break
        # A near-singular inverse may propose an enormous Newton step.
        # The precise retry is for a nearby witness; reject a divergent
        # centre proposal before raising huge fractions to high powers.
        if precise_used and step > Fraction(1,100):
            return dict(proved=False, mode="orbit-krawczyk", reason="precise Newton centre leaves local neighbourhood", equations=M, unknowns=q)
        orbits = rebuild_orbits(orbits, move_centre(orbits, free, delta))
        f, _ = residual_jacobian(basis, orbits, False)
    # the Jacobian is taken again at the final centre c (exact); then the box is centred at c and no distance from c0 enters
    if streamed:
        A0sum=central_integer_rows_adaptive(Yq,basis,orbits,unknowns,free);Jc=Js=None
    else:
        f,Jc=residual_jacobian(basis,orbits,True);Js=[[Jc[m][i] for i in free] for m in range(M)]
        A0sum=_arb_residual_rows(Yq,Js,M)
    a0=max(A0sum)
    if a0 >= Fraction(1, 4):
        if not accurate_steps and (streamed and isinstance(Yq,np.ndarray) or not streamed and not precise_used):
            return prove(dom,n,X,W,Xq,Wq,paired=paired,reflected=reflected,accurate_steps=True,cyclic=cyclic)
        return dict(proved=False, mode="orbit-krawczyk", reason="|I - Y J| = %.2e at the refined centre is not small" % float(a0), equations=M, unknowns=q)
    orbits0 = orbits
    rho0 = Fraction(0)
    _, z = apply_vector(Yq, f, M)
    zmax = max(z)
    Ysum = np.abs(Yq) if isinstance(Yq,np.ndarray) else [[abs(Yq[i][m]) for m in range(M)] for i in range(M)]
    kap = Fraction(5)                      # displacement of a coordinate <= kap rho
    rho = 2 * zmax / (1 - 2 * a0) + Fraction(1, 10 ** 60)
    nonnegative_centres = all(w0 >= 0 for (orb, vals, w0, g) in orbits0)
    box_proved = False
    for _ in range(40):
        radius = rho0 + rho                # all boxes lie in the box of this radius around c0
        if dom in ("tesseract", "hyperball"):
            sup = max([abs(v) for (orb, vals, w0, g) in orbits0 for v in vals] + [Fraction(1)]) + kap * radius
        else:
            sup = 1 + 10 * kap * radius + max(Fraction(0), max(sum(abs(c) for c in point_coords(orb, 0, vals)) for (orb, vals, w0, g) in orbits0) - 1)
        g1, h = basis.bounds(sup)
        Lrows = lipschitz_rows(dom,basis,orbits0,unknowns,free,radius,kap,g1,h)
        YL = _arb_l_rows(Ysum,Lrows)
        need = [z[i] + (A0sum[i] + YL[i]) * rho for i in range(M)]
        if os.environ.get('V4D_DEBUG'):
            print('rho %.2e need %.2e a0 %.2e zmax %.2e YLmax %.2e' % (float(rho), float(max(need)), float(a0), float(zmax), float(max(YL))), flush=True)
        if max(need) <= rho:
            box_proved = True
            break
        # For nonnegative weights all factors in the Jacobian-variation
        # bound are nonnegative and nondecreasing with radius. Once any
        # row width reaches one, doubling this box cannot certify it.
        if nonnegative_centres and max(a+b for a,b in zip(A0sum,YL)) >= 1:
            break
        rho = rho * 2
    if not box_proved:
        if not accurate_steps and (streamed and isinstance(Yq,np.ndarray) or not streamed and not precise_used):
            return prove(dom,n,X,W,Xq,Wq,paired=paired,reflected=reflected,accurate_steps=True,cyclic=cyclic)
        return dict(proved=False, mode="orbit-krawczyk", reason="the Krawczyk operator does not map the box into itself", equations=M, unknowns=q)
    # weights positive over the box
    wmin = min(w0 for (orb, vals, w0, g) in orbits) - rho
    pos = bool(wmin > 0)
    neg = any(w0 + rho < 0 for (orb, vals, w0, g) in orbits)
    # distance between the stored numbers and the proven rule: box + deviation of the stored values from the centre
    dev = Fraction(0)
    for (orb, vals, w0, g) in orbits:
        used = set()
        stored = {}
        for i in g:
            key = tuple(round(float(v), 6) for v in (Xq[i] if dom in ("tesseract", "hyperball") else Xq[i]))
            stored[key] = i
        for t in range(len(orb.points)):
            x = point_coords(orb, t, vals)
            if dom == "pentatope":
                x = x[:4]
            key = tuple(round(float(v), 6) for v in x)
            i = g[t] if getattr(orb, "fixed_match", False) else stored.get(key)
            if i is None:
                # rounding to six digits can separate two values: look for the nearest stored point
                i = min(g, key=lambda s: max(abs(float(Xq[s][c]) - float(x[c])) for c in range(4)))
            if dom == "hyperball" and i in used:
                return dict(proved=False, mode="hyperball-krawczyk", reason="orbit reconstruction is not bijective")
            used.add(i)
            dev = max(dev, *(abs(Xq[i][c] - x[c]) for c in range(4)), abs(Wq[i] - w0))
    dist = kap * rho + dev
    singleton=isinstance(basis,GeneralBoxBasis)
    # For B^4, like the general atlas proof, the location component of
    # quality is checked on the stored numbers (closed domain, including the
    # boundary). Existence and weight signs are certified for a nearby rule.
    if (singleton or isinstance(basis,PairSimplexBasis)) and dom != "hyperball":
        margin=min(1-abs(v) for p in Xq for v in p) if dom == "tesseract" else min(min(min(p),1-sum(p)) for p in Xq)
        # A non-symmetric boundary simplex rule has zero margin even when
        # exactness can be certified nearby. As for the full simplex orbits,
        # classify the stored point locations with the closed-domain tolerance;
        # the existence test still proves the equations and weight signs.
        boundary_simplex = isinstance(basis, GeneralSimplexBasis) and -INSIDE_TOL <= margin <= 0
        # An exterior witness must stay outside under the full displacement.
        # The dependent simplex coordinate can move by four times the radius.
        separation = -margin - Fraction(INSIDE_TOL) if margin < -INSIDE_TOL else margin
        if (not boundary_simplex and dist*(4 if dom=="pentatope" else 1)>=separation) or not pos:
            if streamed and isinstance(Yq,np.ndarray) and not accurate_steps:
                return prove(dom,n,X,W,Xq,Wq,paired=paired,reflected=reflected,accurate_steps=True,cyclic=cyclic)
            return dict(proved=False,mode="singleton-krawczyk",reason="certified interior/positive margin not established")
    wsum_stored = sum(abs(w) for w in Wq)
    return dict(proved=True, mode="singleton-krawczyk" if singleton else "orbit-krawczyk", dist=up(dist), pos=pos, neg=neg, equations=M, unknowns=q, orbits=len(orbits),
                dev=up(dev), box=up(rho), wsum=wsum_stored, dist_exact=dist)


def exact_square_grid(n, Xq, Wq):
    """Prove a fully symmetric tesseract rule on a nearby rational-square grid.

    A Lobatto grid can have dependent moment equations: the polynomial
    vanishing on its nodes may also integrate to zero. A singular Newton
    system is then unnecessary. Reconstruct the squared abscissae as rational
    proposals, enclose their square roots, and solve the exact linear system
    for the orbit weights. All independent AND dependent rows are checked.
    """
    if n > 15 or not Wq or len(Xq) != len(Wq) or min(Wq) <= 0:
        return None
    if len(set(map(tuple, Xq))) != len(Xq):
        return None
    groups = {}
    for p, w in zip(Xq, Wq):
        if len(p) != 4:
            return None
        key = tuple(sorted(abs(x) for x in p))
        groups.setdefault(key, []).append((tuple(p), w))
    # The candidate is accepted only with an exact full signed-permutation
    # orbit at every representative, with no duplicates or missing members.
    squared = {}
    distance = Fraction(0)
    for v in {x for p in groups for x in p}:
        a = (v * v).limit_denominator(10**6)
        if a < 0 or a > 1 or (a == 0) != (v == 0) or (a == 1) != (v == 1):
            return None
        lo, hi = sqrt_bounds(a) if a not in (0, 1) else (a, a)
        distance = max(distance, abs(lo - v), abs(hi - v))
        squared[v] = a
    if len(set(squared.values())) != len(squared) or distance > Fraction(1, 10**10):
        return None

    basis = Tesseract(n)
    orbits, weights, columns = [], [], []
    for key, rows in groups.items():
        expected = {p for perm in set(itertools.permutations(key))
                    for p in itertools.product(*[(-v, v) if v else (v,) for v in perm])}
        if expected != {p for p, _ in rows} or len({w for _, w in rows}) != 1:
            return None
        weights.append(rows[0][1])
        orbits.append(len(rows))
        # Sign flips vanish in every odd monomial. For each sorted even
        # multi-index, the exact orbit moment is a rational sum of powers
        # of the reconstructed squared abscissae.
        powers = [tuple(squared[abs(v)] for v in p) for p in expected]
        columns.append([sum(math.prod(v**(e//2) for v, e in zip(p, a)) for p in powers)
                        for a in basis.exps])

    # Work with weight corrections, prioritizing large weights as pivots;
    # small unconstrained orbit weights then stay exactly as stored instead
    # of losing their positive sign through an arbitrary nullspace choice.
    order = sorted(range(len(weights)), key=lambda j: abs(weights[j]), reverse=True)
    original = [[col[i] for col in columns] for i in range(len(basis.exps))]
    matrix = [[row[j] for j in order] + [b - sum(a*w for a, w in zip(row, weights))]
              for row, b in zip(original, basis.integrals)]
    pivots = []
    rank = 0
    for j in range(len(order)):
        i = next((i for i in range(rank, len(matrix)) if matrix[i][j]), None)
        if i is None:
            continue
        matrix[rank], matrix[i] = matrix[i], matrix[rank]
        pivot = matrix[rank][j]
        matrix[rank] = [v / pivot for v in matrix[rank]]
        for k, row in enumerate(matrix):
            if k != rank and row[j]:
                matrix[k] = [v - row[j] * p for v, p in zip(row, matrix[rank])]
        pivots.append(j)
        rank += 1
        if rank == len(matrix):
            break

    witness = list(weights)
    for k, j in enumerate(pivots):
        witness[order[j]] += matrix[k][-1]
    # Even if the rows were dependent, every invariant moment must be
    # satisfied exactly by the proposed weights, and all must be positive.
    if min(witness) <= 0 or any(sum(a*w for a, w in zip(row, witness)) != b
                               for row, b in zip(original, basis.integrals)):
        return None
    distance = max(distance, max(abs(v-w) for v, w in zip(witness, weights)))
    if distance > Fraction(1, 10**10):
        return None
    return dict(proved=True, mode="exact-square-grid", dist=up(distance), pos=True, neg=False,
                equations=len(basis.exps), unknowns=len(weights), orbits=len(orbits), rank=rank,
                dev=up(distance), box=0.0, wsum=sum(Wq), dist_exact=distance)


def stored_residual(dom, n, Xq, Wq, *, normalized=False):
    """Certified normalized residual of all stored monomials through degree n.

    The numbers are represented by exact integer numerators on a common
    denominator. Radial domains enclose their irrational physical volume;
    normalized=True is used only by radial_check after rational rescaling.
    """
    if dom in ("hyperball", "sphere3") and not normalized:
        lo, hi, V0, errV = radial_volume_scale(dom == "sphere3")
        raw = stored_residual(dom, n, Xq, [w/V0 for w in Wq], normalized=True)
        return (V0*raw+errV)/lo
    scale = 1
    for v in list(Wq) + [c for p in Xq for c in p]:
        scale = scale * v.denominator // math.gcd(scale, v.denominator)
    xi = np.array([[int(c * scale) for c in p] for p in Xq], dtype=object)
    wi = np.array([int(w * scale) for w in Wq], dtype=object)
    powers = [[np.array([1] * len(wi), dtype=object)] for _ in range(4)]
    for c in range(4):
        for _ in range(n):
            powers[c].append(powers[c][-1] * xi[:, c])
    fact = [math.factorial(i) for i in range(n + 6)]
    worst = Fraction(0)
    for a1 in range(n + 1):
        t1 = wi * powers[0][a1]
        for a2 in range(n - a1 + 1):
            t2 = t1 * powers[1][a2]
            for a3 in range(n - a1 - a2 + 1):
                t3 = t2 * powers[2][a3]
                for a4 in range(n - a1 - a2 - a3 + 1):
                    total = int((t3 * powers[3][a4]).sum())
                    a = (a1, a2, a3, a4)
                    got = Fraction(total, scale ** (1 + sum(a)))
                    if dom in ("hyperball", "sphere3"):
                        exact = radial_moment(a, dom == "sphere3")
                    elif dom == "tesseract":
                        exact = Fraction(1)
                        for e in a:
                            exact *= 0 if e % 2 else Fraction(2, e + 1)
                    else:
                        exact = Fraction(fact[a1] * fact[a2] * fact[a3] * fact[a4], fact[sum(a) + 4])
                    d = abs(got - exact)
                    if d > worst:
                        worst = d
    return worst if dom in ("hyperball", "sphere3") else worst / VOLUME[dom]


def check(dom, n, Xq, Wq):
    """(stored, exist) of a 4D rule from exact decimals Xq (nodes, 4 coordinates) and Wq (weights)."""
    if dom == "sphere3" and n == 1 and len(Xq) == len(Wq) == 1:
        from sphere_singleton_proof import check as check_singleton
        lo, hi = radial_volume_bounds(True)
        return check_singleton(Xq, Wq, lo, hi, radial_margin(Xq, True), RES_TOL, INSIDE_TOL)
    if dom in ("hyperball", "sphere3"):
        return radial_check(dom, n, Xq, Wq)
    X = np.array([[float(v) for v in p] for p in Xq])
    W = np.array([float(v) for v in Wq])
    if dom == "tesseract":
        marg = min(1 - abs(v) for p in Xq for v in p)
    else:
        marg = min(min(min(p), 1 - sum(p)) for p in Xq)
    minw = min(Wq)
    quality = ("P" if minw > 0 else "N") + ("I" if marg >= -INSIDE_TOL else "O")
    base = dict(margin_exact=float(marg), minw_exact=float(minw), quality_exact=quality)
    ex = None
    if dom == "pentatope" and n >= 12 and minw > 0 and marg > 0 and minw != max(Wq):
        # Try the complete S5-invariant basis before the much larger cyclic
        # or unrestricted systems. No symmetry metadata is trusted. Keep the
        # exact-equal-weight route first when all stored weights are identical.
        from pentatope_symmetric_proof import prove as prove_symmetric
        try:
            orbits, _ = detect_orbits(dom, X, W, Xq)
            if orbits is not None:
                cert = prove_symmetric(n, Xq, Wq, orbits)
                if cert is not None:
                    residual, ex = cert
                    return dict(res_bound=residual, res_ok=True, **base), ex
        except (ArithmeticError, ValueError, MemoryError):
            pass
    if dom == "pentatope" and n >= 12 and len(Wq) == math.comb(n+4, 4):
        # A square unisolvent system can be certified with fixed nodes.
        # Avoid ill-conditioned nonlinear monomial Newton systems.
        from pentatope_interpolatory_proof import prove_interpolatory
        try:
            ex = prove_interpolatory(n, Xq, Wq)
        except (ArithmeticError, ValueError, MemoryError):
            # A failed enclosure or resource guard must not remove the
            # existing nonlinear proof route.
            ex = None
    if ex is None and dom == "pentatope" and len(Wq) % 5 in (0,1) and minw > 0 and marg > 0:
        from pentatope_equal_cyclic_proof import prove_equal_cyclic
        try:
            ex = prove_equal_cyclic(n, Xq, Wq)
        except (ArithmeticError, ValueError, MemoryError):
            pass
    if ex is None and dom == "pentatope" and len(Wq) % 5 == 0 and n >= 12:
        # At degree 12 the full Cartesian system may already exceed the
        # condition threshold. Try the smaller system before that solve.
        try:
            partial = prove(dom, n, X, W, Xq, Wq, cyclic=True)
            if partial.get("proved"):
                ex = partial
        except (ArithmeticError, ValueError):
            # Preserve the general proof path for unsuccessful fits.
            pass
    if dom == "tesseract" and minw > 0 and marg == 0:
        # Boundary product grids often have dependent moment equations.
        # Try their complete exact certificate before Newton refinement.
        try:
            ex = exact_square_grid(n, Xq, Wq)
        except (ArithmeticError, ValueError):
            pass
    if ex is None:
        try:
            ex = prove(dom, n, X, W, Xq, Wq)
        except (ArithmeticError, ValueError) as e:
            ex = dict(proved=False, mode="orbit-krawczyk", reason=str(e))
    if dom == "tesseract" and minw > 0 and not (ex.get("proved") and ex.get("pos")):
        try:
            ex = exact_square_grid(n, Xq, Wq) or ex
        except (ArithmeticError, ValueError):
            pass
    # The unrestricted Jacobian of a compact, partially symmetric cubic
    # simplex rule can be singular. Only after the usual proof fails, try
    # the exact pair-swap invariant equations for small-degree simplex rules.
    if not ex.get("proved") and dom == "pentatope" and n <= 5:
        try:
            partial = prove(dom,n,X,W,Xq,Wq,paired=True)
            if partial.get("proved"):
                ex = partial
        except (ArithmeticError, ValueError):
            pass
    if not ex.get("proved") and dom == "pentatope" and n == 3 and len(Wq)==8:
        from verify_pentatope_cubic import prove_cubic8
        ex = prove_cubic8(Xq,Wq) or ex
    if not ex.get("proved"):
        return dict(res_bound=INF, res_ok=False, **base), ex
    ex.pop("dist_exact")
    ex.pop("wsum")
    res = stored_residual(dom, n, Xq, Wq)
    stored = dict(res_bound=up(res), res_ok=bool(res <= Fraction(RES_TOL)), **base)
    ex["quality_proved"] = ("P" if ex["pos"] else ("N" if ex["neg"] else "?")) + ("I" if marg >= -INSIDE_TOL else "O")
    return stored, ex


def radial_moment(a, surface):
    """Moment divided by the volume/area of B^4 or S^3, exactly rational."""
    if any(e % 2 for e in a):
        return Fraction(0)
    k = sum(a)//2
    numerator = math.prod(math.prod(range(1, e, 2)) for e in a)
    start = 4 if surface else 6
    return Fraction(numerator, math.prod(range(start, start+2*k, 2)))


def arctan_bounds(inverse, terms=50):
    """Alternating arctan(1/m) series, bounded by two consecutive sums."""
    s = sum((Fraction((-1)**k, (2*k+1)*inverse**(2*k+1)) for k in range(terms)), Fraction(0))
    next_sum = s + Fraction((-1)**terms, (2*terms+1)*inverse**(2*terms+1))
    return min(s, next_sum), max(s, next_sum)


def radial_volume_bounds(surface):
    # Machin's identity pi = 16 arctan(1/5) - 4 arctan(1/239).
    a, b = arctan_bounds(5), arctan_bounds(239)
    lo, hi = 16*a[0]-4*b[1], 16*a[1]-4*b[0]
    factor = Fraction(2) if surface else Fraction(1, 2)
    return factor*lo*lo, factor*hi*hi


def sqrt_bounds(s):
    """Certified rational enclosing interval of a nonnegative rational sqrt."""
    scale = 10**40
    a = math.isqrt((s.numerator*scale**2)//s.denominator)
    return Fraction(a, scale), Fraction(a+1, scale)


def radial_margin(Xq, surface):
    bounds = [sqrt_bounds(sum(v*v for v in x)) for x in Xq]
    if surface:
        return -max(max(abs(lo-1), abs(hi-1)) for lo, hi in bounds)
    return 1-max(hi for lo, hi in bounds)


def radial_volume_scale(surface):
    lo, hi = radial_volume_bounds(surface)
    # Use a rational scaling for exact polynomial arithmetic. The difference
    # to the true irrational volume is retained in both reported enclosures.
    scale = 10**40
    V0 = Fraction(int((lo+hi)*scale/2), scale)
    return lo, hi, V0, max(abs(lo-V0), abs(hi-V0))


_NO_PROJECTIVE_WITNESS = object()

def radial_check(dom, n, Xq, Wq, *, projective_witness=_NO_PROJECTIVE_WITNESS):
    surface = dom == "sphere3"
    lo, hi, V0, errV = radial_volume_scale(surface)
    Wnorm = [w/V0 for w in Wq]
    raw = None
    if n >= 12:
        from sphere3_stored_residual import stored_bound
        raw = stored_bound(n, Xq, Wnorm, surface=surface)
        # A conservative success is rigorous. Any borderline or failing
        # estimate uses the original exact integer check and verdict.
        if raw is not None and (V0*raw+errV)/lo > Fraction(RES_TOL):
            raw = None
    if raw is None:
        raw = stored_residual(dom, n, Xq, Wnorm, normalized=True)
    res = (V0*raw+errV)/lo
    marg = radial_margin(Xq, surface)
    minw = min(Wq)
    quality = ("P" if minw > 0 else "N") + ("I" if marg >= -Fraction(INSIDE_TOL) else "O")
    stored = dict(res_bound=up(res), res_ok=res <= Fraction(RES_TOL),
                  margin_exact=float(marg), minw_exact=float(minw), quality_exact=quality)
    if not stored["res_ok"]:
        return stored, dict(proved=False, mode="radial", reason="stored residual exceeds tolerance")
    if len(set(map(tuple,Xq))) != len(Xq):
        return stored, dict(proved=False, mode="radial", reason="duplicate nodes")
    if surface:
        from surface_proof_scope import exterior_surface_reason
        reason = exterior_surface_reason(dom, n, quality)
        if reason:
            return stored, dict(proved=False, mode="sphere3-surface-scope", reason=reason)
        if projective_witness is not _NO_PROJECTIVE_WITNESS:
            from projective_sphere_proof import prove as prove_projective
            ex = prove_projective(n, Xq, Wnorm, projective_witness)
        else:
            from verify_sphere3 import prove_design
            ex = prove_design(n, Xq, Wnorm)
    else:
        ex = None
        # Try the small complete cyclic quotient before the unrestricted
        # system. It proves exact fixed weights, not just numerical balance.
        if n >= 10 and quality == "PI":
            try:
                from hyperball_cyclic_proof import prove as prove_cyclic
                ex = prove_cyclic(n, Xq, Wnorm, prefer_existing=True)
            except (ArithmeticError, ValueError, MemoryError, ImportError):
                pass
        X = np.array(Xq, dtype=float)
        W = np.array(Wnorm, dtype=float)
        if ex is None:
            try:
                ex = prove(dom, n, X, W, Xq, Wnorm)
            except (ArithmeticError, ValueError) as e:
                ex = dict(proved=False, mode="hyperball-krawczyk", reason=str(e))

        if not ex.get("proved"):
            try:
                reflected = prove(dom,n,X,W,Xq,Wnorm,reflected=True)
                if reflected.get("proved"):
                    ex = reflected
            except (ArithmeticError,ValueError):
                pass
        if not ex.get("proved"):
            from verify_hyperball import prove_radial
            ex = prove_radial(n,Xq,Wnorm) or ex
    if ex.get("proved"):
        d = ex.pop("dist_exact")
        ex.pop("wsum", None)
        # Exact solution weights are multiplied by true V, not V0.
        ex["dist"] = up(max(Fraction(1), hi)*d + errV*max(map(abs, Wnorm)))
        ex["quality_proved"] = ("P" if ex["pos"] else ("N" if ex["neg"] else "?")) + quality[1]
    return stored, ex

