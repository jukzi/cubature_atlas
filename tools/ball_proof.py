"""Interval proof of spherical product rules on the unit ball (domain "ball").

The rules of the families of this domain are products  x_ji = rho_j u_i,  w_ji = omega_j v_i  of
  * a radial Gauss-Jacobi rule with m nodes (weight r^2 on [0, 1]; in t = r^2 the weight t^(1/2), exact for the polynomials
    t^k, k < 2m, that is for r^k, k < 4m, even k) and
  * a rule (u_i, v_i) on the unit sphere S^2 of the degree n of the rule (Lebedev, Gauss in z with equally spaced azimuth, ...).
Such a rule is exact for the total degree n: a polynomial of the degree k <= n is a sum of r^(k-2s) Y_l(u) terms, a term with
l > 0 vanishes under the exact sphere rule (l <= k <= n), a term with l = 0 has an even power r^k', k' <= n, which the radial
rule integrates exactly as soon as floor(n/2) <= 2m - 1.

What the proof has to show is that the stored double precision numbers are those of such an exact rule up to a tiny distance:
  * the m radial nodes t_j = rho_j^2 are the zeros of the Jacobi polynomial P_m^(1/2,0) in y = 1 - 2t.  The exact rational
    evaluation of the three-term recurrence shows a sign change in a bracket around every stored node (the polynomial has m
    zeros), the weights are omega = 1 / (2 (1 - y^2) P'(y)^2) with an enclosure of P' from the Szego bound of its derivative
    (the same argument as tools/gauss_proof.py);
  * the sphere part (u_i, v_i) is proved by tools/verify_sphere.py (Krawczyk test on the spherical harmonics);
  * the stored nodes and weights are compared with the products of the proved parts (largest deviation of every node and
    weight).
Result: an exact rule of the same structure (positive weights, all nodes inside the ball) within the distance dist of the
stored numbers and a bound of the residual of the stored numbers for all monomials (|x^a| <= 1, |grad x^a| <= n on the ball).
"""
import math
from fractions import Fraction

import numpy as np
from scipy.spatial import cKDTree

from gauss_proof import bracket, jacobi, f_lo, f_hi, sgn
from verify_sphere import PI_FR

VOLUME = 4.0 * math.pi / 3.0
RES_TOL = 1e-11
INSIDE_TOL = 1e-12
INF = float("inf")
HALF = Fraction(1, 2)


def radial_count(n):
    """Smallest number of radial Gauss-Jacobi nodes for the degree n: 2m - 1 >= floor(n / 2)."""
    return (n // 2 + 2) // 2


def table(m, guesses):
    """Enclosures (lo, hi) of the nodes y and the weights omega of the m-point radial rule (weight (1 - y)^(1/2) in y = 1 - 2t)."""
    a = HALF
    brackets = [bracket(m, a, g) for g in guesses]
    for i in range(m):
        lo, hi = brackets[i]
        if not (-1 < lo <= hi < 1) or (i and not brackets[i - 1][1] < lo):
            raise ArithmeticError("brackets are not ordered inside (-1, 1)")
    bound = Fraction(0)
    if m >= 2:
        comb = Fraction(1)
        for i in range(1, m - 1):          # C(m + a, m - 2) = prod_{i=1}^{m-2} (a + 2 + i) / i
            comb *= (a + 2 + i) / i
        bound = (m + a + 2) / 2 * comb
    weights = []
    for lo, hi in brackets:
        mid = (lo + hi) / 2
        hw = (hi - lo) / 2
        q = jacobi(m - 1, a + 1, 1, mid) if m > 1 else Fraction(1)
        qlo, qhi = q - hw * bound, q + hw * bound
        if qlo <= 0 <= qhi:
            raise ArithmeticError("derivative enclosure contains zero")
        f = (m + a + 1) / 2
        dlo, dhi = f * min(abs(qlo), abs(qhi)), f * max(abs(qlo), abs(qhi))
        y2hi = max(lo * lo, hi * hi)
        y2lo = 0 if lo <= 0 <= hi else min(lo * lo, hi * hi)
        weights.append((1 / (2 * (1 - y2lo) * dhi * dhi), 1 / (2 * (1 - y2hi) * dlo * dlo)))
    return brackets, weights


def shells(X):
    """Radii of the shells of the nodes: sorted distinct radii (gaps > 1e-9) and the shell index of every node."""
    r = np.sqrt((X * X).sum(1))
    order = np.argsort(r)
    shell = np.zeros(len(r), dtype=int)
    k = 0
    for a, b in zip(order[:-1], order[1:]):
        if r[b] - r[a] > 1e-9:
            k += 1
        shell[b] = k
    radii = np.array([r[shell == s].mean() for s in range(k + 1)])
    return r, shell, radii


def ball_product_proof(n, Xq, Wq):
    """(stored, exist) in the form of tools/verify_rigorous.py for a spherical product rule on the unit ball."""
    import verify_sphere
    X = np.array([[float(v) for v in p] for p in Xq])
    W = np.array([float(v) for v in Wq])
    N = len(W)
    marg = 1.0 - math.sqrt(float(max(sum(v * v for v in p) for p in Xq)))
    minw = min(Wq)
    quality = ("P" if minw > 0 else "N") + ("I" if marg >= -INSIDE_TOL else "O")
    base = dict(margin_exact=float(marg), minw_exact=float(minw), quality_exact=quality)
    bad = lambda why: (dict(res_bound=INF, res_ok=False, **base), dict(proved=False, mode="ball-product", reason=why))

    r, shell, radii = shells(X)
    m = len(radii)
    if m != radial_count(n) or N % m or radii[0] < 1e-9:
        return bad("not a spherical product rule: %d shells, %d nodes, degree %d" % (m, N, n))
    S = N // m
    # exact radial rule around the stored shells
    T = 1.0 - 2.0 * radii ** 2
    try:
        brackets, enc = table(m, T[::-1])        # y decreases with the radius: ascending order of the zeros
    except ArithmeticError as e:
        return bad("radial rule: %s" % e)
    brackets, enc = brackets[::-1], enc[::-1]    # now in the order of the shells (ascending radius)
    tlo = [(1 - hi) / 2 for lo, hi in brackets]
    thi = [(1 - lo) / 2 for lo, hi in brackets]
    rho_lo = np.array([float(np.nextafter(math.sqrt(float(t)), -INF)) for t in tlo])
    rho_hi = np.array([float(np.nextafter(math.sqrt(float(t)), INF)) for t in thi])
    rho_lo = np.nextafter(rho_lo, -INF)
    rho_hi = np.nextafter(rho_hi, INF)
    rho = (rho_lo + rho_hi) / 2
    drho = (rho_hi - rho_lo) / 2 * (1 + 1e-12) + 1e-300
    om_lo = np.array([f_lo(w[0]) for w in enc])
    om_hi = np.array([f_hi(w[1]) for w in enc])
    om = (om_lo + om_hi) / 2
    dom = (om_hi - om_lo) / 2 * (1 + 1e-12) + 1e-300
    if np.any(np.abs(rho - radii) > 1e-9):
        return bad("the shells are not the radial Gauss-Jacobi nodes")
    # directions: the outermost shell
    last = np.where(shell == m - 1)[0]
    U = X[last] / r[last][:, None]
    tree = cKDTree(U)
    idx = np.empty(N, dtype=int)
    dist_u, nearest = tree.query(X / r[:, None])
    idx[:] = nearest
    seen = np.zeros((m, S), dtype=bool)
    for k in range(N):
        if dist_u[k] > 1e-9 or seen[shell[k], idx[k]]:
            return bad("the shells do not carry the same directions")
        seen[shell[k], idx[k]] = True
    # sphere weights v_i from the stored weights
    v = np.zeros(S)
    for k in range(N):
        v[idx[k]] += W[k] / om[shell[k]]
    v /= m
    mis_x = 0.0
    mis_w = 0.0
    for k in range(N):
        d = X[k] - rho[shell[k]] * U[idx[k]]
        mis_x = max(mis_x, float(np.sqrt((d * d).sum())))
        mis_w = max(mis_w, abs(W[k] - om[shell[k]] * v[idx[k]]))
    mis_x = mis_x * (1 + 1e-9) + 1e-16
    mis_w = mis_w * (1 + 1e-9) + 1e-300
    # sphere part
    Uq = [[Fraction(float(c)) for c in u] for u in U]
    Vq = [Fraction(float(c)) for c in v]
    st_s, ex_s = verify_sphere.check(n, Uq, Vq)
    if not (ex_s.get("proved") and st_s.get("res_ok")):
        return bad("sphere part: %s" % ex_s.get("reason", "not proved"))
    du = ex_s["dist"]
    dx = mis_x + float(drho.max()) + du
    vmax = float(v.max())
    dw = mis_w + float(dom.max()) * (vmax + du) + float(om.max()) * du
    pos = bool(om_lo.min() > 0 and ex_s.get("pos"))
    dist = max(dx, dw) * (1 + 1e-9)
    # Residual of the stored numbers for all monomials x^a = r^k u^a: the product rule (rho_j, omega_j) x (u_i, v_i) of the
    # stored parts has the error  A_k * (sum_i v_i u^a) + 1 / (k + 3) * B_a  with the error A_k of the radial rule (zero for the
    # exact Gauss rule, so only the enclosure widths count) and the error B_a of the sphere rule (res_bound of verify_sphere,
    # relative to 4 pi); the deviation of the stored numbers from this product adds sum |dw| + n V max |dx|.
    radial = float(np.sum(dom + om * n * drho))
    res = (3.0 * radial + st_s["res_bound"] + (N * mis_w + n * VOLUME * mis_x) / VOLUME) * (1 + 1e-9)
    stored = dict(res_bound=float(np.nextafter(res, INF)), res_ok=bool(res <= RES_TOL), **base)
    exist = dict(proved=True, mode="ball-product", dist=float(np.nextafter(dist, INF)), pos=pos, neg=False, inside=True,
                 outside=False, shells=m, directions=S, weights_proved="P" if pos else "?",
                 quality_proved="PI" if pos else "?I")
    if marg < -INSIDE_TOL:
        exist["quality_proved"] = exist["weights_proved"] + "O"
    return stored, exist


def moments(n):
    """Exponents a of the monomials of degree <= n and the exact integrals m_a = (integral of x^a over the ball) / volume."""
    def df(k):
        r = 1
        while k > 1:
            r *= k
            k -= 2
        return r
    out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            for k in range(n + 1 - i - j):
                if i % 2 or j % 2 or k % 2:
                    m = Fraction(0)
                else:
                    deg = i + j + k
                    m = Fraction(3 * df(i - 1) * df(j - 1) * df(k - 1), (deg + 3) * df(deg + 1))
                out.append(((i, j, k), m))
    return out


MAX_GENERIC = 400
DEBUG = False


def central_orbits(Xq, Wq):
    """Pairs +-x with equal weights and at most one node at the centre: list of (x, weight, size) or None."""
    X = np.array([[float(v) for v in p] for p in Xq])
    W = np.array([float(w) for w in Wq])
    tree = cKDTree(X)
    used = np.zeros(len(W), dtype=bool)
    orbits = []
    for i in range(len(W)):
        if used[i]:
            continue
        if np.abs(X[i]).max() == 0.0:
            used[i] = True
            orbits.append((list(Xq[i]), Wq[i], 1))
            continue
        d, j = tree.query(-X[i])
        if d > 1e-9 or used[j] or j == i or abs(W[j] - W[i]) > 1e-12 * abs(W[i]):
            return None
        used[i] = used[j] = True
        orbits.append((list(Xq[i]), Wq[i], 2))
    return orbits


def sign_orbits(Xq, Wq):
    """Orbits of the stored nodes under the eight sign changes of the coordinates: list of (|x| as Fractions, weight, size)."""
    X = np.array([[float(v) for v in p] for p in Xq])
    W = np.array([float(w) for w in Wq])
    used = np.zeros(len(W), dtype=bool)
    tree = cKDTree(X)
    orbits = []
    for i in range(len(W)):
        if used[i]:
            continue
        mask = X[i] != 0.0
        size = 2 ** int(mask.sum())
        members = set()
        for s in range(size):
            q = X[i].copy()
            t = s
            for c in range(3):
                if mask[c]:
                    if t % 2:
                        q[c] = -q[c]
                    t //= 2
            d, j = tree.query(q)
            if d > 1e-9 or used[j] or j in members:
                return None
            members.add(j)
        if max(abs(W[j] - W[i]) for j in members) > 1e-12 * abs(W[i]):
            return None
        for j in members:
            used[j] = True
        orbits.append(([abs(v) for v in Xq[i]], Wq[i], size))
    return orbits


SCALE = 160                      # fixed point: an integer v stands for v / 2^160
ONE = 1 << SCALE


class FX:
    """Interval [lo, hi] of fixed point integers (units 2^-160), every operation rounded outward."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        self.lo = lo
        self.hi = hi

    @staticmethod
    def frac(f):
        n, d = f.numerator, f.denominator
        return FX((n << SCALE) // d, -((-n << SCALE) // d))

    def __add__(self, o):
        return FX(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, o):
        return FX(self.lo - o.hi, self.hi - o.lo)

    def __neg__(self):
        return FX(-self.hi, -self.lo)

    def __mul__(self, o):
        c = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return FX(min(c) >> SCALE, -((-max(c)) >> SCALE))

    def mid(self):
        return (self.lo + self.hi) / 2 / ONE

    def mag(self):
        return max(abs(self.lo), abs(self.hi)) / ONE


FX0 = FX(0, 0)
FX1 = FX(ONE, ONE)


def fx_float(x):
    return FX.frac(Fraction(float(x)))


def ball_generic_proof(n, Xq, Wq):
    """(stored, exist) for a rule that is invariant under the sign changes of the coordinates: Krawczyk test on the moment
    equations with outward rounded fixed point intervals of 160 bits (pure Python integers).  Only the monomials with even
    exponents are equations (the others vanish for every rule with this symmetry, their integrals are zero).  Unknowns are
    the weight and the nonzero coordinates of every orbit representative; the system is made square by the affine subspace
    u = u0 + A v with A the pseudo-inverse of the Jacobian at the stored numbers (computed in double precision; any A and C
    are allowed in the Krawczyk test, they only have to be good enough for the contraction)."""
    marg = 1.0 - math.sqrt(float(max(sum(v * v for v in p) for p in Xq)))
    minw = min(Wq)
    quality = ("P" if minw > 0 else "N") + ("I" if marg >= -INSIDE_TOL else "O")
    base = dict(margin_exact=float(marg), minw_exact=float(minw), quality_exact=quality)
    bad = lambda why: (dict(res_bound=INF, res_ok=False, **base), dict(proved=False, mode="ball-generic", reason=why))
    if len(Wq) > MAX_GENERIC:
        return bad("too many nodes for the generic proof (%d)" % len(Wq))
    orbits = sign_orbits(Xq, Wq)
    asym = orbits is None
    central = False
    if asym:
        orbits = central_orbits(Xq, Wq)
        central = orbits is not None
        if not central:
            # no symmetry: every node is an orbit of its own, all monomials are equations
            orbits = [(list(Xq[i]), Wq[i], 1) for i in range(len(Wq))]
    R = len(orbits)
    mons = [(a, m) for a, m in moments(n) if (central and (a[0] + a[1] + a[2]) % 2 == 0) or (not central and (asym or not (a[0] % 2 or a[1] % 2 or a[2] % 2)))]
    E = [a for a, _ in mons]
    Mv = [FX.frac(m) for _, m in mons]
    K = len(E)
    pi_lo, pi_hi = PI_FR
    vol = FX.frac(pi_lo * 4 / 3)
    vol = FX(vol.lo, FX.frac(pi_hi * 4 / 3).hi)
    inv_vol = FX(ONE * ONE // vol.hi, -((-ONE * ONE) // vol.lo))
    X0 = [[FX.frac(v) for v in o[0]] for o in orbits]
    w0 = [FX.frac(o[1]) * inv_vol for o in orbits]
    sizes = [o[2] for o in orbits]
    free = [[c for c in range(3) if (asym and not (central and orbits[r][2] == 1)) or orbits[r][0][c] != 0] for r in range(R)]
    col = {}
    M = 0
    for r in range(R):
        col[(r, "w")] = M
        M += 1
        for c in free[r]:
            col[(r, c)] = M
            M += 1

    def powers(x, kmax):
        out = [FX1]
        for _ in range(kmax):
            out.append(out[-1] * x)
        return out

    def evaluate(X, w):
        F = [-Mv[t] for t in range(K)]
        J = [[FX0] * M for _ in range(K)]
        for r in range(R):
            P = [powers(X[r][c], n) for c in range(3)]
            sz = FX(sizes[r] * ONE, sizes[r] * ONE)
            for t, (a, b, c) in enumerate(E):
                mono = P[0][a] * P[1][b] * P[2][c]
                F[t] = F[t] + sz * w[r] * mono
                J[t][col[(r, "w")]] = sz * mono
                for cc, ex in zip(range(3), (a, b, c)):
                    if cc in free[r] and ex:
                        e = [a, b, c]
                        e[cc] -= 1
                        J[t][col[(r, cc)]] = sz * w[r] * FX(ex * ONE, ex * ONE) * P[0][e[0]] * P[1][e[1]] * P[2][e[2]]
        return F, J

    F0, J0 = evaluate(X0, w0)
    res0 = max(f.mag() for f in F0)
    stored = dict(res_bound=float(res0) * (1 + 1e-12) + 1e-30, res_ok=bool(res0 <= RES_TOL), **base)
    if not stored["res_ok"]:
        return stored, dict(proved=False, mode="ball-generic", reason="residual of the stored numbers too large")
    if M < K:
        return stored, dict(proved=False, mode="ball-generic", reason="%d equations but only %d unknowns" % (K, M))
    Jm = np.array([[J0[t][c].mid() for c in range(M)] for t in range(K)])
    try:
        A = Jm.T @ np.linalg.inv(Jm @ Jm.T)
        Cm = np.linalg.inv(Jm @ A)
    except np.linalg.LinAlgError:
        return stored, dict(proved=False, mode="ball-generic", reason="the Jacobian does not have full row rank")
    Afx = [[fx_float(A[r, c]) for c in range(K)] for r in range(M)]
    Cfx = [[fx_float(Cm[r, c]) for c in range(K)] for r in range(K)]

    def dot(row, vec):
        acc = FX0
        for a, b in zip(row, vec):
            acc = acc + a * b
        return acc

    CF = [dot(Cfx[r], F0) for r in range(K)]
    rho0 = max(v.mag() for v in CF) * 4 + 1e-30
    rho = rho0
    for _ in range(40):
        rf = FX.frac(Fraction(rho))
        V = [FX(-rf.hi, rf.hi) for _ in range(K)]
        u = [dot(Afx[r], V) for r in range(M)]
        Xb = [[X0[r][c] + u[col[(r, c)]] if c in free[r] else X0[r][c] for c in range(3)] for r in range(R)]
        wb = [w0[r] + u[col[(r, "w")]] for r in range(R)]
        _, Jb = evaluate(Xb, wb)
        JA = [[dot(Jb[r], [Afx[t][c] for t in range(M)]) for c in range(K)] for r in range(K)]
        ok = True
        rr = rf.hi
        for r in range(K):
            val = -CF[r]
            for c in range(K):
                cja = dot(Cfx[r], [JA[t][c] for t in range(K)])
                val = val + ((FX1 if r == c else FX0) - cja) * V[c]
            if not (val.lo > -rr and val.hi < rr):
                ok = False
                if DEBUG:
                    print('krawczyk row', r, 'rho', float(rho), 'val', val.lo / ONE, val.hi / ONE)
                break
        if ok:
            dx = max([max(abs(u[col[(r, c)]].lo), abs(u[col[(r, c)]].hi)) / ONE for r in range(R) for c in free[r]] + [0.0])
            dw = max((u[col[(r, "w")]] * vol).mag() for r in range(R))
            pos = all((w0[r] + u[col[(r, "w")]]).lo > 0 for r in range(R))
            neg = any((w0[r] + u[col[(r, "w")]]).hi < 0 for r in range(R))
            wq = "P" if pos else ("N" if neg else "?")
            dist = max(dx, dw) * (1 + 1e-9)
            exist = dict(proved=True, mode="ball-generic", dist=float(dist), pos=bool(pos), neg=bool(neg), inside=True,
                         outside=False, orbits=R, weights_proved=wq,
                         quality_proved=wq + ("I" if marg >= -INSIDE_TOL else "O"))
            return stored, exist
        rho *= 4
        if rho > 1e-3:
            break
    return stored, dict(proved=False, mode="ball-generic", reason="Krawczyk test failed")


ICO_V = None


def ico_vertices():
    """The 12 vertices of the icosahedron of Konyaev (poles, rings at the polar angle arctan 2) and the 20 face centres, in double precision."""
    th = math.atan(2)
    V = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    for k in range(5):
        V.append((math.sin(th) * math.cos(2 * math.pi * k / 5), math.sin(th) * math.sin(2 * math.pi * k / 5), math.cos(th)))
        V.append((math.sin(th) * math.cos(math.pi * (2 * k + 1) / 5), math.sin(th) * math.sin(math.pi * (2 * k + 1) / 5), -math.cos(th)))
    V = np.array(V)
    D = np.linalg.norm(V[:, None] - V[None], axis=2)
    e = D[D > 1e-9].min()
    C = []
    for i in range(12):
        for j in range(i + 1, 12):
            for k in range(j + 1, 12):
                if abs(D[i, j] - e) < 1e-9 and abs(D[j, k] - e) < 1e-9 and abs(D[i, k] - e) < 1e-9:
                    c = V[i] + V[j] + V[k]
                    C.append(c / np.linalg.norm(c))
    E = []
    for i in range(12):
        for j in range(i + 1, 12):
            if abs(D[i, j] - e) < 1e-9:
                m = V[i] + V[j]
                E.append(m / np.linalg.norm(m))
    return V, np.array(C), np.array(E)


def ball_ico_proof(n, Xq, Wq):
    """Rules of degree 9 invariant under the icosahedral group of Konyaev: the centre and three spheres, each carrying the 12
    vertices, the 30 edge midpoints or the 20 face centres (orientation of ico_vertices).  By the theorem of Sobolev such a rule is exact to degree 9
    exactly if it integrates the 7 invariant polynomials 1, r^2, r^4, r^6, r^8, P6 and r^2 P6 (P6 = sum over the vertices v of
    (v.x)^6, equal to 52/25 at a vertex, 8/5 at an edge midpoint and 68/45 at a face centre).  Krawczyk test on these 7 equations in the 7 unknowns
    (weights and squared radii of the four orbits), outward rounded 160 bit intervals.  Returns an exist dictionary or None
    if the nodes do not have this structure."""
    if n != 9:
        return None
    V, C, E = ico_vertices()
    sets = {"v": V, "e": E, "c": C}
    N = len(Wq)
    X = np.array([[float(v) for v in p] for p in Xq])
    W = np.array([float(w) for w in Wq])
    centre = [i for i in range(N) if np.abs(X[i]).max() == 0.0]
    if len(centre) != 1:
        return None
    rest = [i for i in range(N) if i != centre[0]]
    groups = {}
    for i in rest:
        r = float(np.linalg.norm(X[i]))
        found = False
        for tag, pts in sets.items():
            if np.abs(pts * r - X[i]).max(axis=1).min() < 1e-9:
                groups.setdefault((tag, round(r, 6)), []).append(i)
                found = True
        if not found:
            return None
    orb = []
    for (tag, _), idx in groups.items():
        want = len(sets[tag])
        if len(idx) != want or max(abs(W[j] - W[idx[0]]) for j in idx) > 1e-12 * abs(W[idx[0]]):
            return None
        orb.append((tag, float(np.linalg.norm(X[idx[0]])) ** 2, Wq[idx[0]], want))
    if len(orb) != 3 or N != 1 + sum(o[3] for o in orb):
        return None
    orb.sort(key=lambda o: ("vec".index(o[0]), o[1]))
    pi_lo, pi_hi = PI_FR
    vol = FX.frac(pi_lo * 4 / 3)
    vol = FX(vol.lo, FX.frac(pi_hi * 4 / 3).hi)
    inv_vol = FX(ONE * ONE // vol.hi, -((-ONE * ONE) // vol.lo))
    cst = {"v": FX.frac(Fraction(52, 25)), "e": FX.frac(Fraction(8, 5)), "c": FX.frac(Fraction(68, 45))}
    cnt = [FX(o[3] * ONE, o[3] * ONE) for o in orb]
    # unknowns: w0, then (w, s) of the three orbits
    u0 = [FX.frac(Wq[centre[0]]) * inv_vol]
    for o in orb:
        u0 += [FX.frac(o[2]) * inv_vol, fx_float(o[1])]
    targets = [FX.frac(Fraction(1))] + [FX.frac(Fraction(3, 2 * k + 3)) for k in range(1, 5)] + [FX.frac(Fraction(4, 7)), FX.frac(Fraction(36, 77))]

    def powk(x, k):
        out = FX1
        for _ in range(k):
            out = out * x
        return out

    def ev(u, jac):
        F = []
        J = []
        for k in range(7):
            f = -targets[k]
            row = [FX0] * 7
            if k == 0:
                f = f + u[0]
                row[0] = FX1
            for t in range(3):
                w, sq = u[1 + 2 * t], u[2 + 2 * t]
                tag = orb[t][0]
                if k == 0:
                    f = f + cnt[t] * w
                    row[1 + 2 * t] = cnt[t]
                    continue
                if k <= 4:
                    e, ce = k, FX1
                elif k == 5:
                    e, ce = 3, cst[tag]
                else:
                    e, ce = 4, cst[tag]
                f = f + cnt[t] * ce * w * powk(sq, e)
                row[1 + 2 * t] = cnt[t] * ce * powk(sq, e)
                row[2 + 2 * t] = cnt[t] * ce * w * FX(e * ONE, e * ONE) * powk(sq, e - 1)
            F.append(f)
            J.append(row)
        return F, J

    F0, J0 = ev(u0, True)
    Jm = np.array([[x.mid() for x in row] for row in J0])
    try:
        A = np.linalg.inv(Jm)
    except np.linalg.LinAlgError:
        return None
    Cfx = [[fx_float(A[r, c]) for c in range(7)] for r in range(7)]

    def dot(row, vec):
        acc = FX0
        for a, b in zip(row, vec):
            acc = acc + a * b
        return acc

    CF = [dot(Cfx[r], F0) for r in range(7)]
    rho = max(v.mag() for v in CF) * 4 + 1e-30
    for _ in range(40):
        rf = FX.frac(Fraction(rho))
        box = [u0[i] + FX(-rf.hi, rf.hi) for i in range(7)]
        _, Jb = ev(box, True)
        ok = True
        for r in range(7):
            val = -CF[r]
            for c in range(7):
                cja = dot(Cfx[r], [Jb[t][c] for t in range(7)])
                val = val + ((FX1 if r == c else FX0) - cja) * FX(-rf.hi, rf.hi)
            if not (val.lo > -rf.hi and val.hi < rf.hi):
                ok = False
                break
        if ok:
            wb = [box[i] for i in (0, 1, 3, 5)]
            pos = all(b.lo > 0 for b in wb)
            neg = any(b.hi < 0 for b in wb)
            inside = all(box[i].hi < ONE for i in (2, 4, 6))
            outside = any(box[i].lo > ONE for i in (2, 4, 6))
            dist = float(rho * 7) * (1 + 1e-9) + 1e-15
            wq = "P" if pos else ("N" if neg else "?")
            return dict(proved=True, mode="ball-ico", dist=dist, pos=bool(pos), neg=bool(neg), inside=bool(inside), outside=bool(outside),
                        orbits=4, weights_proved=wq, quality_proved=wq + ("I" if inside else ("O" if outside else "?")))
        rho *= 4
        if rho > 1e-3:
            break
    return None


# The pure-Python fixed-point monomial proof is inexpensive for tiny
# systems, but costs cubic time in the number of moment equations.
# Keep the existing low-order route, and prefer orthogonal interval
# proofs for larger exact positive antipodal rules.
ORTHOGONAL_FIRST_DEGREE = 9
ORTHOGONAL_FIRST_POINTS = 100


def _orthogonal_proofs(n, Xq, Wq, pairs, prefer_oh=False, skip_oversize=False):
    """Try exact symmetry proof routes without repeating a failed test."""
    import ball_cartesian_proof
    import ball_oh_proof
    rows = sum((d + 1) * (d + 2) // 2 for d in range(0, n + 1, 2))
    variables = sum(4 if s == 2 else 1 for _, _, s in pairs)
    oversize = rows * variables > ball_cartesian_proof.MAX_SYSTEM
    oh_first = prefer_oh or oversize
    exact_oh = ball_oh_proof.exact_orbits(Xq, Wq) is not None

    oh_result = None
    if exact_oh and oh_first:
        oh_result = ball_oh_proof.prove(n, Xq, Wq)
        if oh_result[1].get("proved"):
            return oh_result
    central_result = None
    if not (oversize and skip_oversize):
        central_result = ball_cartesian_proof.prove(n, Xq, Wq)
        if central_result[1].get("proved"):
            return central_result
    if exact_oh and not oh_first:
        oh_result = ball_oh_proof.prove(n, Xq, Wq)
        if oh_result[1].get("proved"):
            return oh_result
    # Prefer the same central diagnostic the old final fallback reported.
    return central_result or oh_result


def check(n, Xq, Wq):
    """Entry point of tools/verify_rigorous.py."""
    import verify_rigorous
    import verify_sphere
    import ball_cartesian_proof
    verify_sphere.bind(verify_rigorous)
    stored, exist = ball_product_proof(n, Xq, Wq)
    if exist.get("proved"):
        return stored, exist

    if n == 9 and len(Wq) == 48:
        import ball_d5d_proof
        algebraic = ball_d5d_proof.prove(n, Xq, Wq)
        if algebraic is not None and algebraic[1].get("proved"):
            return algebraic

    pairs = ball_cartesian_proof.exact_pairs(Xq, Wq)
    equal_failure = None
    # Asymmetric equal-weight rules can require all polynomial moments.
    # Prove them in the orthogonal Cartesian basis with the exact common
    # normalized mass 1/N before the ill-conditioned monomial fallback.
    if pairs is None and Wq and n > 0 and all(w == Wq[0] for w in Wq):
        estored, eexist = ball_cartesian_proof.prove_equal(n, Xq, Wq)
        if eexist.get("proved"):
            return estored, eexist
        equal_failure = (estored, eexist)

    early = None
    large = n >= ORTHOGONAL_FIRST_DEGREE or len(Wq) >= ORTHOGONAL_FIRST_POINTS
    if (large and pairs is None and Wq and all(w > 0 for w in Wq)
            and not all(w == Wq[0] for w in Wq)):
        # No antipodal assumption or fixed-weight constraint: use the
        # exact full orthogonal Cartesian moment system before monomials.
        # The Cartesian polynomials also apply at exterior nodes.
        free_result = ball_cartesian_proof.prove(n,Xq,Wq,central=False)
        if free_result[1].get("proved"):
            return free_result
    if large and pairs is not None and Wq and all(w > 0 for w in Wq):
        # The exact rational tests, not floating-point symmetry labels,
        # decide eligibility. These are the same strict proof routines
        # normally reached only after the general fixed-point proof.
        r2 = max(sum(t*t for t in p) for p in Xq)
        if r2 < 1:
            early = _orthogonal_proofs(n, Xq, Wq, pairs,
                                       prefer_oh=True, skip_oversize=True)
        elif ball_cartesian_proof.clearly_exterior(r2):
            # The Oh verifier certifies interior rules; never let it
            # preempt the Cartesian proof of a genuinely exterior rule.
            early = ball_cartesian_proof.prove(n, Xq, Wq)
        if early is not None and early[1].get("proved"):
            return early

    # A failed fast route is not a rejection: keep the original generic
    # monomial and icosahedral fallback, including small-system proofs.
    if len(Wq) <= MAX_GENERIC:
        stored, exist = ball_generic_proof(n, Xq, Wq)
        if exist.get("proved"):
            return stored, exist
        ico = ball_ico_proof(n, Xq, Wq)
        if ico is not None:
            return stored, ico

    if early is not None:
        return early
    if pairs is not None:
        alternate = _orthogonal_proofs(n, Xq, Wq, pairs)
        if alternate is not None:
            return alternate
    return equal_failure or (stored, exist)
