"""Interval existence proof for rules on the triangular prism (triangle (0,0), (1,0), (0,1) times z in [-1, 1], volume 1).

The generic proof of tools/verify_rigorous.py evaluates the moment equations in products of Legendre polynomials, whose
Jacobian is too ill-conditioned from the degree 13 on.  Here the equations are written in the orthogonal basis of the
prism, the Dubiner basis of the triangle times Legendre polynomials in z (rows scaled by exact rational factors, which does
not change the solution set), and the Krawczyk test runs in ball arithmetic (python-flint, arb, 160 bits):

  * F(u0): residual of the stored numbers (exact rationals), enclosed by balls;
  * J(Z): Jacobian over the box Z = u0 +- r of the unknowns (the M columns chosen by pivoting; the other unknowns keep
    their stored values), evaluated with balls as arguments of the recurrences;
  * C: floating point inverse of J at the centre (any matrix is allowed);
  * the test  |C F(u0)|_k + sum_j |I - C J(Z)|_kj r < r  for every row k shows that the box contains an exact solution of
    the moment equations (a rule with the stored structure) at the distance r of the stored numbers.
The weights of that rule are positive if min w > r.  Where the nodes lie is checked numerically on the stored numbers (as
for all other domains).  Entry point: check(n, Xq, Wq) of tools/verify_rigorous.py.
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))

PREC = 160
INF = float("inf")


def _flint():
    import flint
    flint.ctx.prec = PREC
    return flint


class D:
    """Value and gradient (d/dx, d/dy) of a function of the triangle, entries are arb balls."""
    __slots__ = ("v", "x", "y")

    def __init__(self, v, x, y):
        self.v, self.x, self.y = v, x, y

    def __add__(self, o):
        return D(self.v + o.v, self.x + o.x, self.y + o.y)

    def __sub__(self, o):
        return D(self.v - o.v, self.x - o.x, self.y - o.y)

    def __mul__(self, o):
        if isinstance(o, D):
            return D(self.v * o.v, self.x * o.v + self.v * o.x, self.y * o.v + self.v * o.y)
        return D(self.v * o, self.x * o, self.y * o)

    def __truediv__(self, k):
        return D(self.v / k, self.x / k, self.y / k)


def triangle_basis(n, x, y, one, zero):
    """Q[i] = (1-y)^i P_i((2x + y - 1) / (1 - y)) and R[i][j] = P_j^(2i+1, 0)(2y - 1), as D objects (R: j <= n - i)."""
    X = D(x, one, zero)
    Y = D(y, zero, one)
    S = D(one, zero, zero) - Y  # s = 1 - y
    T = X * 2 - S               # 2x - s
    Q = [D(one, zero, zero), T]
    for i in range(1, n):
        Q.append((T * Q[i] * (2 * i + 1) - S * S * Q[i - 1] * i) / (i + 1))
    Rs = []
    U = Y * 2 - D(one, zero, zero)  # 2y - 1
    for i in range(n + 1):
        a = 2 * i + 1
        m_max = n - i
        R = [D(one, zero, zero)]
        if m_max >= 1:
            R.append(Y * (a + 2) - D(one, zero, zero))
        for m in range(1, m_max):
            an = 2 * (m + 1) * (m + a + 1) * (2 * m + a)
            c1 = (2 * m + a + 1)
            c2 = (2 * m + a + 2) * (2 * m + a)
            c3 = 2 * (m + a) * m * (2 * m + a + 2)
            # These factors depend only on y, so the x derivative is exactly
            # zero; evaluate the value and y derivative directly in Arb.
            u = U.v * c2 + one * (a * a)
            v = (u * R[m].v * c1 - R[m - 1].v * c3) / an
            dy = ((U.y * c2 * R[m].v + u * R[m].y) * c1 - R[m - 1].y * c3) / an
            R.append(D(v, zero, dy))
        Rs.append(R)
    return Q, Rs


def legendre_z(n, z, one, zero):
    L = [(one, zero), (z, one)]
    for i in range(1, n):
        L.append((((z * L[i][0]) * (2 * i + 1) - L[i - 1][0] * i) / (i + 1),
                  ((L[i][0] + z * L[i][1]) * (2 * i + 1) - L[i - 1][1] * i) / (i + 1)))
    return L


def node_rows(n, idx, x, y, z, grad):
    """Raw basis values (and gradients) at one point (balls): lists val[k] and (gx, gy, gz)[k]."""
    flint = _flint()
    one, zero = flint.arb(1), flint.arb(0)
    Q, Rs = triangle_basis(n, x, y, one, zero)
    L = legendre_z(n, z, one, zero)
    # All z orders for a triangle index share the same outward Arb factors.
    # The Jacobi factor depends only on y, hence its x derivative is zero.
    factors = [[(q.v * r.v, q.x * r.v, q.y * r.v + q.v * r.y)
                if grad else (q.v * r.v,) for r in Rs[i]]
               for i, q in enumerate(Q[:n+1])]
    val = []
    gr = []
    for i, j, k in idx:
        f = factors[i][j]
        l, dl = L[k]
        val.append(f[0] * l)
        if grad:
            gr.append((f[1] * l, f[2] * l, f[0] * dl))
    return val, gr


def row_scale(idx):
    """Exact (dyadic) row factors close to the normalisation 1 / ||raw_k|| (any positive factors are allowed)."""
    return [float(np.sqrt((2 * i + 1) * (2 * i + 2 * j + 2) * (2 * k + 1) / 2.0)) for i, j, k in idx]



def krawczyk_row_sums(Cmat, blocks):
    """Outward row sums of |I-CJ| from consecutive certified Jacobian columns.

    Blocks partition the full Jacobian; splitting the product by columns does
    not change any dot product or the Krawczyk inclusion criterion.
    """
    flint = _flint()
    M = Cmat.nrows()
    sums = [flint.arb(0) for _ in range(M)]
    offset = 0
    for start, Jblock in blocks:
        if start != offset or Jblock.nrows() != M:
            raise ValueError("Jacobian blocks must partition consecutive columns")
        width = Jblock.ncols()
        if width <= 0 or start + width > M:
            raise ValueError("invalid Jacobian block width")
        P = Cmat * Jblock
        # Bulk extraction avoids one Python matrix lookup per entry. Only
        # diagonal entries need subtraction; |0-P| is exactly |P|.
        for i, row in enumerate(P.tolist()):
            if start <= i < start + width:
                row[i - start] = 1 - row[i - start]
            sums[i] += sum(map(abs, row), flint.arb(0))
        offset += width
        del P
    if offset != M:
        raise ValueError("incomplete Jacobian partition")
    return sums


def full_system_fits(n, nodes, *, exact_product=True):
    """The unrestricted proof needs dense float Jacobian/QR/inverse arrays.

    Use a current RAM allowance instead of initiating an impossible fallback
    after a reduced proof fails. A refused proof is still a failure.
    """
    from search_memory import workspace_budget_bytes
    m, q = math.comb(n+3,3), 4*nodes
    width=min(m,128)
    float_bytes = 8*(5*m*q+5*m*m+12*m*width)
    arb_bytes = 192*(m*m+4*m*width) if exact_product else 0
    return float_bytes + arb_bytes <= workspace_budget_bytes()


def check(n, Xq, Wq, *, stored=None):
    """(stored, exist) like the other domain proofs of tools/verify_rigorous.py."""
    import verify_rigorous as V
    import cubature_atlas as C
    try:
        flint = _flint()
    except ImportError:
        return (stored if stored is not None else V.stored_check("prism", n, Xq, Wq)), dict(proved=False, mode="prism-orthogonal", reason="python-flint is not installed")
    arb, arb_mat = flint.arb, flint.arb_mat
    if stored is None:
        stored = V.stored_check("prism", n, Xq, Wq)
    t0 = time.time()
    bad = lambda why, **kw: (stored, dict(proved=False, mode="prism-orthogonal", reason=why, **kw))
    idx = C.indices("prism", n)
    M, N = len(idx), len(Wq)
    if 4 * N < M:
        return bad("fewer unknowns (%d) than equations (%d)" % (4 * N, M))
    if not full_system_fits(n,N):
        return bad("unrestricted orthogonal prism system exceeds available workspace", equations=M, unknowns=4*N)
    sc = row_scale(idx)
    X0 = [[arb(flint.fmpq(v.numerator, v.denominator)) for v in p] for p in Xq]
    W0 = [arb(flint.fmpq(v.numerator, v.denominator)) for v in Wq]

    Xc = [list(p) for p in X0]  # centre of the box (exact binary numbers, moved by the Newton steps below)
    Wc = list(W0)

    def residual_F(with_jacobian):
        """F_k = sc_k (sum_p w_p raw_k(x_p) - [k == 0]) at the centre (balls with exact arguments); float Jacobian if wanted."""
        F = [arb(0)] * M
        J = np.zeros((M, 4 * N)) if with_jacobian else None
        for p in range(N):
            val, gr = node_rows(n, idx, Xc[p][0], Xc[p][1], Xc[p][2], with_jacobian)
            wp = Wc[p]
            F = [f + wp * v for f, v in zip(F, val)]
            if with_jacobian:
                # The inverse is only a numerical proposal; the later
                # certified Jacobian still uses every original Arb entry.
                mids = np.fromiter((float(g.mid()) for row in gr for g in row),
                                   dtype=float, count=3*M).reshape(M, 3)
                J[:, 4*p:4*p+3] = mids * (np.asarray(sc)*float(wp.mid()))[:, None]
                J[:, 4*p+3] = np.fromiter((float(v.mid()) for v in val), dtype=float, count=M) * sc
        F[0] = F[0] - 1
        return [F[k] * sc[k] for k in range(M)], J

    F, J0 = residual_F(True)

    cn = np.linalg.norm(J0, axis=0)
    cn[cn == 0] = 1.0
    from scipy.linalg import qr
    _, _, piv = qr(J0 / cn, pivoting=True, mode="economic")
    sel = sorted(piv[:M].tolist())
    A0 = J0[:, sel]
    try:
        Cm = np.linalg.inv(A0)
    except np.linalg.LinAlgError:
        return bad("singular Jacobian")
    Cmat = arb_mat(M, M, [arb(float(v)) for v in Cm.ravel()])

    def newton_vector(F):
        CFm = Cmat * arb_mat(M, 1, F)
        return [CFm[a, 0] for a in range(M)]

    CF = newton_vector(F)
    # Newton steps in ball arithmetic move the centre close to a solution, so that the box of the Krawczyk test can be tiny
    for _ in range(4):
        step = max(abs(float(c.mid())) + float(c.rad()) for c in CF)
        if step < 1e-24:
            break
        for jj, col in enumerate(sel):
            pq, c = divmod(col, 4)
            if c == 3:
                Wc[pq] = arb((Wc[pq] - CF[jj]).mid())
            else:
                Xc[pq][c] = arb((Xc[pq][c] - CF[jj]).mid())
        F, _ = residual_F(False)
        CF = newton_vector(F)
    step = max(abs(float(c.mid())) + float(c.rad()) for c in CF)
    dev = 0.0
    for pq in range(N):
        dev = max(dev, float(abs(Wc[pq] - W0[pq]).upper()))
        for c in range(3):
            dev = max(dev, float(abs(Xc[pq][c] - X0[pq][c]).upper()))
    last = None
    for factor in (4.0, 40.0, 4e3):
        r = max(step * factor, 1e-40)
        minw = min(float(w.mid()) for w in Wc)
        if r + dev >= minw:
            return bad("box radius %.2e not smaller than the smallest weight" % r)
        rb = arb(r)
        def jacobian_blocks(block_size=128):
            # sel is increasing, so each block touches consecutive points;
            # evaluate only the columns in that block, then discard it.
            for start in range(0, M, block_size):
                stop = min(start + block_size, M)
                Jblock = arb_mat(M, stop - start)
                entries = {}
                for jj in range(start, stop):
                    p, c = divmod(sel[jj], 4)
                    entries.setdefault(p, []).append((jj - start, c))
                for p, need in entries.items():
                    xb = [flint.arb(Xc[p][c].mid(), rb) for c in range(3)]
                    wb = flint.arb(Wc[p].mid(), rb)
                    val, gr = node_rows(n, idx, xb[0], xb[1], xb[2], True)
                    for k in range(M):
                        s_ = sc[k]
                        for jj, c in need:
                            Jblock[k, jj] = (wb * gr[k][c] * s_) if c < 3 else (val[k] * s_)
                yield start, Jblock
        # The symmetric-prism proof already uses a certified binary64
        # product enclosure with explicitly outward Arb endpoints. Try
        # it first, retaining the exact Arb product whenever it cannot
        # certify this same box (including ill-conditioned corrections).
        row_sums = None
        if M >= 128:
            from prism_equal_sym_proof import float_row_sums
            bounds = float_row_sums(Cm, jacobian_blocks())
            if np.all(np.isfinite(bounds)) and all(abs(CF[a]) + arb(rs)*rb < rb
                                                   for a, rs in enumerate(bounds)):
                row_sums = bounds
        if row_sums is None:
            row_sums = krawczyk_row_sums(Cmat, jacobian_blocks())
        worst = 0.0
        ok = True
        for a, rs in enumerate(row_sums):
            lhs = abs(CF[a]) + arb(rs) * rb
            if not (lhs < rb):
                ok = False
                worst = max(worst, float((lhs / rb).upper()))
                if os.environ.get("PRISM_PROOF_DEBUG"):
                    print("row", a, "lhs/r mid %.3g rad %.3g" % (float((lhs / rb).mid()), float((lhs / rb).rad())), "factor", factor, flush=True)
                else:
                    break
        last = worst
        if ok:
            dist = (float(r) + dev) * (1.0 + 1e-12)
            pos = minw > r + dev
            ex = dict(proved=True, mode="prism-orthogonal", dist=dist, pos=bool(pos), neg=False,
                      weights_proved="P" if pos else "?", equations=M, unknowns=4 * N, seconds=round(time.time() - t0, 1))
            return stored, ex
    return bad("Krawczyk test failed (ratio %.3g)" % (last or 0.0), equations=M, unknowns=4 * N)
