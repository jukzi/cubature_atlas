"""Interval proof of cubature rules on the unit sphere S^2 (domain "sphere").

A rule of degree n is exact if sum_i w_i Y(x_i) = integral of Y over the sphere for the (n+1)^2 spherical harmonics Y_lm
(l <= n).  The proof shows that an exact rule with nodes on the sphere exists within a certified distance of the stored
numbers and certifies the sign of its weights; it is an existence proof like the one of tools/verify_rigorous.py for the other
domains. The ambient degree-one singleton has an independent exterior centroid proof instead.

Method (Krawczyk test on a square subsystem):
  * Unknowns: the weight w_r and up to two chart parameters t_r of every orbit representative.  The node of the chart is
    x(t) = q / |q| with q = p + t_1 c_1 + t_2 c_2 (p = stored node on the sphere, c_j integer vectors that are fixed by the
    stabiliser of p), so the symmetric structure of the rule is kept exactly: the rule is the union of the images g x(t) of the
    representatives under the symmetry group H of the stored rule (signed permutations of the axes; H = {1} for a rule
    without symmetry).
  * Equations: the real and imaginary parts of sum_i w_i Y_lm(x_i) - delta_{l0} sqrt(4 pi), l <= n, m >= 0.  For a rule that is
    invariant under H these equations span an invariant space of dimension d_inv (character formula); d_inv independent rows
    (pivoted QR of the Jacobian) are a square system after a minimum-norm change of variables u = u0 + A v, the other rows
    follow from them.
  * Values and Jacobian at the stored nodes: interval arithmetic with outward rounding (a vectorised recurrence of the
    spherical harmonics; derivatives along the sphere by the ladder operators of the angular momentum).
  * Variation of the Jacobian over the box: no interval evaluation on boxes, but the bounds |Y_lm| <= s_l = sqrt((2l+1)/(4 pi)),
    |grad Y| <= l s_l, |Hess Y| <= l^2 s_l (Y_lm is a member of an orthonormal basis of the (2l+1)-dimensional space V_l, the
    addition theorem gives sum_m |Y_lm(x)|^2 = s_l^2, and the directional derivative along the sphere is i b.L with an
    operator norm of at most l on V_l).
"""
import math
from fractions import Fraction

import numpy as np
from scipy.linalg import qr
from scipy.spatial import cKDTree

from atlas_symmetry import symmetry_maps

# The rounding helpers come from tools/verify_rigorous.py, which calls this module (bind() hands the module over, so that a
# script run as __main__ is not imported a second time).
vr = dn = up = iv_mul = mm_iv = gamma = TINY = None


def bind(module):
    global vr, dn, up, iv_mul, mm_iv, gamma, TINY
    vr = module
    dn, up, iv_mul, mm_iv, gamma, TINY = module.dn, module.up, module.iv_mul, module.mm_iv, module.gamma, module.TINY

U2 = 2.0 ** -52
PI_LO = 3.141592653589793
PI_HI = 3.1415926535897936


def _pi_fractions():
    """Fractions lo < pi < hi, 60 digits (Machin's formula in integer arithmetic)."""
    prec = 10 ** 70

    def arctan_inv(x):
        total = term = prec // x
        k = 1
        while term:
            term //= x * x
            k += 2
            total += term // k if (k // 2) % 2 == 0 else -(term // k)
        return total

    pi = 4 * (4 * arctan_inv(5) - arctan_inv(239))
    return Fraction(pi - 10 ** 8, prec), Fraction(pi + 10 ** 8, prec)


PI_FR = _pi_fractions()

RES_TOL = 1e-11
INSIDE_TOL = 1e-12
MAX_REFINE = 6
MAX_SYSTEM = 2e8      # legacy dense path; rules with symmetry (e.g. sym24 at degree 250: 63001 x 2634, 4.4 GB, 65 min)
BLOCKED_SYSTEM = 6e7    # larger positive full systems use the RAM-budgeted blocked path


# ---------------------------------------------------------------- interval helpers (tuples of arrays lo, hi)


def iv(x):
    x = np.asarray(x, dtype=float)
    return x, x


def iadd(a, b):
    return dn(a[0] + b[0]), up(a[1] + b[1])


def isub(a, b):
    return dn(a[0] - b[1]), up(a[1] - b[0])


def ineg(a):
    return -a[1], -a[0]


def imul(a, b):
    return iv_mul(a[0], a[1], b[0], b[1])


def isqrt_ratio(p, q):
    """Interval around sqrt(p / q) for integers p >= 0, q > 0."""
    f = math.sqrt(p / q)
    return float(dn(f * (1.0 - 4e-16))), float(up(f * (1.0 + 4e-16)))


def sqrt_iv(a):
    return dn(np.sqrt(a[0])), up(np.sqrt(a[1]))


def const(c):
    return np.float64(c[0]), np.float64(c[1])


def cmul(a, b):
    """Product of complex intervals a = (re, im), b = (re, im)."""
    return isub(imul(a[0], b[0]), imul(a[1], b[1])), iadd(imul(a[0], b[1]), imul(a[1], b[0]))


def cadd(a, b):
    return iadd(a[0], b[0]), iadd(a[1], b[1])


def group_sum(iv_, starts, counts):
    """Interval sum over the consecutive groups starts[i] : starts[i] + counts[i] (rounding errors included)."""
    lo, hi = iv_
    mag = np.maximum(np.abs(lo), np.abs(hi))
    err = (counts + 1.0) * U2 * np.add.reduceat(mag, starts)
    return dn(np.add.reduceat(lo, starts) - err), up(np.add.reduceat(hi, starts) + err)


# ---------------------------------------------------------------- spherical harmonics with interval arithmetic


class Harmonics:
    """Y_lm(x_i), 0 <= m <= l <= n at points x_i = p_i / |p_i| given by dyadic coordinates p_i = (X, Y, Z) / 2^E (integers).

    The value is evaluated exactly in integers on the homogeneous extension (no rounding growth of the three-term
    recurrence) and rounded once: Y_lm(p / r) = N_lm (-1)^m (2m-1)!! (X + iY)^m Q_lm(Z, R2) / (2^((m+l) E) (l-m)! r^l) with
    N_lm = sqrt((2l+1)(l-m)! / (4 pi (l+m)!)), r^2 = R2 / 4^E and the integer recurrence
    T_l = (2l-1) Z T_(l-1) - (l+m-1)(l-m-1) R2 T_(l-2), T_m = 2^(mE), T_(m+1) = (2m+1) Z T_m,
    Q_lm = T_l / ((l-m)! 2^(lE)).  Columns are cached for the last three m."""

    def __init__(self, n, coords, E, rep_of_image):
        self.n = n
        self.E = E
        self.X, self.Y, self.Z = coords               # lists of Python ints
        self.rep = np.asarray(rep_of_image)
        self.N = len(self.X)
        self.cache = {}
        self.exact = {}
        self.Tcache = {}
        self.stream_data = None
        self.pair_keys = {}
        for k in range(self.N):
            self.pair_keys.setdefault((self.X[k], self.Y[k]), []).append(k)
        self.zkeys = {}
        for k in range(self.N):
            self.zkeys.setdefault((abs(self.Z[k]), (self.X[k] ** 2 + self.Y[k] ** 2 + self.Z[k] ** 2)), []).append(k)
        self.wcur = {key: (1, 0) for key in self.pair_keys}       # (X + iY)^m as integers
        self.wm = 0
        self.r2 = {}
        for k in range(self.N):
            self.r2[int(self.rep[k])] = self.X[k] ** 2 + self.Y[k] ** 2 + self.Z[k] ** 2
        self.fact = [1]
        for k in range(1, 2 * n + 3):
            self.fact.append(self.fact[-1] * k)
        self.pi4 = (4.0 * PI_LO, 4.0 * PI_HI)

    def inv_rpow(self):
        """Interval of r^(-l) per image, l = 0..n: array (n + 1, N)."""
        if hasattr(self, "_rinv"):
            return self._rinv
        E = self.E
        one = 1 << (2 * E)
        lo = np.empty((self.n + 1, self.N))
        hi = np.empty((self.n + 1, self.N))
        for rep, r2 in self.r2.items():
            d = Fraction(r2 - one, one)
            dlo, dhi = vr.frac_lo(d), vr.frac_hi(d)
            ks = np.nonzero(self.rep == rep)[0]
            dm = max(abs(dlo), abs(dhi))
            for l in range(self.n + 1):
                # r^-l = (1 + d)^(-l/2) = exp(x) with x = -(l/2) ln(1 + d), |ln(1 + d) - d| <= d^2
                x_lo = float(dn(-(l / 2.0) * (dhi + dm * dm)))
                x_hi = float(up(-(l / 2.0) * (dlo - dm * dm)))
                xm = max(abs(x_lo), abs(x_hi))
                if xm > 1e-2:
                    raise ValueError("node too far from the sphere")
                lo[l, ks] = float(dn(1.0 + x_lo - xm * xm))
                hi[l, ks] = float(up(1.0 + x_hi + xm * xm))
        self._rinv = (lo, hi)
        return self._rinv

    def inv_rpow_minus1(self):
        """Interval of r^(-l) - 1 per representative: dict rep -> (lo, hi) arrays over l = 0..n (width about 1e-30)."""
        if hasattr(self, "_rm1"):
            return self._rm1
        one = 1 << (2 * self.E)
        out = {}
        for rep, r2 in self.r2.items():
            d = Fraction(r2 - one, one)
            dlo, dhi = vr.frac_lo(d), vr.frac_hi(d)
            dm = max(abs(dlo), abs(dhi))
            lo = np.empty(self.n + 1)
            hi = np.empty(self.n + 1)
            for l in range(self.n + 1):
                x_lo = float(dn(-(l / 2.0) * (dhi + dm * dm)))
                x_hi = float(up(-(l / 2.0) * (dlo - dm * dm)))
                xm = max(abs(x_lo), abs(x_hi))
                lo[l] = float(dn(x_lo - 1.5 * xm * xm))
                hi[l] = float(up(x_hi + 1.5 * xm * xm))
            out[rep] = (lo, hi)
        self._rm1 = out
        return out

    def ccoef(self, l, m):
        """Interval of (-1)^m (2m-1)!! N_lm (a positive factor up to its sign)."""
        df = 1
        for k in range(1, m + 1):
            df *= 2 * k - 1
        clo, chi = vr.ratio_lo_hi((2 * l + 1) * self.fact[l - m] * df * df, self.fact[l + m])
        c_lo = float(dn(math.sqrt(clo) / math.sqrt(self.pi4[1]) * (1 - 4e-16)))
        c_hi = float(up(math.sqrt(chi) / math.sqrt(self.pi4[0]) * (1 + 4e-16)))
        return (-c_hi, -c_lo) if m % 2 else (c_lo, c_hi)

    def advance_w(self, m):
        """Bring the stored complex powers (X + iY)^m to the exponent m (m increases by one at a time)."""
        while self.wm < m:
            for key, (a, b) in self.wcur.items():
                x, y = key
                self.wcur[key] = (a * x - b * y, a * y + b * x)
            self.wm += 1

    def column(self, m):
        """Complex intervals Y_lm for l = m..n: ((re_lo, re_hi), (im_lo, im_hi)) of shape (n - m + 1, N)."""
        if m in self.cache:
            return self.cache[m]
        n, E, N = self.n, self.E, self.N
        L = n - m + 1
        self.advance_w(m)
        # (X + iY)^m / 2^(mE) as float intervals per image
        wre_lo = np.empty(N)
        wre_hi = np.empty(N)
        wim_lo = np.empty(N)
        wim_hi = np.empty(N)
        den = 1 << (m * E)
        for key, ks in self.pair_keys.items():
            a, b = self.wcur[key]
            lo, hi = vr.ratio_lo_hi(a, den)
            wre_lo[ks], wre_hi[ks] = lo, hi
            lo, hi = vr.ratio_lo_hi(b, den) if b >= 0 else tuple(-v for v in vr.ratio_lo_hi(-b, den))[::-1]
            wim_lo[ks], wim_hi[ks] = lo, hi
        # Q_lm(|Z|, R2) per distinct (|Z|, R2) as float intervals, sign (-1)^(l-m) for negative Z
        qlo = np.empty((L, N))
        qhi = np.empty((L, N))
        stream = self.stream_data is not None
        if stream:
            wint, Ew, Wlo, Whi, xr_lo, xr_hi = self.stream_data
            total_re = [0] * L
            total_im = [0] * L
        for (za, r2), ks in self.zkeys.items():
            T = [1 << (m * E)]
            if L > 1:
                T.append((2 * m + 1) * za * T[0])
            for l in range(m + 2, n + 1):
                T.append((2 * l - 1) * za * T[-1] - (l + m - 1) * (l - m - 1) * r2 * T[-2])
            if stream:
                # The full system has one representative per point. Accumulate
                # weighted integer numerators immediately instead of retaining
                # an O(N*n) table of multi-kilobit exact integers per m.
                pr = [0, 0, 0, 0]
                for k in ks:
                    a, b = self.wcur[(self.X[k], self.Y[k])]
                    w = wint[int(self.rep[k])]
                    j = 2 if self.Z[k] < 0 else 0
                    pr[j] += w*a
                    pr[j+1] += w*b
                for i, t in enumerate(T):
                    sg = -1 if i % 2 else 1
                    total_re[i] += t * (pr[0] + sg * pr[2])
                    total_im[i] += t * (pr[1] + sg * pr[3])
            else:
                self.Tcache[(za, r2)] = T
            ks_arr = np.array(ks)
            for i, t in enumerate(T):
                l = m + i
                lo, hi = vr.ratio_lo_hi(t, self.fact[l - m] << (l * E))
                qlo[i, ks_arr] = lo
                qhi[i, ks_arr] = hi
        zneg = np.array([self.Z[k] < 0 for k in range(N)])
        if not stream:
            # exact sums over the images of every representative
            nrep = len(self.r2)
            ex_re = [[0] * nrep for _ in range(L)]
            ex_im = [[0] * nrep for _ in range(L)]
            for (za, r2), ks in self.zkeys.items():
                # Equal absolute heights and squared radii can occur in
                # distinct orbits with different weights (e.g. dual tetrahedra).
                # Keep the shared recurrence, but accumulate per representative.
                by_rep = {}
                for k in ks:
                    rep = int(self.rep[k])
                    pr = by_rep.setdefault(rep, [0, 0, 0, 0])
                    a, b = self.wcur[(self.X[k], self.Y[k])]
                    j = 2 if self.Z[k] < 0 else 0
                    pr[j] += a
                    pr[j+1] += b
                Tz = self.Tcache[(za, r2)]
                for rep, pr in by_rep.items():
                    for i, t in enumerate(Tz):
                        sg = -1 if i % 2 else 1
                        ex_re[i][rep] += t * (pr[0] + sg * pr[2])
                        ex_im[i][rep] += t * (pr[1] + sg * pr[3])
            self.exact[m] = (ex_re, ex_im)
        for i in range(L):
            if i % 2 == 1:
                lo = np.where(zneg, -qhi[i], qlo[i])
                hi = np.where(zneg, -qlo[i], qhi[i])
                qlo[i], qhi[i] = lo, hi
        rl_lo, rl_hi = self.inv_rpow()
        out_re_lo = np.empty((L, N))
        out_re_hi = np.empty((L, N))
        out_im_lo = np.empty((L, N))
        out_im_hi = np.empty((L, N))
        if stream:
            corr_re = []
            corr_im = []
        for i in range(L):
            l = m + i
            c_lo, c_hi = self.ccoef(l, m)
            fac = iv_mul(qlo[i], qhi[i], rl_lo[l], rl_hi[l])
            fac = iv_mul(fac[0], fac[1], np.float64(c_lo), np.float64(c_hi))
            out_re_lo[i], out_re_hi[i] = iv_mul(fac[0], fac[1], wre_lo, wre_hi)
            out_im_lo[i], out_im_hi[i] = iv_mul(fac[0], fac[1], wim_lo, wim_hi)
            if stream:
                # Correct the weighted homogeneous moment for exact radial
                # normalization: Y_lm(p)(r^-l-1). The correction uses outward
                # arithmetic, while its tiny multiplier avoids cancellation.
                raw = iv_mul(qlo[i], qhi[i], np.float64(c_lo), np.float64(c_hi))
                for wl,wh,dest in ((wre_lo,wre_hi,corr_re),(wim_lo,wim_hi,corr_im)):
                    v = iv_mul(raw[0],raw[1],wl,wh)
                    v = iv_mul(v[0],v[1],xr_lo[self.rep,l],xr_hi[self.rep,l])
                    v = iv_mul(v[0],v[1],Wlo[self.rep],Whi[self.rep])
                    mag = float(np.sum(np.maximum(np.abs(v[0]),np.abs(v[1]))))
                    err = float(up((N+2)*U2*mag*(1.0+gamma(N+2))+N*TINY))
                    dest.append((float(dn(np.sum(v[0])-err)),float(up(np.sum(v[1])+err))))
        if stream:
            self.exact[m] = ((total_re,corr_re),(total_im,corr_im))
        out = ((out_re_lo, out_re_hi), (out_im_lo, out_im_hi))
        if not (np.all(np.isfinite(out_re_lo)) and np.all(np.isfinite(out_re_hi))):
            raise ValueError("overflow in the spherical harmonics")
        self.cache[m] = out
        return out


def sqrt_scalar_4pi():
    lo = math.sqrt(4.0 * PI_LO)
    hi = math.sqrt(4.0 * PI_HI)
    return float(dn(lo * (1.0 - 2e-16))), float(up(hi * (1.0 + 2e-16)))


# ---------------------------------------------------------------- group and orbits


def invariant_dimension(H, n):
    """Dimension of the H-invariant polynomials of degree <= n on the sphere (character formula)."""
    total = 0.0
    for g in H:
        det = round(float(np.linalg.det(g)))
        r = g if det > 0 else -g
        cos = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0))
        theta = math.acos(cos)
        sign = 1 if det > 0 else -1
        for l in range(n + 1):
            chi = 1.0 + 2.0 * sum(math.cos(m * theta) for m in range(1, l + 1))
            total += (sign ** l) * chi
    value = total / len(H)
    if abs(value - round(value)) > 1e-6:
        raise ValueError("non-integer invariant dimension %r" % value)
    return int(round(value))


def snap(p, S):
    """Representative p made exactly invariant under the elements S that fix it (float equality, not only close)."""
    q = sum(g @ p for g in S) / len(S)
    for _ in range(2):
        for i in range(3):
            if abs(q[i]) < 1e-9:
                q[i] = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                if abs(abs(q[i]) - abs(q[j])) < 1e-9 and q[i] != 0.0:
                    a = 0.5 * (abs(q[i]) + abs(q[j]))
                    q[i] = math.copysign(a, q[i])
                    q[j] = math.copysign(a, q[j])
    return q


def build_orbits(X, W, H):
    """Orbit representatives with images, stabiliser-fixed chart vectors; None if the rule does not have the structure."""
    N = len(W)
    tree = cKDTree(X)
    used = np.zeros(N, dtype=bool)
    reps = []
    for i in range(N):
        if used[i]:
            continue
        p0 = X[i] / np.linalg.norm(X[i])
        S = [g for g in H if np.linalg.norm(g @ p0 - p0) < 1e-8]
        p = snap(p0, S)
        if any(not np.array_equal(g @ p, p) for g in S):
            return None, "representative %d cannot be made exactly invariant under its stabiliser" % i
        images = {}
        for g in H:
            q = g @ p
            images[tuple(q)] = g
        members = []
        for key in images:
            d, j = tree.query(np.array(key))
            if d > 1e-8 or used[j]:
                return None, "orbit of node %d does not match the stored nodes" % i
            used[j] = True
            members.append(j)
        w = float(np.mean(W[members]))
        if np.max(np.abs(W[members] - w)) > 1e-12 * max(1.0, abs(w)):
            return None, "weights of the orbit of node %d differ" % i
        M = sum(g for g in S)
        cols = []
        rank = int(np.linalg.matrix_rank(M))
        for k in range(3):
            if len(cols) == rank - 1:
                break
            c = M[:, k]
            if not np.any(c):
                continue
            t = c - (c @ p) * p
            if np.linalg.norm(t) < 1e-6:
                continue
            if all(np.linalg.norm(np.cross(t, tj)) > 1e-6 * np.linalg.norm(t) * np.linalg.norm(tj) for tj in [c2 - (c2 @ p) * p for c2 in cols]):
                cols.append(c)
        if len(cols) != rank - 1:
            return None, "stabiliser-fixed chart of node %d has %d directions, expected %d" % (i, len(cols), rank - 1)
        reps.append(dict(p=p, w=w, images=[g for g in images.values()], keys=list(images.keys()), c=cols, members=members))
    return reps, None


# ---------------------------------------------------------------- the system


def prove_sphere(n, X, W, force_trivial_group=False, debug=None, force_blocked=False):
    """Existence proof; returns the dict stored under "exist"."""
    X = np.asarray(X, dtype=float)
    W = np.asarray(W, dtype=float)
    r = dict(domain="sphere", nodes=X, weights=W)
    H = [np.eye(3)] if force_trivial_group else symmetry_maps(r)
    reps, why = build_orbits(X, W, H)
    if reps is None:
        H = [np.eye(3)]
        reps, why = build_orbits(X, W, H)
        if reps is None:
            return dict(proved=False, mode="sphere", reason=why)
    mode = "sym%d" % len(H) if len(H) > 1 else "full"
    R = len(reps)
    counts = np.array([len(q["keys"]) for q in reps], dtype=float)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int)
    d_r = np.array([len(q["c"]) for q in reps])
    M = R + int(d_r.sum())
    k_need = invariant_dimension(H, n)
    if k_need > M:
        return dict(proved=False, mode=mode, reason="%d equations but only %d unknowns" % (k_need, M))
    central = any(np.allclose(g, -np.eye(3)) for g in H)
    rows_all = sum(2 * l + 1 for l in range(0, n + 1, 2 if central else 1))
    blocked = (force_blocked or rows_all * M > BLOCKED_SYSTEM) and len(H)==1 and rows_all==k_need and np.all(W>0)
    if blocked:
        from sphere_block_proof import memory_fits
        fits,need,free=memory_fits(rows_all,M,n,R)
        if not fits:
            return dict(proved=False, mode=mode, reason="blocked sphere workspace %.2f GiB exceeds half available RAM (%s)" %
                        (need/2**30,"unknown" if free is None else "%.2f GiB"%(free/2**30)))
    elif rows_all * M > MAX_SYSTEM:
        return dict(proved=False, mode=mode, reason="system too large (%d x %d)" % (rows_all, M))

    E = 110
    Ew = 170
    for q in reps:
        # dyadic base point with E bits (exact: float * 2^E is exact); equal or zero coordinates stay equal or zero
        q["pi"] = [int(round(float(v) * 2.0 ** E)) for v in q["p"]]
        q["wi"] = int(Fraction(float(q["w"])) * (1 << Ew))
    res0 = None
    prev = None
    for attempt in range(MAX_REFINE + 1):
        out = _attempt(n, X, W, reps, mode, R, counts, starts, d_r, M, k_need, E, Ew, debug, central, blocked)
        nw = out.pop("_nw", None)
        if res0 is None:
            res0 = out.get("res_bound")
        if out.get("proved") or nw is None:
            break
        A, fm, tcol = nw[:3]
        size = float(np.max(np.abs(fm)))
        if prev is not None and size > 0.5 * prev:
            break
        prev = size
        if len(nw)==4:
            step = np.zeros(M)
            step[nw[3]] = -(A @ fm)
            del A,nw
        else:
            step = -(A @ fm)
        for i, q in enumerate(reps):
            q["wi"] += int(round(Fraction(float(step[i])) * (1 << Ew)))
            pi = list(q["pi"])
            for j, cj in enumerate(q["c"]):
                dt = int(round(Fraction(float(step[tcol[(i, j)]])) * (1 << E)))
                pi = [pc + dt * int(round(float(cj[k]))) for k, pc in enumerate(pi)]
            r_ = math.isqrt(sum(c * c for c in pi))
            q["pi"] = [(1 if c >= 0 else -1) * (((abs(c) << E) * 2 + r_) // (2 * r_)) for c in pi]
    if res0 is not None:
        out["res_bound"] = res0
    return out


def _attempt(n, X, W, reps, mode, R, counts, starts, d_r, M, k_need, E, Ew, debug, central=False, blocked=False):
    """One Krawczyk attempt at the dyadic centre stored in reps (q["pi"], q["wi"]); on failure "_nw" carries the Newton data."""
    for q in reps:
        q["p"] = np.array([float(Fraction(c, 1 << E)) for c in q["pi"]])
        q["w"] = float(Fraction(q["wi"], 1 << Ew))
        q["keys"] = [tuple(g @ q["p"]) for g in q["images"]]
    P = np.array([q["p"] for q in reps])
    P2 = iadd(iadd(imul(iv(P[:, 0]), iv(P[:, 0])), imul(iv(P[:, 1]), iv(P[:, 1]))), imul(iv(P[:, 2]), iv(P[:, 2])))
    nrm = sqrt_iv(P2)
    Ph = []
    for k in range(3):
        a = P[:, k]
        lo = np.where(a >= 0, a / nrm[1], a / nrm[0])
        hi = np.where(a >= 0, a / nrm[0], a / nrm[1])
        Ph.append((dn(lo - 3e-16), up(hi + 3e-16)))
    # images and tangent vectors
    img_rep = np.concatenate([[i] * len(q["keys"]) for i, q in enumerate(reps)]).astype(int)
    G = np.concatenate([np.array(q["images"]) for q in reps])          # (Nimg, 3, 3) exact signed permutation matrices

    def apply(Gm, V):
        """Exact application of signed permutation matrices to interval vectors V = [3 x (lo, hi)] given per image."""
        out = []
        for a in range(3):
            lo = np.zeros(len(Gm))
            hi = np.zeros(len(Gm))
            for b in range(3):
                s = Gm[:, a, b]
                l_ = np.where(s > 0, V[b][0], np.where(s < 0, -V[b][1], 0.0))
                h_ = np.where(s > 0, V[b][1], np.where(s < 0, -V[b][0], 0.0))
                lo = lo + l_
                hi = hi + h_
            out.append((lo, hi))
        return out

    base = [(Ph[a][0][img_rep], Ph[a][1][img_rep]) for a in range(3)]
    Xi = apply(G, base)
    # tangent vectors of the two chart directions at the image points, and their rotation axes b = x cross tau
    cvec = np.zeros((R, 2, 3))
    for i, q in enumerate(reps):
        for j, c in enumerate(q["c"]):
            cvec[i, j] = c
    axes = []
    for j in range(2):
        cj = [(cvec[:, j, a][img_rep], cvec[:, j, a][img_rep]) for a in range(3)]
        cj_img = apply(G, cj)
        dotv = iadd(iadd(imul(cj_img[0], Xi[0]), imul(cj_img[1], Xi[1])), imul(cj_img[2], Xi[2]))
        tau = [isub(cj_img[a], imul(dotv, Xi[a])) for a in range(3)]
        b = [isub(imul(Xi[1], tau[2]), imul(Xi[2], tau[1])), isub(imul(Xi[2], tau[0]), imul(Xi[0], tau[2])),
             isub(imul(Xi[0], tau[1]), imul(Xi[1], tau[0]))]
        axes.append(b)
    # operator coefficients of the derivative i b.L = a_plus L_+ + a_minus L_- + a_z L_z with
    # a_plus = (i b_x + b_y) / 2, a_minus = (i b_x - b_y) / 2, a_z = i b_z
    half = (0.5, 0.5)
    coef = []
    for b in axes:
        bx, by, bz = b
        ap = (imul(half, by), imul(half, bx))
        am = (ineg(imul(half, by)), imul(half, bx))
        az = ((np.zeros_like(bz[0]), np.zeros_like(bz[0])), bz)
        coef.append((ap, am, az))

    wcol = np.arange(R)
    tcol = {}
    col = R
    for i in range(R):
        for j in range(d_r[i]):
            tcol[(i, j)] = col
            col += 1
    coords = [[], [], []]
    for gm, ri in zip(G, img_rep):
        pi = reps[ri]["pi"]
        for a in range(3):
            coords[a].append(sum(int(round(gm[a, b])) * pi[b] for b in range(3)))
    Hm = Harmonics(n, coords, E, img_rep)
    Wr = np.array([q["w"] for q in reps])
    # q["w"] is rounded from the exact dyadic q["wi"] / 2**Ew.
    # Enclose both positive and negative centres; a relative interval
    # multiplied by a negative centre would reverse its endpoints.
    wa = Wr * (1.0 - 3e-16)
    wb = Wr * (1.0 + 3e-16)
    Wlo = dn(np.minimum(wa, wb))
    Whi = up(np.maximum(wa, wb))
    rows_mid = np.empty((k_need,M),dtype=np.float64) if blocked else []
    rows_rad = np.empty((k_need,M),dtype=np.float32) if blocked else []
    rows_l = []
    F_lo = []
    F_hi = []
    sq4pi = sqrt_scalar_4pi()
    zerosM = np.zeros(M)

    def finish(vals, l, rhs):
        """vals: list of (lo, hi) arrays over images for [value, deriv_1, deriv_2] -> row midpoints, radii, residual."""
        mid = np.zeros(M)
        rad = np.zeros(M)
        s = group_sum(vals[0], starts, counts)
        m_, r_ = vr.to_midrad(*s)
        mid[:R] = m_
        rad[:R] = r_
        F_lo.append(rhs[0])
        F_hi.append(rhs[1])
        for j in (0, 1):
            dsum = group_sum(vals[1 + j], starts, counts)
            dsum = imul((Wlo, Whi), dsum)
            m2, r2 = vr.to_midrad(*dsum)
            for i in range(R):
                if d_r[i] > j:
                    mid[tcol[(i, j)]] = m2[i]
                    rad[tcol[(i, j)]] = r2[i]
        if blocked:
            from sphere_block_proof import outward_radius32
            rows_mid[len(rows_l)] = mid
            rows_rad[len(rows_l)] = outward_radius32(rad)
        else:
            rows_mid.append(mid)
            rows_rad.append(rad)
        rows_l.append(l)

    wint = [q["wi"] for q in reps]
    xm1 = Hm.inv_rpow_minus1()
    xr_lo = np.array([xm1[i][0] for i in range(R)])        # (R, n + 1)
    xr_hi = np.array([xm1[i][1] for i in range(R)])
    if blocked:
        Hm.stream_data = wint,Ew,Wlo,Whi,xr_lo,xr_hi
    pi_lo, pi_hi = PI_FR
    sumw = sum(w * int(c) for w, c in zip(wint, counts))     # sum of the weights times 2^Ew

    def exact_F(m, l):
        """Intervals of Re and Im of F_lm = sum_i w_i Y_lm(x_i) - delta sqrt(4 pi) from exact integer sums."""
        ex_re, ex_im = Hm.exact[m]
        i = l - m
        D = (1 << ((m + l) * E)) * Hm.fact[l - m]
        c = Hm.ccoef(l, m)
        out = []
        if blocked:
            for totals,corrections in (ex_re,ex_im):
                lo,hi = vr.ratio_lo_hi(totals[i],D << Ew)
                cl,ch = iv_mul(np.float64(lo),np.float64(hi),np.float64(c[0]),np.float64(c[1]))
                cl,ch = iadd((cl,ch),corrections[i])
                out.append((float(cl),float(ch)))
        for ex in (() if blocked else (ex_re, ex_im)):
            Nr = ex[i]
            total = sum(w * v for w, v in zip(wint, Nr))
            lo, hi = vr.ratio_lo_hi(total, D << Ew)
            A_lo = np.empty(R)
            A_hi = np.empty(R)
            for r_ in range(R):
                A_lo[r_], A_hi[r_] = vr.ratio_lo_hi(Nr[r_], D)
            t = iv_mul(xr_lo[:, l], xr_hi[:, l], A_lo, A_hi)
            t = iv_mul(t[0], t[1], Wlo, Whi)
            tl, th = float(np.sum(t[0])), float(np.sum(t[1]))
            err = (R + 1) * U2 * float(np.sum(np.maximum(np.abs(t[0]), np.abs(t[1]))))
            tl, th = float(dn(tl - err)), float(up(th + err))
            lo, hi = float(dn(lo + tl)), float(up(hi + th))
            cl, ch = iv_mul(np.float64(lo), np.float64(hi), np.float64(c[0]), np.float64(c[1]))
            out.append((float(cl), float(ch)))
        if l == 0 and m == 0:
            # F_00 = (sum w - 4 pi) / sqrt(4 pi)
            a = Fraction(sumw, 1 << Ew) - 4 * pi_hi
            b = Fraction(sumw, 1 << Ew) - 4 * pi_lo
            lo, hi = vr.frac_lo(a), vr.frac_hi(b)
            q = sqrt_scalar_4pi()
            cands = [lo / q[0], lo / q[1], hi / q[0], hi / q[1]]
            out[0] = (float(dn(min(cands))), float(up(max(cands))))
        return out[0], out[1]

    for m in range(n + 1):
        for old in [k for k in Hm.cache if k < m - 1]:
            del Hm.cache[old]
        for old in [k for k in Hm.exact if k < m]:
            del Hm.exact[old]           # the exact integer sums of earlier m are not needed any more (memory)
        Hm.Tcache.clear()
        Ym = Hm.column(m)
        Yp = Hm.column(m + 1) if m + 1 <= n else None
        Ymm = Hm.column(m - 1) if m >= 1 else None
        for l in range(m, n + 1):
            i = l - m
            y = ((Ym[0][0][i], Ym[0][1][i]), (Ym[1][0][i], Ym[1][1][i]))
            # neighbours Y_{l,m+1} and Y_{l,m-1} (Y_{l,-1} = - conj Y_{l,1})
            if m + 1 <= l:
                ip = l - (m + 1)
                yp = ((Yp[0][0][ip], Yp[0][1][ip]), (Yp[1][0][ip], Yp[1][1][ip]))
                cp = isqrt_ratio(l * (l + 1) - m * (m + 1), 1)
            else:
                yp = None
            if m >= 1:
                im_ = l - (m - 1)
                ym = ((Ymm[0][0][im_], Ymm[0][1][im_]), (Ymm[1][0][im_], Ymm[1][1][im_]))
            else:
                ip1 = l - 1
                if l >= 1:
                    Y1 = Hm.column(1)
                    ym = ((ineg((Y1[0][0][ip1], Y1[0][1][ip1]))), (Y1[1][0][ip1], Y1[1][1][ip1]))
                else:
                    ym = None
            cm = isqrt_ratio(l * (l + 1) - m * (m - 1), 1) if ym is not None else None
            derivs = []
            for ap, am, az in coef:
                d = None
                if yp is not None:
                    d = cmul((ap[0], ap[1]), yp)
                    d = ((imul(d[0], const(cp)), imul(d[1], const(cp))))
                if ym is not None:
                    t = cmul((am[0], am[1]), ym)
                    t = (imul(t[0], const(cm)), imul(t[1], const(cm)))
                    d = t if d is None else cadd(d, t)
                if m != 0:
                    t = cmul((az[0], az[1]), y)
                    t = (imul(t[0], (np.float64(m), np.float64(m))), imul(t[1], (np.float64(m), np.float64(m))))
                    d = t if d is None else cadd(d, t)
                if d is None:
                    d = ((np.zeros_like(y[0][0]), np.zeros_like(y[0][0])), (np.zeros_like(y[0][0]), np.zeros_like(y[0][0])))
                derivs.append(d)
            if central and l % 2:
                continue        # odd degrees vanish identically: the nodes come in pairs x, -x with equal weights
            Fre, Fim = exact_F(m, l)
            finish([y[0], derivs[0][0], derivs[1][0]], l, Fre)
            if m >= 1:
                finish([y[1], derivs[0][1], derivs[1][1]], l, Fim)
    Jm = rows_mid if blocked else np.array(rows_mid)
    Jr = rows_rad if blocked else np.array(rows_rad)
    del rows_mid, rows_rad
    lrow = np.array(rows_l)
    Flo = np.array(F_lo)
    Fhi = np.array(F_hi)
    if debug is not None:
        debug.update(Jm=Jm, Flo=Flo, Fhi=Fhi, reps=reps, lrow=lrow, tcol=tcol, R=R)
    # residual of the stored numbers (relative to the area): largest |F_k| / sqrt(4 pi)
    Fabs = np.maximum(np.abs(Flo), np.abs(Fhi))
    res_bound = float(up(np.max(Fabs) / sq4pi[0]))
    out = dict(res_bound=res_bound, nodes=len(W), orbits=R)
    if blocked:
        from sphere_block_proof import certify
        proof=certify(Jm,Jr,Flo,Fhi,lrow,reps,R,counts,tcol,Wr,X,W,vr,debug)
        return dict(mode="full-blocked",**out,**proof)
    # select k_need independent rows
    if Jm.shape[0] == k_need and debug is None:
        sel = np.arange(k_need)                 # square system: every row is used (saves the pivoted QR and the copies)
        J0, Jr0 = Jm, Jr
    else:
        Q, Rr, piv = qr(Jm.T, mode="economic", pivoting=True)
        del Q, Rr
        sel = np.sort(piv[:k_need])
        J0 = Jm[sel]
        Jr0 = Jr[sel]
    F0 = (Flo[sel], Fhi[sel])
    ls = lrow[sel]
    A = np.linalg.inv(J0) if J0.shape[0] == J0.shape[1] else np.linalg.pinv(J0)
    JA_m, JA_r = mm_iv(J0, Jr0, A)
    del Jm, Jr, J0, Jr0
    Rinv = np.linalg.inv(JA_m)
    E_m, E_r = mm_iv(Rinv, np.zeros_like(Rinv), JA_m)
    del JA_m
    E_r = up(E_r + np.abs(Rinv) @ JA_r * (1.0 + gamma(k_need + 2)))
    del JA_r
    np.negative(E_m, out=E_m)
    E_m[np.diag_indices(k_need)] += 1.0         # I - E_m (the exact identity entries are added in floating point as before)
    Qabs = up(np.abs(E_m) + E_r + TINY)
    del E_m, E_r
    fm = 0.5 * F0[0] + 0.5 * F0[1]
    fr = up(np.maximum(F0[1] - fm, fm - F0[0]))
    RF = up(np.abs(Rinv) @ (np.abs(fm) + fr) * (1.0 + gamma(k_need + 2)) + TINY)
    # variation of the Jacobian over the box |v| <= rho
    absA = np.abs(A)
    sA = absA.sum(axis=1)                       # |u - u0| <= rho sA componentwise
    cn = np.zeros((R, 2))
    for i, q in enumerate(reps):
        for j, c in enumerate(q["c"]):
            cn[i, j] = float(np.linalg.norm(c))
    s_l = np.sqrt((2.0 * ls + 1.0) / (4.0 * math.pi)) * (1.0 + 1e-9)
    Gk = ls * s_l * (1.0 + 1e-9)
    Hk = (1.12 * ls * ls + 3.4 * ls) * s_l * (1.0 + 1e-9)
    img = counts
    wabs = np.maximum(np.abs(Wlo), np.abs(Whi))

    def jac_variation(rho):
        dW = up(rho * sA[:R] * (1.0 + gamma(k_need + 2)))
        dT = np.zeros((R, 2))
        for (i, j), cidx in tcol.items():
            dT[i, j] = rho * sA[cidx]
        ct = (cn * dT).sum(axis=1)                          # sum_j |c_j| |t_j| per representative
        if np.any(ct > 0.05):
            return None
        V = np.zeros((k_need, M))
        V[:, :R] = (1.06 * Gk[:, None]) * (img * ct)[None, :]
        for (i, j), cidx in tcol.items():
            V[:, cidx] = img[i] * (dW[i] * 1.06 * cn[i, j] * Gk + (wabs[i] + dW[i]) * Hk * cn[i, j] * ct[i])
        return up(V * 1.0001 + TINY)

    rho = float(up(max(1.02 * float(RF.max()), 1e-300)))
    if debug is not None:
        debug.update(sA=sA, RF=RF, Qabs=Qabs, Rinv=Rinv)
    proved = False
    for _ in range(120):
        V = jac_variation(rho)
        if V is None:
            rho *= 0.5
            continue
        extra = up(np.abs(Rinv) @ (V @ absA) * (1.0 + gamma(M + k_need + 4)))
        if debug is not None:
            debug.setdefault('trace', []).append((rho, float(extra.sum(axis=1).max()), float(V.sum(axis=1).max())))
        Qt = up(Qabs + extra)
        need = up(RF + rho * (Qt.sum(axis=1)) * (1.0 + gamma(k_need + 2)))
        if np.all(need < rho):
            proved = True
            break
        rho *= 1.25
        if rho > 1e-3:
            break
    if not proved:
        return dict(proved=False, mode=mode, reason="Krawczyk test failed (|R F| %.1e, norm of the iteration matrix %.2e)" % (float(RF.max()), float(Qabs.sum(axis=1).max())), _nw=(A, fm, tcol), **out)
    # The sign of at least one weight suffices for quality N.
    # Round the maximum change and the resulting endpoints outward.
    dw = up(rho * sA[:R] * (1.0 + gamma(k_need + 2)))
    pos = bool(np.all(dn(Wlo - dw) > 0))
    neg = bool(np.any(up(Whi + dw) < 0))
    # distance of the exact rule's nodes and weights from the stored numbers
    stored_dev = 0.0
    for q in reps:
        for key, j in zip(q["keys"], q["members"]):
            stored_dev = max(stored_dev, float(np.linalg.norm(np.array(key) / np.linalg.norm(np.array(key)) - X[j])))
        for j in q["members"]:
            stored_dev = max(stored_dev, abs(W[j] - q["w"]))
    dist = float(up(rho * float(sA.max()) * 2.0 + stored_dev + 4e-16))
    return dict(proved=True, r=float(rho), mode=mode, equations=int(k_need), unknowns=int(M), dist=dist, pos=pos, neg=neg,
                inside=True, outside=False, weights_proved="P" if pos else ("N" if neg else "?"),
                quality_proved=("P" if pos else ("N" if neg else "?")) + "I", **out)


# ---------------------------------------------------------------- driver interface of tools/verify_rigorous.py


def exact_stored_residual(n, Xq, Wq):
    """Bound all stored monomials and normalized projected spherical harmonics.

    No orbit fitting or weight averaging: all exact decimal fractions enter
    integer sums with common denominators. For harmonics the homogeneous
    Gegenbauer recurrence is the one used by Harmonics, with common coordinate
    denominator D instead of 2**E. Division by |p|**l is bounded separately.
    The returned maximum retains the existing relative harmonic criterion and
    additionally checks the monomials of the actual (unprojected) stored nodes.
    """
    if len(Wq)*math.comb(n+3,3)>2_000_000:
        return float("inf")
    D = math.lcm(*(v.denominator for p in Xq for v in p))
    WD = math.lcm(*(v.denominator for v in Wq))
    X, Y, Z = [[int(p[a]*D) for p in Xq] for a in range(3)]
    W = [int(w*WD) for w in Wq]
    R2 = [x*x+y*y+z*z for x,y,z in zip(X,Y,Z)]
    delta = max(abs(Fraction(r,D*D)-1) for r in R2)
    if delta>=1:
        return float("inf")
    area_lo, area_hi = (4*p for p in PI_FR)
    weight_sum = Fraction(sum(W),WD)
    bound = max(abs(weight_sum-area_lo),abs(weight_sum-area_hi))/area_lo

    def df(k):
        return math.prod(range(k,0,-2))

    # Sphere moment divided by 4 pi: product (a-1)!! / (sum(a)+1)!!.
    powers = [[[x**e for x in c] for e in range(n+1)] for c in (X,Y,Z)]
    for i in range(n+1):
        for j in range(n+1-i):
            for k in range(n+1-i-j):
                l = i+j+k
                target = Fraction(0) if i%2 or j%2 or k%2 else Fraction(df(i-1)*df(j-1)*df(k-1),df(l+1))
                q = Fraction(sum(w*x*y*z for w,x,y,z in zip(W,powers[0][i],powers[1][j],powers[2][k])),WD*D**l)
                bound = max(bound,abs(q-target*area_lo)/area_lo,abs(q-target*area_hi)/area_lo)
    # Exact homogeneous harmonics: retain both real and imaginary rows.
    # (1 +/- delta)^(-ceil(l/2)) encloses r^(-l); the maximum deviation
    # from 1 is attained on the lower-radius side, by convexity.
    radial = [(1-delta)**(-((l+1)//2))-1 for l in range(n+1)]
    re, im = [1]*len(W), [0]*len(W)
    fact = [math.factorial(l) for l in range(2*n+1)]
    for m in range(n+1):
        old = [0]*len(W)
        t = [1]*len(W)
        for l in range(m,n+1):
            if l:
                den = WD*D**l*fact[l-m]
                # sqrt((2l+1)(l-m)!/(l+m)!) times (2m-1)!! / (4 pi).
                # Bound the square root with exact fixed-point integer arithmetic.
                num = (2*l+1)*fact[l-m]*df(2*m-1)**2
                root = Fraction(math.isqrt((num << 240)//fact[l+m])+1,1 << 120)
                coef = root/area_lo
                for c in (re, im) if m else (re,):
                    terms = [w*a*b for w,a,b in zip(W,c,t)]
                    mag = Fraction(abs(sum(terms)),den)+radial[l]*Fraction(sum(abs(v) for v in terms),den)
                    bound = max(bound,coef*mag)
            # T_(l+1)=(2l+1) Z T_l - (l+m)(l-m) R2 T_(l-1).
            old,t = t,[(2*l+1)*z*v-(l+m)*(l-m)*r*u for z,v,r,u in zip(Z,t,R2,old)]
        re,im = [a*x-b*y for a,b,x,y in zip(re,im,X,Y)],[a*y+b*x for a,b,x,y in zip(re,im,X,Y)]
    return vr.frac_hi(bound)


def check(n, Xq, Wq):
    """(stored, exist) of a sphere rule from exact decimals Xq (nodes) and Wq (weights)."""
    if vr is None:
        import verify_rigorous
        bind(verify_rigorous)
    if n == 1 and len(Xq) == len(Wq) == 1:
        from sphere_singleton_proof import check as check_singleton
        margin = -abs(sum(v*v for v in Xq[0]) - 1)
        lo, hi = (4*p for p in PI_FR)
        return check_singleton(Xq, Wq, lo, hi, margin, RES_TOL, INSIDE_TOL)
    X = np.array([[float(v) for v in p] for p in Xq])
    W = np.array([float(v) for v in Wq])
    dev = max(abs(sum(v * v for v in p) - 1) for p in Xq)       # | |x|^2 - 1 | exactly
    margin = -float(dev) / 1.0
    minw = min(Wq)
    q = ("P" if minw > 0 else "N") + ("I" if margin >= -INSIDE_TOL else "O")
    from surface_proof_scope import exterior_surface_reason
    reason = exterior_surface_reason("sphere", n, q)
    if reason:
        res = exact_stored_residual(n, Xq, Wq)
        stored = dict(res_bound=float(res), res_ok=bool(res <= RES_TOL),
                      margin_exact=float(margin), minw_exact=float(minw), quality_exact=q)
        return stored, dict(proved=False, mode="sphere-surface-scope", reason=reason)
    # For larger exact O_h rules, keep the decimal center and use the
    # complete invariant system in Arb. This avoids binary64 interval
    # overestimation; an unavailable certificate leaves the old path intact.
    exist = None
    # A complete square interpolation system needs only weights as
    # variables: exact normalized decimal directions remain fixed.
    if minw > 0 and len(Wq) == (n+1)**2:
        try:
            from sphere_fixed_interpolation_proof import prove as prove_fixed
            exist = prove_fixed(n, Xq, Wq, vr, res_tol=RES_TOL, inside_tol=INSIDE_TOL)
        except ImportError:
            pass
    if exist is None and n >= 45 and minw > 0:
        try:
            from sphere_octahedral_proof import prove as prove_octahedral
            exist = prove_octahedral(n, Xq, Wq)
        except ImportError:
            pass
    if exist is None:
        exist = prove_sphere(n, X, W)
    if not exist.get("proved") and n <= 14 and len(Wq) == 72:
        # A proper icosahedral 12+60 orbit has fewer invariant equations than
        # the signed-permutation subgroup recognized by prove_sphere.
        import sphere_icosahedral_proof
        ico = sphere_icosahedral_proof.prove(n, Xq, Wq)
        if ico is not None:
            exist = ico
    if not exist.get("proved") and minw > 0:
        # Exact proper-icosahedral orbits need not be signed-permutation
        # orbits. Independently certify the full invariant system.
        from sphere_icosahedral_generic_proof import prove as prove_y
        ico = prove_y(n, Xq, Wq)
        if ico is not None:
            exist = ico
    res = exist.get("res_bound", float("inf"))
    if minw < 0:
        # The signed branch is bounded by the independent stored-decimal
        # calculation (including absolute weighted projection errors).
        res = exact_stored_residual(n, Xq, Wq)
    elif res > RES_TOL:
        # The existence system uses orbit representatives, not the original
        # decimals. A direct, independent stored-number test can be sharper.
        res = min(res, exact_stored_residual(n, Xq, Wq))
    stored = dict(res_bound=float(res), res_ok=bool(res <= RES_TOL), margin_exact=float(margin), minw_exact=float(minw),
                  quality_exact=q)
    exist.pop("res_bound", None)
    exist.pop("nodes", None)
    exist.pop("orbits", None)
    if exist.get("proved"):
        exist["quality_proved"] = exist["weights_proved"] + ("I" if margin >= -INSIDE_TOL else "O")
    return stored, exist
