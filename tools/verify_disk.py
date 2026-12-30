"""Interval proof of cubature rules on the unit disk (domain "disk").

A rule of degree n is exact if sum_i w_i Z(x_i) = integral of Z over the disk for the (n + 1)(n + 2) / 2 Zernike functions
Z = Re / Im (z^m Q_lm(|z|^2)) with 0 <= m <= l <= n, l - m even (z = x + i y, Q_lm the integer polynomial with
R_l^m(r) = r^m Q_lm(r^2)); they span the polynomials of degree <= n, and the integral of Z over the disk is pi for
l = 0 and 0 otherwise.  As on the other domains the proof shows that an exact rule with positive weights exists within a
certified distance of the stored numbers; where the nodes lie is checked numerically (tools/build_atlas.py).

Method (Krawczyk test on a square system):
  * Unknowns: the weight and the two coordinates of every node (no symmetry reduction).  Unknown and equation counts differ,
    so the unknowns are written u = u0 + A v with the minimum-norm matrix A = pinv(J0) of the Jacobian J0 at the stored
    numbers; the square system is F(u0 + A v) = 0 in the M equations.  Rules whose Jacobian has no full row rank, and rules
    with fewer than M unknowns, are not proven here.
  * Values and Jacobian at the stored numbers: exact integer arithmetic (nodes rounded to 2^-60, weights to 2^-90, or a finer grid for high-precision stored decimals if the first proof fails; the rounding is part of the certified distance), rounded once to floating point
    intervals.
  * Variation of the Jacobian over the box: no interval evaluation on boxes, but the bounds sup |Z| <= 1 on the unit disk,
    |Z(x)| <= (r + sqrt(r^2 - 1))^l for |x| <= r (restriction to a line through the centre and the Chebyshev bound), the
    Markov inequality of Kellogg |grad p| <= l^2 sup |p| on the disk for the gradient, and its repetition for the second
    derivative, |D^2 Z| <= l^2 (l - 1)^2 sup |Z|.
"""
import math
from fractions import Fraction

import numpy as np

# The rounding helpers come from tools/verify_rigorous.py, which calls this module (bind() hands the module over, so that a
# script run as __main__ is not imported a second time).
vr = dn = up = mm_iv = gamma = TINY = None


def bind(module):
    global vr, dn, up, mm_iv, gamma, TINY
    vr = module
    dn, up, mm_iv, gamma, TINY = module.dn, module.up, module.mm_iv, module.gamma, module.TINY


U2 = 2.0 ** -52
DEBUG = False
EX = 60                 # nodes are rounded to multiples of 2^-EX
EW = 90                 # weights are rounded to multiples of 2^-EW
RES_TOL = 1e-11
INSIDE_TOL = 1e-12
MAX_SYSTEM = 4e7        # rows x unknowns of the Jacobian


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


def zernike_rows(n, k=1, refl=False):
    """[(l, m, part)] of the equations of a rule with the rotation group C_k (and, with refl, the reflection in the x axis):
    part 0 = real, 1 = imaginary part of z^m Q_lm(|z|^2) (m >= 1 only, not with reflection); only the multiples of k
    are invariant under the rotations.  With k = 1 and no reflection these are all (n + 1)(n + 2) / 2 equations."""
    rows = []
    for l in range(n + 1):
        for m in range(l % 2, l + 1, 2):
            if m % k:
                continue
            rows.append((l, m, 0))
            if m >= 1 and not refl:
                rows.append((l, m, 1))
    return rows


def q_coefficients(l, m):
    """Integer coefficients q_j (j = 0..p, p = (l - m) / 2) of Q_lm(t) = sum_j q_j t^j with R_l^m(r) = r^m Q_lm(r^2)."""
    p, q = (l + m) // 2, (l - m) // 2
    f = math.factorial
    a = [(-1) ** s * f(l - s) // (f(s) * f(p - s) * f(q - s)) for s in range(q + 1)]
    return [a[q - j] for j in range(q + 1)]


def gauss_powers(X, Y, m):
    """(X + iY)^k for k = 0..m as integer pairs."""
    out = [(1, 0)]
    for _ in range(m):
        a, b = out[-1]
        out.append((a * X - b * Y, a * Y + b * X))
    return out


def horner(q, T, e):
    """sum_j q_j T^j 2^(e (p - j)) with p = len(q) - 1 (the polynomial times 2^(e p)), integers."""
    h = q[-1]
    p = len(q) - 1
    for j in range(p - 1, -1, -1):
        h = h * T + (q[j] << (e * (p - j)))
    return h


class Exact:
    """Exact numerators of the rows at the points (X_i, Y_i) / 2^EX: value over 2^(EX l), gradient over 2^(EX (l - 1))."""

    def __init__(self, rows, X, Y, coord_bits=EX):
        n = max(r[0] for r in rows)
        self.rows = rows
        self.N = len(X)
        self.val = [[0] * self.N for _ in rows]
        self.gx = [[0] * self.N for _ in rows]
        self.gy = [[0] * self.N for _ in rows]
        T = [x * x + y * y for x, y in zip(X, Y)]
        mmax = max(r[1] for r in rows)
        pw = [gauss_powers(x, y, mmax) for x, y in zip(X, Y)]
        qc = {}
        e = 2 * coord_bits
        for k, (l, m, part) in enumerate(rows):
            if (l, m) not in qc:
                q = q_coefficients(l, m)
                qc[(l, m)] = (q, [j * q[j] for j in range(1, len(q))])
            q, qd = qc[(l, m)]
            for i in range(self.N):
                HQ = horner(q, T[i], e)
                zm = pw[i][m]
                self.val[k][i] = (zm[0] * HQ, zm[1] * HQ)[part]
                if l == 0:
                    continue
                # d/dx f = m z^(m-1) Q + 2 x z^m Q',  d/dy f = i m z^(m-1) Q + 2 y z^m Q'   (all over 2^(EX (l - 1)))
                dxr = dxi = 0
                if m >= 1:
                    zr = pw[i][m - 1]
                    dxr, dxi = m * zr[0] * HQ, m * zr[1] * HQ
                dyr, dyi = -dxi, dxr
                if qd:
                    HD = horner(qd, T[i], e)
                    tr, ti = zm[0] * HD, zm[1] * HD
                    dxr += 2 * X[i] * tr
                    dxi += 2 * X[i] * ti
                    dyr += 2 * Y[i] * tr
                    dyi += 2 * Y[i] * ti
                self.gx[k][i] = (dxr, dxi)[part]
                self.gy[k][i] = (dyr, dyi)[part]


def rnd(num, den):
    """Interval of floats around num / den (integers)."""
    return vr.ratio_lo_hi(num, den)


def disk_bounds(l, rho0):
    """(sup |Z|, sup |grad Z|, sup |D^2 Z|) of a row of degree l on the disk of radius rho0 (floats, rounded up)."""
    if rho0 > 1.5:
        # On radius R >= 1, restriction to a radial line and the Chebyshev
        # bound give sup |Z| <= (R + sqrt(R**2 - 1))**l <= (2 R)**l.
        # Apply Markov--Kellogg on the radius-R disk, scaling derivatives
        # by 1/R and 1/R**2; dropping these factors is conservative.
        # Evaluate the simpler upper bound exactly for exterior boxes.
        g = (2 * Fraction(rho0)) ** l
        return (vr.frac_hi(g), vr.frac_hi(l*l*g),
                vr.frac_hi(l*l*max(l-1, 0)**2*g))
    g = 1.0 if rho0 <= 1.0 else (rho0 + math.sqrt(rho0 * rho0 - 1.0)) ** l
    g = g * (1.0 + 1e-9)
    return g, float(l * l) * g * (1.0 + 1e-9), float(l * l * max(l - 1, 0) ** 2) * g * (1.0 + 1e-9)


def find_orbits(Xf, Wf, group, tol=1e-7, kforce=None):
    """Orbits of the weighted nodes under the group (list of 2 x 2 matrices of the maps found by atlas_symmetry.disk_maps).

    Returns (k, refl, orbits) with the number k of rotations, whether the reflection in the x axis belongs to the group and
    orbits = [dict(kind, size, index, par)] with kind "centre", "axis" (a node on a mirror axis, representative on the
    positive x axis, par = parity of the index j of the axis at the angle j pi / k) or "free"; None if the structure is not
    supported."""
    rots = [g for g in group if np.linalg.det(g) > 0]
    k = kforce or len(rots)       # a rule with only the centre node is invariant under every rotation
    refl = any(np.linalg.det(g) < 0 for g in group)
    if refl and not any(np.allclose(g, np.diag([1.0, -1.0]), atol=1e-7) for g in group):
        return None
    N = len(Wf)
    done = np.zeros(N, dtype=bool)
    orbits = []
    for i in range(N):
        if done[i]:
            continue
        p = Xf[i]
        members = set()
        for g in group:
            q = g @ p
            d = np.hypot(Xf[:, 0] - q[0], Xf[:, 1] - q[1])
            j = int(np.argmin(d))
            if d[j] > tol or abs(Wf[j] - Wf[i]) > 1e-9 * max(1.0, abs(Wf[i])):
                return None
            members.add(j)
        for j in members:
            done[j] = True
        r = math.hypot(p[0], p[1])
        size = len(members)
        if r < 1e-12:
            orbits.append(dict(kind="centre", size=size, index=i, par=0, nodes=sorted(members)))
            continue
        stab = len(group) // size
        if stab > 1:
            if not refl or stab != 2:
                return None
            a = math.atan2(p[1], p[0]) / (math.pi / k)
            jj = int(round(a))
            if abs(a - jj) > 1e-6:
                return None
            orbits.append(dict(kind="axis", size=size, index=i, par=jj % 2, nodes=sorted(members), r=r))
        else:
            orbits.append(dict(kind="free", size=size, index=i, par=0, nodes=sorted(members)))
    return k, refl, orbits


EXACT_DEV_MAX_NODES = 400   # up to this many nodes the deviation from the symmetric orbits is computed with exact fractions


def _pi_fraction(digits=60):
    """pi to about `digits` decimals (Machin), as a Fraction"""
    scale = 10 ** (digits + 10)

    def atan_inv(n):
        x = scale // n
        total, term, kk = x, x, 1
        while term:
            term = -term // (n * n)
            kk += 2
            total += term // kk
        return total
    return Fraction(16 * atan_inv(5) - 4 * atan_inv(239), scale)


_PI60 = _pi_fraction()


def _cos_sin(num, den):
    """cos and sin of 2 pi num / den, as Fractions accurate to about 1e-50 (Taylor series after reduction to [-pi, pi])"""
    num %= den
    if 2 * num > den:
        num -= den
    a = 2 * _PI60 * num / den
    c = sn = Fraction(0)
    term = Fraction(1)
    for j in range(0, 120):
        if j % 4 == 0:
            c += term
        elif j % 4 == 1:
            sn += term
        elif j % 4 == 2:
            c -= term
        else:
            sn -= term
        term = term * a / (j + 1)
        if abs(term) < Fraction(1, 10 ** 60):
            break
    return c.limit_denominator(10 ** 55), sn.limit_denominator(10 ** 55)


def exact_deviation(Xq, orbits, gx_pts, k, refl, coord_bits):
    """Upper bound (Fraction) of the distance of the stored nodes from the images of the dyadic representatives under the
    ideal group maps (rotations by 2 pi j / k, with the mirror at the x axis if refl), computed with fractions."""
    maps = []
    for j in range(k):
        cj, sj = _cos_sin(j, k)
        maps.append(((cj, -sj), (sj, cj)))
        if refl:
            maps.append(((cj, sj), (sj, -cj)))
    pts = [(Fraction(p[0]), Fraction(p[1])) for p in Xq]
    worst = Fraction(0)
    for o, (x, y) in zip(orbits, gx_pts):
        if o["kind"] == "axis":
            ct, st_ = _cos_sin(o["par"], 2 * k)
            r = Fraction(x, 1 << coord_bits)
            rep = (r * ct, r * st_)
        else:
            rep = (Fraction(x, 1 << coord_bits), Fraction(y, 1 << coord_bits))
        for (a, b), (c, d) in maps:
            q = (a * rep[0] + b * rep[1], c * rep[0] + d * rep[1])
            best = min((px - q[0]) ** 2 + (py - q[1]) ** 2 for px, py in pts)
            worst = max(worst, best)
    # square root with a slightly larger rational (relative 1e-9 plus 1e-45)
    root = Fraction(math.isqrt(int(worst * 10 ** 80)) + 1, 10 ** 40)
    return root * Fraction(1000000001, 1000000000) + Fraction(1, 10 ** 40)


def axis_group_deviation(Xq, Wq, orbits, gx_pts, Wt, k, refl, coord_bits, weight_bits):
    """Exact bijective node/weight deviation for C1, C2, D1 and D2.

    These groups use only coordinate signs and the axis representatives
    have rational coordinates. Match each ideal orbit to its own stored
    members, checking unique assignments and the complete partition.
    This avoids the large-rule floating-point angular error floor.
    """
    if k not in (1, 2):
        return None
    scale = 1 << coord_bits
    wscale = 1 << weight_bits
    signs = [(1, 1)]
    if refl:
        signs.append((1, -1))
    if k == 2:
        signs += [(-sx, -sy) for sx, sy in signs]
    worst = Fraction(0)
    devw = Fraction(0)
    seen = set()
    for o, (x, y), w in zip(orbits, gx_pts, Wt):
        if o["kind"] == "axis":
            rep = (Fraction(x, scale), Fraction(0))
            if o["par"]:
                rep = (-rep[0], rep[1]) if k == 1 else (rep[1], rep[0])
        else:
            rep = (Fraction(x, scale), Fraction(y, scale))
        ideal = {(sx * rep[0], sy * rep[1]) for sx, sy in signs}
        members = set(o["nodes"])
        if (len(ideal) != o["size"] or len(members) != o["size"]
                or seen & members):
            return None
        seen.update(members)
        for q in sorted(ideal):
            # A greedy assignment is sufficient: the exact maximum
            # distance of any bijection bounds the perturbation.
            j = min(members, key=lambda i: (Xq[i][0] - q[0]) ** 2 + (Xq[i][1] - q[1]) ** 2)
            worst = max(worst, (Xq[j][0] - q[0]) ** 2 + (Xq[j][1] - q[1]) ** 2)
            devw = max(devw, abs(Wq[j] - Fraction(w, wscale)))
            members.remove(j)
    if len(seen) != len(Wq):
        return None
    root = Fraction(math.isqrt(int(worst * 10 ** 80)) + 1, 10 ** 40)
    return root, devw


def exact_stored_residual(rows, Xq, Wq):
    """Bound the full Zernike residual directly at the exact stored decimals.

    The common coordinate denominator converts the evaluations to integer
    polynomial arithmetic; no float or dyadic approximation enters the sum.
    The constant target pi and the normalisation use its rational enclosure.
    """
    d = math.lcm(*(Fraction(v).denominator for p in Xq for v in p))
    n = max(l for l, _, _ in rows)
    xy = [(int(Fraction(x)*d), int(Fraction(y)*d)) for x, y in Xq]
    powers = [gauss_powers(x, y, n) for x, y in xy]
    radii2 = [x*x+y*y for x, y in xy]
    weights = [Fraction(w) for w in Wq]
    pi_lo, pi_hi = PI_FR
    worst = Fraction(0)
    for l, m, part in rows:
        q = q_coefficients(l, m)
        h = len(q)-1
        den = d**l
        total = Fraction(0)
        for t, pw, w in zip(radii2, powers, weights):
            radial = sum(a*t**j*d**(2*(h-j)) for j, a in enumerate(q))
            total += w*Fraction(pw[m][part]*radial, den)
        absolute = max(abs(total-pi_lo), abs(total-pi_hi)) if l == 0 else abs(total)
        worst = max(worst, absolute)
    return float(vr.frac_hi(worst/pi_lo))


def prove_group(n, Xq, Wq, group, coord_bits=EX, weight_bits=EW, *, stored_only=False):
    """Krawczyk proof with the symmetry group `group`; (stored, exist)."""
    N = len(Wq)
    Xf = np.array([[float(v) for v in p] for p in Xq])
    Wff = np.array([float(v) for v in Wq])
    found = find_orbits(Xf, Wff, group, kforce=n + 1 if float(np.hypot(Xf[:, 0], Xf[:, 1]).max()) < 1e-12 else None)
    if found is None:
        return None, dict(proved=False, mode="disk", reason="unsupported symmetry structure")
    k, refl, orbits = found
    mode = "d%d" % k if refl else ("c%d" % k if k > 1 else "full")
    if k == 1 and refl:
        mode = "mirror"
    rows = zernike_rows(n, k, refl)
    M = len(rows)
    R = len(orbits)
    npar = [{"centre": 0, "axis": 1, "free": 2}[o["kind"]] for o in orbits]
    U = R + sum(npar)
    # exact data of the representatives (an axis node is represented by its radius on the positive x axis)
    gx_pts = []
    for o in orbits:
        i = o["index"]
        if o["kind"] == "axis":
            gx_pts.append((math.isqrt(int((Fraction(Xq[i][0]) ** 2 + Fraction(Xq[i][1]) ** 2) * (1 << (2 * coord_bits)))), 0))
        else:
            gx_pts.append((int(round(Fraction(Xq[i][0]) * (1 << coord_bits))), int(round(Fraction(Xq[i][1]) * (1 << coord_bits)))))
    # distance of the stored nodes from the images of the dyadic representatives under the group (floating point, 1e-16 level)
    # (the maps found by disk_maps are fitted to the nodes; the ideal rotations are used here)
    ideal = []
    for j in range(k):
        cj, sj = math.cos(2 * math.pi * j / k), math.sin(2 * math.pi * j / k)
        ideal.append(np.array([[cj, -sj], [sj, cj]]))
        if refl:
            ideal.append(np.array([[cj, sj], [sj, -cj]]))
    Wt = [int(round(Fraction(Wq[o["index"]]) * (1 << weight_bits))) for o in orbits]
    exact_axis = axis_group_deviation(Xq, Wq, orbits, gx_pts, Wt, k, refl, coord_bits, weight_bits)
    if exact_axis is not None:
        devx, devw = exact_axis
    elif k in (1, 2):
        return None, dict(proved=False, mode=mode, reason="no exact orbit partition")
    elif N <= EXACT_DEV_MAX_NODES:
        devx = exact_deviation(Xq, orbits, gx_pts, k, refl, coord_bits)
    else:
        dev = 0.0
        for o, (x, y) in zip(orbits, gx_pts):
            i = o["index"]
            if o["kind"] == "axis":
                r = x / 2.0 ** coord_bits
                t = o["par"] * math.pi / k
                rep = r * np.array([math.cos(t), math.sin(t)])
            else:
                rep = np.array([x / 2.0 ** coord_bits, y / 2.0 ** coord_bits])
            for g in ideal:
                q = g @ rep
                dev = max(dev, float(np.hypot(Xf[:, 0] - q[0], Xf[:, 1] - q[1]).min()))
        devx = Fraction(dev * 1.01 + 2e-16)
    if exact_axis is None:
        devw = max(abs(Fraction(Wq[o["index"]]) - Fraction(t, 1 << weight_bits)) for o, t in zip(orbits, Wt))
    devx_f, devw_f = float(vr.frac_hi(devx)), float(vr.frac_hi(devw))
    r2max = max(Fraction(p[0]) ** 2 + Fraction(p[1]) ** 2 for p in Xq)
    margin = 1.0 - math.sqrt(float(r2max))
    minw = min(Wq)
    stored = dict(res_bound=float("inf"), res_ok=False, margin_exact=float(margin), minw_exact=float(minw),
                  quality_exact=("P" if minw > 0 else "N") + ("I" if margin >= 0 else "O"))
    if M > U:
        return stored, dict(proved=False, mode=mode, reason="%d equations but only %d unknowns" % (M, U))
    if M * U > MAX_SYSTEM:
        return stored, dict(proved=False, mode=mode, reason="system too large (%d x %d)" % (M, U))
    rmax0 = math.sqrt(float(max(Fraction(x, 1 << coord_bits) ** 2 + Fraction(y, 1 << coord_bits) ** 2 for x, y in gx_pts))) * (1 + 1e-12)
    ex = Exact(rows, [p[0] for p in gx_pts], [p[1] for p in gx_pts], coord_bits=coord_bits)
    pi_lo, pi_hi = PI_FR
    col = []
    c = R
    for i in range(R):
        col.append(c)
        c += npar[i]
    F_lo = np.zeros(M)
    F_hi = np.zeros(M)
    J_lo = np.zeros((M, U))
    J_hi = np.zeros((M, U))
    sizes = [o["size"] for o in orbits]
    for kk, (l, m, part) in enumerate(rows):
        den = 1 << (coord_bits * l)
        sig = [(-1) ** ((m // k) * o["par"]) if o["kind"] == "axis" else 1 for o in orbits]
        total = sum(sizes[i] * sig[i] * Wt[i] * ex.val[kk][i] for i in range(R))
        tot = Fraction(total, den << weight_bits)
        if l == 0:
            a, b = tot - pi_hi, tot - pi_lo
        else:
            a = b = tot
        F_lo[kk], F_hi[kk] = vr.frac_lo(a), vr.frac_hi(b)
        for i in range(R):
            J_lo[kk, i], J_hi[kk, i] = rnd(sizes[i] * sig[i] * ex.val[kk][i], den)
            if l >= 1 and npar[i] >= 1:
                d1 = (den >> coord_bits) << weight_bits
                J_lo[kk, col[i]], J_hi[kk, col[i]] = rnd(sizes[i] * sig[i] * Wt[i] * ex.gx[kk][i], d1)
                if npar[i] == 2:
                    J_lo[kk, col[i] + 1], J_hi[kk, col[i] + 1] = rnd(sizes[i] * Wt[i] * ex.gy[kk][i], d1)
    Wrep = np.array([float(vr.frac_lo(Fraction(t, 1 << weight_bits))) for t in Wt])
    size_a = np.array(sizes, dtype=float)
    ls = np.array([r[0] for r in rows])
    # residual bound of the stored decimals: centre residual plus first-order variation (Kellogg bound)
    gb = np.array([disk_bounds(int(l), max(1.0, rmax0 + 1e-6))[:2] for l in ls])
    Fabs = np.maximum(np.abs(F_lo), np.abs(F_hi))
    wsum = float((size_a * np.abs(Wrep)).sum()) * (1 + 1e-12)
    var = gb[:, 1] * devx_f * wsum + gb[:, 0] * devw_f * float(size_a.sum())
    res_bound = float(up(np.max(up(Fabs + var)) / math.pi))
    if DEBUG:
        print('Fabs max', Fabs.max(), 'var max', var.max(), 'devx', devx_f, 'wsum', wsum)
    if k == 1 and not refl and res_bound > RES_TOL and rmax0 > 1.5:
        # A global gradient bound can apply the farthest node's radius to
        # every weight, excessively inflating decimal-to-dyadic rounding.
        # The full set of stored Zernike moments is rational (except pi).
        res_bound = exact_stored_residual(rows, Xq, Wq)
    stored["res_bound"] = res_bound
    stored["res_ok"] = bool(res_bound <= RES_TOL)
    if stored_only:
        return stored, dict(proved=False, mode=mode, reason="stored numbers only")

    Jm, Jr = vr.to_midrad(J_lo, J_hi)
    Fm, Fr = vr.to_midrad(F_lo, F_hi)
    if np.linalg.matrix_rank(Jm) < M:
        return stored, dict(proved=False, mode=mode, reason="the Jacobian has no full row rank")
    A = np.linalg.pinv(Jm)
    JA_m, JA_r = mm_iv(Jm, Jr, A)
    try:
        Rinv = np.linalg.inv(JA_m)
    except np.linalg.LinAlgError:
        return stored, dict(proved=False, mode=mode, reason="singular system")
    I = np.eye(M)
    E_m, E_r = mm_iv(Rinv, np.zeros_like(Rinv), JA_m)
    E_r = up(E_r + np.abs(Rinv) @ JA_r * (1.0 + gamma(M + 2)))
    Qabs = up(np.abs(I - E_m) + E_r + TINY)
    RF = up(np.abs(Rinv) @ (np.abs(Fm) + Fr) * (1.0 + gamma(M + 2)) + TINY)
    absA = np.abs(A)
    sA = absA.sum(axis=1)                       # |u - u0| <= rho sA componentwise
    sW = sA[:R]
    # coordinate variation per orbit: largest sA of its position parameters
    sP = np.zeros(R)
    for i in range(R):
        if npar[i]:
            sP[i] = sA[col[i]:col[i] + npar[i]].max()
    colw = np.zeros(U)
    colw[:R] = 1.0

    def variation(rho):
        dW = rho * sW
        dX = rho * sP
        rho0 = rmax0 + math.sqrt(2.0) * float(dX.max()) + 1e-9
        # Limit the attempted displacement, not the radius of the input.
        # Interior rules retain the original limit; exterior rules may
        # already start at radii greater than 1.5.
        if not math.isfinite(rho0) or rho0 > max(1.5, 2*rmax0):
            return None
        gh = np.array([disk_bounds(int(l), rho0) for l in ls])
        V = np.zeros((M, U))
        V[:, :R] = 1.06 * gh[:, 1:2] * (size_a * math.sqrt(2.0) * dX)[None, :]
        w_abs = np.abs(Wrep) + 1e-18
        wcol = 1.06 * size_a[None, :] * (gh[:, 1:2] * dW[None, :] + gh[:, 2:3] * (w_abs * math.sqrt(2.0) * dX)[None, :])
        for i in range(R):
            for q in range(npar[i]):
                V[:, col[i] + q] = wcol[:, i]
        return up(V * 1.0001 + TINY)

    rho = float(up(max(1.02 * float(RF.max()), 1e-300)))
    proved = False
    for _ in range(120):
        V = variation(rho)
        if V is None:
            rho *= 0.5
            if rho < 1e-300:
                break
            continue
        extra = up(np.abs(Rinv) @ (V @ absA) * (1.0 + gamma(U + M + 4)))
        Qt = up(Qabs + extra)
        need = up(RF + rho * Qt.sum(axis=1) * (1.0 + gamma(M + 2)))
        if np.all(need < rho):
            proved = True
            break
        rho *= 1.25
        if rho > 1e-3:
            break
    if not proved:
        return stored, dict(proved=False, mode=mode, reason="Krawczyk test failed (|R F| %.1e, norm of the iteration matrix %.2e)"
                            % (float(RF.max()), float(Qabs.sum(axis=1).max())))
    # A signed rule has *at least one* strictly negative weight.  Enclose
    # both ends of each dyadic weight interval: Wrep is a lower bound and
    # cannot serve as an upper bound when proving a negative weight.
    dw = up(rho * sW * (1.0 + gamma(M + 2)))
    Wrep_hi = np.array([vr.frac_hi(Fraction(t, 1 << weight_bits)) for t in Wt])
    pos = bool(np.all(Wrep > dw))
    neg = bool(np.any(Wrep_hi < -dw))
    dist = float(up(rho * float(sA.max()) * 2.0 + devx_f * 2.0 + devw_f + 1e-16))
    exist = dict(proved=True, r=float(rho), mode=mode, equations=int(M), unknowns=int(U), dist=dist, pos=pos, neg=neg,
                 inside=bool(margin >= -INSIDE_TOL), outside=bool(margin < -INSIDE_TOL), weights_proved="P" if pos else ("N" if neg else "?"))
    exist["quality_proved"] = exist["weights_proved"] + ("I" if margin >= -INSIDE_TOL else "O")
    return stored, exist


def prove_disk(n, Xq, Wq):
    """Existence proof; returns (stored, exist) from exact decimals Xq (nodes) and Wq (weights).  The symmetry group of the
    stored rule is tried first, then its rotations, then no symmetry."""
    from atlas_symmetry import disk_maps
    x = np.array([[float(v) for v in p] for p in Xq])
    w = np.array([float(v) for v in Wq])
    group = disk_maps(x, w, 1e3 / max(float(np.abs(w).max()), 1e-300))
    tries = [group]
    rots = [g for g in group if np.linalg.det(g) > 0]
    if len(rots) != len(group):
        tries.append(rots)
    if len(rots) > 1:
        tries.append([np.eye(2)])
    best = None
    # High-precision input can lose its useful digits when rounded to the
    # ordinary dyadic grid. Retry the *same* enclosure test on a finer grid
    # before discarding symmetry. Neither acceptance tolerance nor the
    # interval bounds are relaxed. Ordinary binary64 data need no retry.
    has_extra_precision = any(Fraction(v).denominator.bit_length() > 80
                              for p in Xq for v in p)
    for g in tries:
        stored, exist = prove_group(n, Xq, Wq, g)
        if stored is None:
            continue
        if (has_extra_precision and stored.get("res_ok")
                and not exist.get("proved")
                and exist.get("reason", "").startswith("Krawczyk test failed")):
            refined_stored, refined_exist = prove_group(
                n, Xq, Wq, g, coord_bits=110, weight_bits=140)
            if refined_exist.get("proved"):
                return refined_stored, refined_exist
        if best is None:
            best = (stored, exist)
        if exist.get("proved"):
            return stored, exist
    if best is None:
        raise ValueError("no usable symmetry group")
    return best


def check(n, Xq, Wq):
    """(stored, exist) of a disk rule from exact decimals Xq (nodes) and Wq (weights)."""
    if vr is None:
        import verify_rigorous
        bind(verify_rigorous)
    return prove_disk(n, Xq, Wq)


def check_nearby(n, Xq, Wq, Yq, Vq):
    """Certify a rounded, positive interior rule via a separately proven nearby centre.

    Neither the supplied tuples nor a tolerance is changed. The ordinary
    stored-number check is mandatory. The witness is checked from scratch,
    not via its cached .proof. Exact rational L1 coordinate distances and
    absolute weight differences bound the index-by-index correspondence.
    The existing exact-rule enclosure is added by the triangle inequality.
    """
    if vr is None:
        import verify_rigorous
        bind(verify_rigorous)
    from atlas_symmetry import disk_maps
    x = np.array([[float(v) for v in p] for p in Xq])
    w = np.array([float(v) for v in Wq])
    group = disk_maps(x, w, 1e3 / max(float(np.abs(w).max()), 1e-300))
    stored, _ = prove_group(n, Xq, Wq, group, stored_only=True)
    # The normal verifier also tries an unrestricted group if a detected
    # reflection structure is unsupported.
    if stored is None:
        stored, _ = prove_group(n, Xq, Wq, [np.eye(2)], stored_only=True)
    if stored is None:
        raise ValueError("no usable symmetry group for stored disk rule")
    fail = lambda reason: (stored, dict(proved=False, mode="disk-nearby", reason=reason))
    if not stored.get("res_ok") or stored.get("quality_exact") != "PI":
        return fail("original stored-number check or strict PI quality failed")
    if len(Yq) != len(Xq) or len(Vq) != len(Wq) or any(len(p) != 2 for p in Yq):
        return fail("witness shape or point count differs")
    if (len(set(map(tuple, Xq))) != len(Xq) or
            len(set(map(tuple, Yq))) != len(Yq) or not Vq or min(Vq) <= 0):
        return fail("witness is not distinct and positive")
    # Same row order is required. This is a bijection of distinct rows;
    # neither nearest-neighbour estimates nor binary64 distances are used.
    delta = max(max(sum(abs(a-b) for a,b in zip(p,q)) for p,q in zip(Xq,Yq)),
                max(abs(a-b) for a,b in zip(Wq,Vq)))
    # The existing proof has no global distance cap, but this fallback is
    # allowed only inside the stricter unchanged residual tolerance.
    if delta >= Fraction(str(RES_TOL)):
        return fail("witness is too far from the original tuples")
    witness_stored, witness = prove_disk(n, Yq, Vq)
    if not (witness_stored.get("res_ok") and witness_stored.get("quality_exact") == "PI"
            and witness.get("proved") and witness.get("pos")):
        return fail("nearby witness was not independently proven PI")
    if not math.isfinite(witness.get("dist", math.inf)) or witness["dist"] < 0:
        return fail("invalid witness distance")
    d = Fraction(float(witness["dist"]))
    total = delta+d
    if total > Fraction(str(RES_TOL)):
        return fail("certified total distance exceeds the original tolerance")
    # A true interior proof, not merely the stored-number INSIDE_TOL check.
    # The witness radius is in the existing coordinate distance bound. The
    # positive minimum weight and separation ensure a distinct PI exact rule.
    if (d >= 1 or min(Vq) <= d or
            any(sum(v*v for v in p) >= (1-d)**2 for p in Yq)):
        return fail("exact witness enclosure is not strictly PI")
    # Distinct exact nodes: the simple rational infinity-distance test is
    # sufficient, and is cheap for the small reference batches.
    for i, p in enumerate(Yq):
        for q in Yq[:i]:
            if max(abs(a-b) for a,b in zip(p,q)) <= 2*d:
                return fail("exact witness enclosure may contain coincident nodes")
    out = dict(witness, mode="disk-nearby-" + witness["mode"],
               dist=vr.frac_hi(total), center_distance=vr.frac_hi(delta),
               witness_distance=witness["dist"], quality_proved="PI")
    return stored, out
