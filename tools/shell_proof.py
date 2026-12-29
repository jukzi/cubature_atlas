"""Interval proof of spherical product rules on the spherical shell R <= |x| <= 1 (domain "shell", inner radius R = 1/2).

The rules are products  x_ji = rho_j u_i,  w_ji = omega_j v_i  of
  * a radial Gauss rule with m nodes for the weight r^2 dr on [R, 1] (Gauss in t = r^2 for the weight t^(1/2) on [R^2, 1]),
    exact for the polynomials t^k, k < 2m, that is for the even powers r^k', k' < 4m, and
  * a rule (u_i, v_i) on the unit sphere S^2 of the degree n of the rule.
The structure of the argument is that of tools/ball_proof.py; only the radial part differs, because for R > 0 the radial
rule is not a classical Jacobi rule.  Its nodes t_j are the zeros of the monic orthogonal polynomial p_m (exact rational
Hankel system of the moments I_s = (1 - R^(2s+3)) / (2s+3) of r^(2s) r^2 dr).  Every stored node gets a rational bracket
with a sign change of p_m, so every zero is enclosed; the weights are the integrals of the Lagrange polynomials, evaluated
in ball arithmetic (flint arb) on the enclosures of the nodes.
"""
import math
from fractions import Fraction

import numpy as np
from scipy.spatial import cKDTree

import ball_proof
from ball_proof import shells, INF, INSIDE_TOL, RES_TOL

R = Fraction(1, 2)
RF = float(R)
VOLUME = 4.0 * math.pi / 3.0 * (1.0 - RF ** 3)


def radial_count(n):
    """Smallest number of radial nodes for the degree n: 2m - 1 >= floor(n / 2)."""
    return (n // 2 + 2) // 2


def moment(s):
    return (1 - R ** (2 * s + 3)) / (2 * s + 3)


def orthogonal_poly(m):
    """Coefficients c_0..c_m (c_m = 1) of the monic polynomial of degree m orthogonal to t^0..t^(m-1) for the radial weight."""
    A = [[moment(s + k) for k in range(m)] + [-moment(s + m)] for s in range(m)]
    for i in range(m):
        piv = next(r for r in range(i, m) if A[r][i] != 0)
        A[i], A[piv] = A[piv], A[i]
        for r in range(m):
            if r != i and A[r][i] != 0:
                f = A[r][i] / A[i][i]
                A[r] = [a - f * b for a, b in zip(A[r], A[i])]
    return [A[i][m] / A[i][i] for i in range(m)] + [Fraction(1)]


def ev(c, t):
    v = Fraction(0)
    for a in reversed(c):
        v = v * t + a
    return v


def sgn(x):
    return (x > 0) - (x < 0)


def brackets(m, guesses):
    """Rational brackets (lo, hi), narrowed by bisection, of the m zeros of p_m near the stored values."""
    c = orthogonal_poly(m)
    out = []
    for g in guesses:
        g = Fraction(float(g))
        eps = Fraction(1, 10 ** 12)
        while True:
            lo, hi = g - eps, g + eps
            if sgn(ev(c, lo)) * sgn(ev(c, hi)) < 0:
                break
            eps *= 10
            if eps > Fraction(1, 10 ** 5):
                raise ArithmeticError("no sign change near a stored radial node")
        for _ in range(120):
            mid = (lo + hi) / 2
            if sgn(ev(c, mid)) == sgn(ev(c, lo)):
                lo = mid
            else:
                hi = mid
        out.append((lo, hi))
    out.sort()
    for a, b in zip(out[:-1], out[1:]):
        if not a[1] < b[0]:
            raise ArithmeticError("radial brackets overlap")
    if not (R * R < out[0][0] and out[-1][1] < 1):
        raise ArithmeticError("radial nodes outside the shell")
    return out


def weights(br):
    """Enclosures (lo, hi) of the radial weights from ball arithmetic on the node enclosures."""
    from flint import arb, ctx
    ctx.prec = 300
    m = len(br)
    ts = []
    for lo, hi in br:
        a = arb(lo.numerator) / lo.denominator
        b = arb(hi.numerator) / hi.denominator
        ts.append(arb((a + b).mid() / 2, float((b - a).mid()) * 0.51 + 1e-60))
    I = [arb(moment(s).numerator) / moment(s).denominator for s in range(m)]
    out = []
    for j in range(m):
        poly = [arb(1)]                      # coefficients, lowest first
        den = arb(1)
        for k in range(m):
            if k == j:
                continue
            new = [arb(0)] * (len(poly) + 1)
            for i, a in enumerate(poly):
                new[i + 1] += a
                new[i] -= a * ts[k]
            poly = new
            den *= ts[j] - ts[k]
        w = sum((a * I[s] for s, a in enumerate(poly)), arb(0)) / den
        lo, hi = w.lower(), w.upper()
        out.append((float(lo) * (1 - 1e-15), float(hi) * (1 + 1e-15)))
    return out


def shell_product_proof(n, Xq, Wq):
    import verify_sphere
    X = np.array([[float(v) for v in p] for p in Xq])
    W = np.array([float(v) for v in Wq])
    N = len(W)
    rmax = math.sqrt(float(max(sum(v * v for v in p) for p in Xq)))
    rmin = math.sqrt(float(min(sum(v * v for v in p) for p in Xq)))
    marg = min(1.0 - rmax, rmin - RF)
    minw = min(Wq)
    quality = ("P" if minw > 0 else "N") + ("I" if marg >= -INSIDE_TOL else "O")
    base = dict(margin_exact=float(marg), minw_exact=float(minw), quality_exact=quality)
    bad = lambda why: (dict(res_bound=INF, res_ok=False, **base), dict(proved=False, mode="shell-product", reason=why))

    r, shell, radii = shells(X)
    m = len(radii)
    if m != radial_count(n) or N % m:
        return bad("not a spherical product rule: %d shells, %d nodes, degree %d" % (m, N, n))
    S = N // m
    try:
        br = brackets(m, radii ** 2)
        enc = weights(br)
    except (ArithmeticError, StopIteration) as e:
        return bad("radial rule: %s" % e)
    rho_lo = np.array([float(np.nextafter(math.sqrt(float(lo)), -INF)) for lo, hi in br])
    rho_hi = np.array([float(np.nextafter(math.sqrt(float(hi)), INF)) for lo, hi in br])
    rho_lo = np.nextafter(rho_lo, -INF)
    rho_hi = np.nextafter(rho_hi, INF)
    rho = (rho_lo + rho_hi) / 2
    drho = (rho_hi - rho_lo) / 2 * (1 + 1e-12) + 1e-300
    om_lo = np.array([e[0] for e in enc])
    om_hi = np.array([e[1] for e in enc])
    om = (om_lo + om_hi) / 2
    dom = (om_hi - om_lo) / 2 * (1 + 1e-12) + 1e-300
    if np.any(np.abs(rho - radii) > 1e-9):
        return bad("the shells are not the radial Gauss nodes")
    last = np.where(shell == m - 1)[0]
    U = X[last] / r[last][:, None]
    tree = cKDTree(U)
    dist_u, idx = tree.query(X / r[:, None])
    seen = np.zeros((m, S), dtype=bool)
    for k in range(N):
        if dist_u[k] > 1e-9 or seen[shell[k], idx[k]]:
            return bad("the shells do not carry the same directions")
        seen[shell[k], idx[k]] = True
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
    # as in ball_proof, relative to the volume of the shell: the radial error enters with 1 / (int r^2 dr) = 3 / (1 - R^3)
    radial = float(np.sum(dom + om * n * drho))
    res = (3.0 / (1.0 - RF ** 3) * radial + st_s["res_bound"] + (N * mis_w + n * VOLUME * mis_x) / VOLUME) * (1 + 1e-9)
    stored = dict(res_bound=float(np.nextafter(res, INF)), res_ok=bool(res <= RES_TOL), **base)
    exist = dict(proved=True, mode="shell-product", dist=float(np.nextafter(dist, INF)), pos=pos, neg=False, inside=True,
                 outside=False, shells=m, directions=S, weights_proved="P" if pos else "?",
                 quality_proved="PI" if pos else "?I")
    if marg < -INSIDE_TOL:
        exist["quality_proved"] = exist["weights_proved"] + "O"
    return stored, exist


def check(n, Xq, Wq):
    """Entry point of tools/verify_rigorous.py (only product rules are proved)."""
    import verify_rigorous
    import verify_sphere
    verify_sphere.bind(verify_rigorous)
    return shell_product_proof(n, Xq, Wq)
