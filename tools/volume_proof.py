"""Interval proof of cubature rules on the circular cylinder (x^2 + y^2 <= 1, |z| <= 1) and the circular cone (x^2 + y^2 <= z^2,
0 <= z <= 1): domains "cylinder" and "cone".

The nodes (x, y, z) and weights are the unknowns of a Krawczyk test in ball arithmetic (python-flint) for the moment equations of all monomials
x^a y^b z^c of degree <= n (the exact integrals are rational multiples of pi).  The system is made square by keeping as many
unknowns free as there are equations (pivoted QR on the columns of the Jacobian at the stored numbers); the others stay at their stored
values.  An exact rule within the distance dist of the stored numbers exists if the Krawczyk operator maps the box into itself.
Whether the nodes lie inside the domain is only checked numerically (margin), as for every domain.
The residual bound of the stored numbers is evaluated exactly (ball arithmetic) for all monomials, relative to the volume; all monomials are
bounded by 1 on both domains.
"""
import math
from fractions import Fraction

import numpy as np

INF = float("inf")
RES_TOL = 1e-11
INSIDE_TOL = 1e-12
VOLUME = {"cylinder": 2.0 * math.pi, "cone": math.pi / 3.0}


def _dfact(k):
    r = 1
    while k > 1:
        r *= k
        k -= 2
    return r


def moment_over_pi(dom, a, b, c):
    """Exact rational q with  integral of x^a y^b z^c over the domain = q pi."""
    if a % 2 or b % 2:
        return Fraction(0)
    disk = Fraction(2 * _dfact(a - 1) * _dfact(b - 1), _dfact(a + b) * (a + b + 2))
    if dom == "cylinder":
        return Fraction(0) if c % 2 else disk * Fraction(2, c + 1)
    return disk / (a + b + c + 3)


def basis(n):
    return [(a, b, c) for a in range(n + 1) for b in range(n + 1 - a) for c in range(n + 1 - a - b)]


def prove(dom, n, Xq, Wq):
    from flint import arb, arb_mat, ctx
    from scipy.linalg import qr
    ctx.prec = 200
    N = len(Wq)
    X0 = np.array([[float(c) for c in p] for p in Xq])
    W0 = np.array([float(w) for w in Wq])
    exps = basis(n)
    M = len(exps)
    q = 4 * N
    if q < M:
        return dict(proved=False, mode="volume-krawczyk", reason="more equations (%d) than unknowns (%d)" % (M, q))
    pi = arb.pi()
    target = []
    for e in exps:
        m = moment_over_pi(dom, *e)
        target.append(arb(m.numerator) / m.denominator * pi)

    def jac_float():
        J = np.zeros((M, q))
        for m, e in enumerate(exps):
            xp = [X0[:, k] ** e[k] for k in range(3)]
            J[m, 3::4] = xp[0] * xp[1] * xp[2]
            for k in range(3):
                if e[k]:
                    g = e[k] * X0[:, k] ** (e[k] - 1)
                    for j in range(3):
                        if j != k:
                            g = g * xp[j]
                    J[m, k::4] = W0 * g
        return J

    J0 = jac_float()
    scale = np.abs(J0).max(axis=0)
    scale[scale == 0] = 1.0
    if q > M:
        _, _, piv = qr(J0 / scale, pivoting=True)
        free = sorted(int(i) for i in piv[:M])
    else:
        free = list(range(q))
    Jsf = J0[:, free]
    rs = np.abs(Jsf).max(axis=1)
    rs[rs == 0] = 1.0
    cs = np.abs(Jsf / rs[:, None]).max(axis=0)
    cs[cs == 0] = 1.0
    Jn = Jsf / rs[:, None] / cs[None, :]
    cond = np.linalg.cond(Jn)
    if cond > 1e13:
        return dict(proved=False, mode="volume-krawczyk", reason="Jacobian is numerically singular (condition %.1e)" % cond)
    Yf = (np.linalg.inv(Jn) / cs[:, None]) / rs[None, :]
    col = {c: k for k, c in enumerate(free)}

    def residual_and_jac(offsets, want_jac):
        f = [-t for t in target]
        Jm = [[arb(0)] * len(free) for _ in range(M)] if want_jac else None
        for i in range(N):
            P = [arb(float(X0[i, k])) + offsets.get(4 * i + k, 0) for k in range(3)]
            w = arb(float(W0[i])) + offsets.get(4 * i + 3, 0)
            pw = [[arb(1)] for _ in range(3)]
            for k in range(3):
                for _ in range(n):
                    pw[k].append(pw[k][-1] * P[k])
            for m, e in enumerate(exps):
                val = pw[0][e[0]] * pw[1][e[1]] * pw[2][e[2]]
                f[m] += w * val
                if want_jac:
                    if 4 * i + 3 in col:
                        Jm[m][col[4 * i + 3]] = val
                    for k in range(3):
                        if 4 * i + k in col and e[k]:
                            d = e[k] * pw[k][e[k] - 1]
                            for j in range(3):
                                if j != k:
                                    d = d * pw[j][e[j]]
                            Jm[m][col[4 * i + k]] = w * d
        return f, Jm

    f0, _ = residual_and_jac({}, False)
    Y = arb_mat([[arb(float(v)) for v in row] for row in Yf])
    step = Y * arb_mat(M, 1, f0)
    s_mid = np.array([abs(float(step[i, 0].mid())) for i in range(len(free))])
    radius = np.maximum(s_mid * 8, 1e-15)
    ok = False
    worst = INF
    for attempt in range(6):
        box = {c: arb(0, float(radius[k])) for k, c in enumerate(free)}
        f, Jb = residual_and_jac(box, True)
        Jm = arb_mat(Jb)
        eye = arb_mat(len(free), len(free), [1 if i == j else 0 for i in range(len(free)) for j in range(len(free))])
        K = -step + (eye - Y * Jm) * arb_mat(len(free), 1, [box[c] for c in free])
        ok = True
        worst = 0.0
        ext = np.zeros(len(free))
        for k in range(len(free)):
            lo, hi = float(K[k, 0].lower()), float(K[k, 0].upper())
            ext[k] = max(abs(lo), abs(hi))
            worst = max(worst, ext[k] / radius[k])
            if not ext[k] < radius[k]:
                ok = False
        if ok:
            break
        radius = np.maximum(radius * 4, ext * 2)
        if radius.max() > 1e-6:
            break
    if not ok:
        return dict(proved=False, mode="volume-krawczyk", reason="the Krawczyk operator does not map the box into itself (ratio %.2g)" % worst)
    rk = np.zeros(q)
    for k, c in enumerate(free):
        rk[c] = ext[k]
    dx = float(np.sqrt(rk[0::4] ** 2 + rk[1::4] ** 2 + rk[2::4] ** 2).max())
    dw = float(rk[3::4].max())
    pos = bool(float(W0.min()) - dw > 0)
    neg = bool(float(W0.min()) + dw < 0)
    wp = "P" if pos else "N" if neg else "?"
    return dict(proved=True, mode="volume-krawczyk", dist=float(np.nextafter(max(dx, dw) * (1 + 1e-9), INF)), pos=pos, neg=neg,
                inside=True, outside=False, equations=M, unknowns=q, weights_proved=wp,
                quality_proved=wp + "I", dx=dx, dw=dw)


def _nullspace(rows, ncols=3):
    """Basis (list of Fraction vectors) of the null space of an integer matrix, by exact Gauss-Jordan elimination."""
    A = [[Fraction(int(v)) for v in r] for r in rows]
    piv, r = [], 0
    for c in range(ncols):
        pr = next((i for i in range(r, len(A)) if A[i][c] != 0), None)
        if pr is None:
            continue
        A[r], A[pr] = A[pr], A[r]
        A[r] = [v / A[r][c] for v in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        piv.append(c)
        r += 1
    out = []
    for c in range(ncols):
        if c in piv:
            continue
        v = [Fraction(0)] * ncols
        v[c] = Fraction(1)
        for i, pc in enumerate(piv):
            v[pc] = -A[i][c]
        out.append(v)
    return out


def _poly_mul(p, q):
    out = {}
    for a, x in p.items():
        for b, y in q.items():
            k = (a[0] + b[0], a[1] + b[1], a[2] + b[2])
            out[k] = out.get(k, 0) + x * y
    return out


def _transformed_monomial(g, e):
    """The polynomial (g x)_0^e0 (g x)_1^e1 (g x)_2^e2 as a dict {exponents: Fraction}."""
    res = {(0, 0, 0): Fraction(1)}
    for i in range(3):
        lin = {tuple(1 if j == k else 0 for j in range(3)): Fraction(int(g[i][k])) for k in range(3) if g[i][k]}
        for _ in range(e[i]):
            res = _poly_mul(res, lin)
    return res


def _independent_rows(vectors):
    """Indices of a maximal linearly independent subset of the rows (exact)."""
    basis, chosen = [], []
    for idx, v in enumerate(vectors):
        w = list(v)
        for pc, b in basis:
            if w[pc] != 0:
                f = w[pc]
                w = [a - f * c for a, c in zip(w, b)]
        pc = next((i for i, a in enumerate(w) if a != 0), None)
        if pc is None:
            continue
        w = [a / w[pc] for a in w]
        basis.append((pc, w))
        chosen.append(idx)
    return chosen


def _int_maps(dom, Xq, Wq):
    """Symmetry maps of the stored rule with all entries 0 or +-1 (None if some map is not of this kind)."""
    from atlas_symmetry import symmetry_maps
    maps = symmetry_maps(dict(domain=dom, nodes=[[float(c) for c in p] for p in Xq], weights=[float(w) for w in Wq]))
    out = []
    for g in maps:
        r = np.rint(g)
        if float(np.abs(g - r).max()) > 1e-9:
            return None
        out.append(r.astype(int))
    return out


def prove_symmetric(dom, n, Xq, Wq):
    """Krawczyk test of the system reduced by the symmetry group of the rule, for rules whose plain system is rank deficient.

    The rule is invariant under a finite group G of signed permutation matrices.  Its nodes form orbits; a representative of an orbit
    lies in the fixed space of its stabiliser (parameters t), all nodes of an orbit have one weight.  Every monomial equation reduces to
    the equation of its G-average (the domain is invariant); the independent averages are the equations of the reduced system, whose
    unknowns are the parameters t and the weights of the orbits.  A solution of the reduced system is an exactly symmetric exact rule;
    its distance to the stored numbers is bounded by the box radius plus the deviation of the stored nodes from their orbit images."""
    from flint import arb, arb_mat, ctx
    from scipy.linalg import qr
    ctx.prec = 200
    G = _int_maps(dom, Xq, Wq)
    if not G or len(G) < 2:
        return dict(proved=False, mode="volume-krawczyk-symmetric", reason="no usable symmetry group")
    key = lambda g: tuple(int(v) for v in g.ravel())
    if len({key(g) for g in G}) != len(G) or any(key(g @ h) not in {key(k) for k in G} for g in G for h in G):
        return dict(proved=False, mode="volume-krawczyk-symmetric", reason="symmetry maps are not a group of signed permutations")
    X0 = np.array([[float(c) for c in p] for p in Xq])
    W0 = np.array([float(w) for w in Wq])
    N = len(W0)
    seen = [-1] * N
    orbits = []
    for i in range(N):
        if seen[i] >= 0:
            continue
        mem = []
        for g in G:
            y = g @ X0[i]
            j = int(np.argmin(np.abs(X0 - y).max(axis=1)))
            if np.abs(X0[j] - y).max() > 1e-8 or abs(W0[j] - W0[i]) > 1e-8 * max(1.0, abs(W0[i])) or (seen[j] >= 0 and seen[j] != len(orbits)):
                return dict(proved=False, mode="volume-krawczyk-symmetric", reason="nodes are not a union of orbits")
            if j not in mem:
                mem.append(j)
                seen[j] = len(orbits)
        orbits.append(dict(rep=i, members=mem))
    exps = basis(n)
    # fixed space of the stabiliser of each representative
    for o in orbits:
        p = X0[o["rep"]]
        stab = [g for g in G if np.abs(g @ p - p).max() < 1e-8]
        ns = _nullspace(np.vstack([g - np.eye(3, dtype=int) for g in stab]).tolist())
        o["B"] = np.array([[float(v) for v in vec] for vec in ns]).T if ns else np.zeros((3, 0))
        o["t0"] = np.linalg.lstsq(o["B"], p, rcond=None)[0] if ns else np.zeros(0)
    # independent G-averages of the monomials
    avg = []
    for e in exps:
        tot = {}
        for g in G:
            for k, v in _transformed_monomial(g, e).items():
                tot[k] = tot.get(k, 0) + v / len(G)
        avg.append({k: v for k, v in tot.items() if v != 0})
    allm = sorted({mm for pl in avg for mm in pl})
    vecs = [[pl.get(mm, Fraction(0)) for mm in allm] for pl in avg]
    inv = [{mm: vecs[k][c] for c, mm in enumerate(allm) if vecs[k][c] != 0} for k in _independent_rows(vecs)]
    # targets: integral of each invariant
    target = []
    pi = arb.pi()
    for poly in inv:
        t = arb(0)
        for mm, cf in poly.items():
            q = moment_over_pi(dom, *mm)
            t += arb(cf.numerator) / cf.denominator * arb(q.numerator) / q.denominator * pi
        target.append(t)
    E = len(inv)
    dims = [o["B"].shape[1] for o in orbits]
    nunk = sum(dims) + len(orbits)
    if nunk < E:
        return dict(proved=False, mode="volume-krawczyk-symmetric", reason="more reduced equations (%d) than unknowns (%d)" % (E, nunk))
    offs, c0 = [], 0
    for d in dims:
        offs.append(c0)
        c0 += d
    u0 = np.concatenate([np.concatenate([o["t0"] for o in orbits]), np.array([W0[o["rep"]] for o in orbits])])
    sizes = np.array([len(o["members"]) for o in orbits])

    def evaluate(u, want_jac):
        """f (arb list) and Jacobian (arb rows) at u (list of arb)."""
        f = [-t for t in target]
        Jm = [[arb(0)] * nunk for _ in range(E)] if want_jac else None
        for oi, o in enumerate(orbits):
            d = dims[oi]
            t = u[offs[oi]:offs[oi] + d]
            P = [sum((arb(float(o["B"][k, j])) * t[j] for j in range(d)), arb(0)) for k in range(3)]
            w = u[sum(dims) + oi]
            sz = int(sizes[oi])
            pw = [[arb(1)] for _ in range(3)]
            for k in range(3):
                for _ in range(n):
                    pw[k].append(pw[k][-1] * P[k])
            for e, poly in enumerate(inv):
                val = arb(0)
                grad = [arb(0)] * 3
                for mm, cf in poly.items():
                    cc = arb(cf.numerator) / cf.denominator
                    val += cc * pw[0][mm[0]] * pw[1][mm[1]] * pw[2][mm[2]]
                    if want_jac:
                        for k in range(3):
                            if mm[k]:
                                dd = cc * mm[k] * pw[k][mm[k] - 1]
                                for j in range(3):
                                    if j != k:
                                        dd = dd * pw[j][mm[j]]
                                grad[k] = grad[k] + dd
                f[e] += sz * w * val
                if want_jac:
                    Jm[e][sum(dims) + oi] = sz * val
                    for j in range(d):
                        Jm[e][offs[oi] + j] = sz * w * sum((grad[k] * arb(float(o["B"][k, j])) for k in range(3)), arb(0))
        return f, Jm

    ub = [arb(float(v)) for v in u0]
    f0, J0b = evaluate(ub, True)
    J0 = np.array([[float(v.mid()) for v in row] for row in J0b])
    scale = np.abs(J0).max(axis=0)
    scale[scale == 0] = 1.0
    if nunk > E:
        _, _, piv = qr(J0 / scale, pivoting=True)
        free = sorted(int(i) for i in piv[:E])
    else:
        free = list(range(nunk))
    Jsf = J0[:, free]
    rs = np.abs(Jsf).max(axis=1)
    rs[rs == 0] = 1.0
    cs = np.abs(Jsf / rs[:, None]).max(axis=0)
    cs[cs == 0] = 1.0
    Jn = Jsf / rs[:, None] / cs[None, :]
    cond = np.linalg.cond(Jn)
    if cond > 1e13:
        return dict(proved=False, mode="volume-krawczyk-symmetric", reason="reduced Jacobian is numerically singular (condition %.1e)" % cond)
    Yf = (np.linalg.inv(Jn) / cs[:, None]) / rs[None, :]
    Y = arb_mat([[arb(float(v)) for v in row] for row in Yf])
    step = Y * arb_mat(E, 1, f0)
    s_mid = np.array([abs(float(step[i, 0].mid())) for i in range(len(free))])
    radius = np.maximum(s_mid * 8, 1e-15)
    ok, worst = False, INF
    for attempt in range(6):
        box = {c: arb(0, float(radius[k])) for k, c in enumerate(free)}
        uu = [ub[i] + box.get(i, 0) for i in range(nunk)]
        f, Jb = evaluate(uu, True)
        Jm = arb_mat([[Jb[r][c] for c in free] for r in range(E)])
        eye = arb_mat(len(free), len(free), [1 if i == j else 0 for i in range(len(free)) for j in range(len(free))])
        K = -step + (eye - Y * Jm) * arb_mat(len(free), 1, [box[c] for c in free])
        ok, worst = True, 0.0
        ext = np.zeros(len(free))
        for k in range(len(free)):
            lo, hi = float(K[k, 0].lower()), float(K[k, 0].upper())
            ext[k] = max(abs(lo), abs(hi))
            worst = max(worst, ext[k] / radius[k])
            if not ext[k] < radius[k]:
                ok = False
        if ok:
            break
        radius = np.maximum(radius * 4, ext * 2)
        if radius.max() > 1e-6:
            break
    if not ok:
        return dict(proved=False, mode="volume-krawczyk-symmetric", reason="the Krawczyk operator does not map the box into itself (ratio %.2g)" % worst)
    rk = np.zeros(nunk)
    for k, c in enumerate(free):
        rk[c] = ext[k]
    # distance of every stored node to the exact orbit image of the exact representative, and of every stored weight to the orbit weight
    dx = 0.0
    for oi, o in enumerate(orbits):
        d = dims[oi]
        rt = rk[offs[oi]:offs[oi] + d]
        p_rep = o["B"] @ o["t0"]
        for j in o["members"]:
            best = INF
            for g in G:
                y = g @ p_rep
                if np.abs(X0[j] - g @ X0[o["rep"]]).max() < 1e-8:
                    dev = np.linalg.norm(X0[j] - g @ p_rep)
                    best = min(best, dev + np.linalg.norm((g @ o["B"]) * 1.0, 2) * float(np.linalg.norm(rt)))
            dx = max(dx, best)
    dw = max(abs(float(W0[o["rep"]]) - W0[j]) for o in orbits for j in o["members"])
    dw = max(dw + float(rk[sum(dims) + oi]) for oi in range(len(orbits)))
    dist = float(np.nextafter((max(dx, dw) + 1e-15) * (1 + 1e-9), INF))
    pos = bool(float(W0.min()) - dw > 0)
    neg = bool(float(W0.min()) + dw < 0)
    wp = "P" if pos else "N" if neg else "?"
    return dict(proved=True, mode="volume-krawczyk-symmetric", dist=dist, pos=pos, neg=neg, inside=True, outside=False, equations=E,
                unknowns=nunk, weights_proved=wp, quality_proved=wp + "I", dx=dx, dw=dw)


def stored_residual(dom, n, X0, W0):
    """Rigorous bound of max over all monomials of degree <= n of |sum w x^a - integral| / volume for the stored doubles."""
    from flint import arb, ctx
    ctx.prec = 200
    N = len(W0)
    xs = [[arb(float(c)) for c in p] for p in X0]
    ws = [arb(float(w)) for w in W0]
    pw = [[[arb(1)] for _ in range(3)] for _ in range(N)]
    for i in range(N):
        for k in range(3):
            for _ in range(n):
                pw[i][k].append(pw[i][k][-1] * xs[i][k])
    pi = arb.pi()
    worst = 0.0
    for a, b, c in basis(n):
        tot = arb(0)
        for i in range(N):
            tot += ws[i] * pw[i][0][a] * pw[i][1][b] * pw[i][2][c]
        qv = moment_over_pi(dom, a, b, c)
        d = (tot - arb(qv.numerator) / qv.denominator * pi).abs_upper()
        worst = max(worst, float(d) / VOLUME[dom])
    return float(np.nextafter(worst * (1 + 1e-9) + 1e-300, INF))


def margin(dom, X):
    rho = np.hypot(X[:, 0], X[:, 1])
    if dom == "cylinder":
        return float(min(1.0 - rho.max(), (1.0 - np.abs(X[:, 2])).min()))
    return float(min((X[:, 2] - rho).min(), (1.0 - X[:, 2]).min()))


def check(dom, n, Xq, Wq):
    """(stored, exist) in the form of tools/verify_rigorous.py."""
    X = np.array([[float(c) for c in p] for p in Xq])
    W = np.array([float(w) for w in Wq])
    marg = margin(dom, X)
    minw = min(Wq)
    quality = ("P" if minw > 0 else "N") + ("I" if marg >= -INSIDE_TOL else "O")
    base = dict(margin_exact=marg, minw_exact=float(minw), quality_exact=quality)
    try:
        ex = prove(dom, n, Xq, Wq)
    except (ArithmeticError, ValueError, ZeroDivisionError) as e:
        ex = dict(proved=False, mode="volume-krawczyk", reason=str(e))
    if not ex.get("proved"):
        try:
            ex2 = prove_symmetric(dom, n, Xq, Wq)
        except (ArithmeticError, ValueError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            ex2 = dict(proved=False, mode="volume-krawczyk-symmetric", reason=str(e))
        if ex2.get("proved"):
            ex = ex2
    if not ex.get("proved"):
        return dict(res_bound=INF, res_ok=False, **base), ex
    res = stored_residual(dom, n, X, W)
    if marg < -INSIDE_TOL:
        ex["quality_proved"] = ex["weights_proved"] + "O"
    return dict(res_bound=res, res_ok=bool(res <= RES_TOL), **base), ex
