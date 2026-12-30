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
LARGE_SYSTEM = 1500  # number of moment equations above which only the orbit system is tried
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


def fixed_node_weights(dom, n, Xq, precision=128):
    """Enclose the unique exact interpolatory weights of rational nodes.

    All complete monomial moments are included. Arb's certified linear solve
    establishes nonsingularity and encloses the solution of the exact matrix.
    """
    from flint import arb, arb_mat, fmpq, ctx
    from add_interpolation import memory_budget
    exps = basis(n)
    M = len(exps)
    if len(Xq) != M or len(set(map(tuple, Xq))) != M:
        return None
    budget = memory_budget()
    required = 8 * M*M * (128 + 4*((precision+7)//8))
    if budget is not None and required > budget:
        return None

    def ball(x):
        q = Fraction(x)
        return arb(fmpq(q.numerator, q.denominator))

    with ctx.workprec(precision):
        powers = [[[ball(x)**k for k in range(n+1)] for x in p] for p in Xq]
        A = arb_mat([[v[0][a]*v[1][b]*v[2][c] for v in powers] for a,b,c in exps])
        pi = arb.pi()
        rhs = arb_mat([[ball(moment_over_pi(dom,*e))*pi] for e in exps])
        try:
            w = A.solve(rhs)
        except (ValueError, ZeroDivisionError):
            return None
        if not all(w[i,0].is_finite() for i in range(M)):
            return None
        return [w[i,0] for i in range(M)]


def prove_fixed_nodes(dom, n, Xq, Wq):
    """Existence with exactly fixed nodes, when the rule is interpolatory."""
    from flint import arb, fmpq, ctx
    M = len(basis(n))
    if len(Wq) != M or len(Xq) != M:
        return dict(proved=False, mode="volume-fixed-node-arb", reason="not a square interpolation system")
    for precision in (128, 256, 512):
        weights = fixed_node_weights(dom, n, Xq, precision)
        if weights is None:
            continue
        with ctx.workprec(precision):
            differences = []
            for w, v in zip(weights, Wq):
                q = Fraction(v)
                z = abs(w - arb(fmpq(q.numerator,q.denominator))).upper().fmpq()
                differences.append(Fraction(int(z.p),int(z.q)))
            dist = max(differences)
            if dist > Fraction(1,10**12):
                continue
            pos = all(w > 0 for w in weights)
            neg = any(w < 0 for w in weights)
            if not pos and not neg:
                continue
            wp = "P" if pos else "N"
            return dict(proved=True, mode="volume-fixed-node-arb",
                        dist=float(np.nextafter(float(dist),INF)), pos=pos, neg=neg,
                        inside=True, outside=False, equations=M, unknowns=M,
                        weights_proved=wp, quality_proved=wp+"I", dx=0.0,
                        dw=float(np.nextafter(float(dist),INF)))
    return dict(proved=False, mode="volume-fixed-node-arb",
                reason="no certified weight solution within 1e-12 of stored values")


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


def _rotation_order(X, W, limit):
    """Largest k such that the rotation by 2 pi / k about the z axis maps the stored rule onto itself (1 if none does)."""
    for k in range(limit, 1, -1):
        c, s = math.cos(2 * math.pi / k), math.sin(2 * math.pi / k)
        if _preserves(X, W, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])):
            return k
    return 1


def _preserves(X, W, g):
    Y = X @ g.T
    for y, w in zip(Y, W):
        d = np.abs(X - y).max(axis=1)
        j = int(np.argmin(d))
        if d[j] > 1e-10 or abs(W[j] - w) > 1e-10 * abs(w):
            return False
    return True


def _jacobi_table(count, beta, s, u, ds, du):
    """u^n P_n^(0,beta)(s / u) for n < count with the derivatives by the two variables behind s and u.

    s, u are ball numbers, ds and du the pairs of their derivatives; the homogenised three-term recurrence is used."""
    zero = s * 0
    out = [(zero + 1, zero, zero)]
    if count > 1:
        h = (s - u) * (beta + 2) / 2 + u
        out.append((h, (ds[0] - du[0]) * (beta + 2) / 2 + du[0], (ds[1] - du[1]) * (beta + 2) / 2 + du[1]))
    for n in range(2, count):
        c = 2 * n + beta
        c1 = 2 * n * (n + beta) * (c - 2)
        c2, c3, c4 = (c - 1) * c * (c - 2), -(c - 1) * beta * beta, 2 * (n - 1) * (n + beta - 1) * c
        p, q = out[n - 1], out[n - 2]
        a = s * c2 + u * c3
        b = u * u * c4
        val = (a * p[0] - b * q[0]) / c1
        der = []
        for i in (0, 1):
            da = ds[i] * c2 + du[i] * c3
            db = u * du[i] * (2 * c4)
            der.append((da * p[0] + a * p[1 + i] - db * q[0] - b * q[1 + i]) / c1)
        out.append((val, der[0], der[1]))
    return out


def prove_axial(dom, n, Xq, Wq):
    """Krawczyk test in the orbit parameters of a rule that is invariant under rotations about the z axis.

    The stored rule is invariant (to rounding) under the rotations by 2 pi / k and possibly under y -> -y and z -> -z.  An orbit is
    given by the distance r from the axis, the height z, the angle t and the weight w; a parameter fixed by a mirror stays fixed.  A
    rule of this form integrates all polynomials of degree <= n exactly if it integrates the invariant functions
    r^m H_j J_c cos(m t) and, without the mirror y -> -y, r^m H_j J_c sin(m t), m a multiple of k and m + 2j + c <= n, where H_j and J_c are
    Jacobi polynomials that make these functions orthogonal on the domain (cylinder: H_j = P_j^(0,m)(2 r^2 - 1), J_c = P_c(z); cone:
    H_j = z^(2j) P_j^(0,m)(2 r^2 / z^2 - 1), J_c = P_c^(0,2m+4j+2)(2 z - 1)).  All integrals but that of the constant vanish.  These equations
    are solved in ball arithmetic with exact angles 2 pi i / k.  Equal weights are fixed to volume / number of nodes."""
    from flint import arb, arb_mat, ctx
    from scipy.linalg import qr
    ctx.prec = 200
    mode = "volume-krawczyk-axial"
    X0 = np.array([[float(c) for c in p] for p in Xq])
    W0 = np.array([float(w) for w in Wq])
    N = len(W0)
    off = np.hypot(X0[:, 0], X0[:, 1]) > 1e-9
    k = _rotation_order(X0, W0, int(off.sum())) if off.any() else n + 1
    mirror = _preserves(X0, W0, np.diag([1.0, -1.0, 1.0]))
    zsym = dom == "cylinder" and _preserves(X0, W0, np.diag([1.0, 1.0, -1.0]))
    equal = bool(np.ptp(W0) <= 1e-15 * np.abs(W0).max())
    seen = np.zeros(N, bool)
    orbits = []
    for i in range(N):
        if seen[i]:
            continue
        x, y, z = X0[i]
        r = math.hypot(x, y)
        t = math.atan2(y, x) if r > 1e-9 else 0.0
        fix_r = r <= 1e-9
        fix_z = zsym and abs(z) <= 1e-10
        fix_t = fix_r or (mirror and abs(math.sin(k * t)) <= 1e-9)
        if fix_t and not fix_r:
            t = round(t * k / math.pi)                      # integer: the angle is exactly t pi / k
        angles = [(t, 1)] if fix_r or not mirror or fix_t else [(t, 1), (t, -1)]
        images = []                                         # (sign of the angle, rotation, sign of z)
        for _, sg in angles:
            for j in range(1 if fix_r else k):
                for sz in ([1, -1] if zsym and not fix_z else [1]):
                    images.append((sg, j, sz))
        t0 = t * math.pi / k if fix_t and not fix_r else t
        members = []
        for sg, j, sz in images:
            q = sg * t0 + 2 * math.pi * j / k
            p = np.array([r * math.cos(q), r * math.sin(q), sz * z])
            d = np.abs(X0 - p).max(axis=1)
            d[seen] = INF
            m = int(np.argmin(d))
            if d[m] > 1e-8 or abs(W0[m] - W0[i]) > 1e-8 * abs(W0[i]):
                return dict(proved=False, mode=mode, reason="nodes are not a union of orbits")
            seen[m] = True
            members.append(((sg, j, sz), m))
        orbits.append(dict(r=0.0 if fix_r else r, z=0.0 if fix_z else float(z), t=t, w=float(W0[i]), members=members,
                           free=[name for name, fixed in (("r", fix_r), ("z", fix_z), ("t", fix_t), ("w", equal)) if not fixed],
                           fix_t=fix_t and not fix_r))
    eqs = []
    for m in range(0, n + 1, k):
        for j in range((n - m) // 2 + 1):
            for c in range(0, n - m - 2 * j + 1, 2 if zsym else 1):
                for sine in ([False] if m == 0 or mirror else [False, True]):
                    eqs.append((m, j, c, sine))
    # For equal weights, the constant moment is exactly volume: each of the
    # N distinct orbit members has weight volume/N. Its Jacobian row is zero.
    # Keep every nonconstant equation; the normalization is an algebraic identity.
    if equal and len(eqs) > 1:
        eqs.remove((0, 0, 0, False))
    E = len(eqs)
    pi = arb.pi()
    cols = [(oi, name) for oi, o in enumerate(orbits) for name in o["free"]]
    nunk = len(cols)
    if nunk < E:
        return dict(proved=False, mode=mode, reason="more reduced equations (%d) than unknowns (%d)" % (E, nunk))
    col = {key: i for i, key in enumerate(cols)}
    volume = (2 if dom == "cylinder" else arb(1) / 3) * pi

    target = [volume if m == 0 and j == 0 and c == 0 else arb(0) for m, j, c, sine in eqs]

    def evaluate(box):
        """Residual and Jacobian of the equations; box maps a column to the offset of its unknown."""
        f = [-t for t in target]
        Jm = [[arb(0)] * nunk for _ in range(E)]
        for oi, o in enumerate(orbits):
            def value(name, stored):
                return stored + box.get(col.get((oi, name)), 0)
            r = value("r", arb(o["r"]))
            z = value("z", arb(o["z"]))
            t = pi * int(o["t"]) / k if o["fix_t"] else value("t", arb(o["t"]))
            w = volume / N if equal else value("w", arb(o["w"]))
            # sum of cos(m angle) (or sin) over the angles of the orbit, and its derivative by t; z -> -z only doubles even c
            angles = sorted({(sg, j) for (sg, j, sz), _ in o["members"]})
            zmult = 2 if len(o["members"]) == 2 * len(angles) else 1
            zero, one = arb(0), arb(1)
            rp = [one]
            for _ in range(n + 1):
                rp.append(rp[-1] * r)
            radial, height = {}, {}
            trig = {}
            for e, (m, j, c, sine) in enumerate(eqs):
                if (m, sine) not in trig:
                    total, deriv = arb(0), arb(0)
                    for sg, i in angles:
                        q = sg * t + 2 * pi * i / k
                        total += (m * q).sin() if sine else (m * q).cos()
                        deriv += sg * m * ((m * q).cos() if sine else -(m * q).sin())
                    trig[m, sine] = (total * zmult, deriv * zmult)
                total, deriv = trig[m, sine]
                if m not in radial:
                    count = (n - m) // 2 + 1
                    if dom == "cone":
                        radial[m] = _jacobi_table(count, m, 2 * r * r - z * z, z * z, (4 * r, -2 * z), (zero, 2 * z))
                    else:
                        radial[m] = _jacobi_table(count, m, 2 * r * r - 1, one, (4 * r, zero), (zero, zero))
                key = (m, j) if dom == "cone" else 0
                if key not in height:
                    if dom == "cone":
                        height[key] = _jacobi_table(n - m - 2 * j + 1, 2 * m + 4 * j + 2, 2 * z - 1, one, (zero, 2 * one), (zero, zero))
                    else:
                        height[key] = _jacobi_table(n + 1, 0, z, one, (zero, one), (zero, zero))
                h, hr, hz = radial[m][j]
                g, _, gz = height[key][c]
                val = rp[m] * h * g
                dr = rp[m] * hr * g + (m * rp[m - 1] * h * g if m else zero)
                dz = rp[m] * (hz * g + h * gz)
                f[e] += w * val * total
                if (oi, "w") in col:
                    Jm[e][col[oi, "w"]] = val * total
                if (oi, "r") in col:
                    Jm[e][col[oi, "r"]] = w * dr * total
                if (oi, "z") in col:
                    Jm[e][col[oi, "z"]] = w * dz * total
                if (oi, "t") in col:
                    Jm[e][col[oi, "t"]] = w * val * deriv
        return f, Jm

    f0, J0b = evaluate({})
    J0 = np.array([[float(v.mid()) for v in row] for row in J0b])
    rows = np.abs(J0).max(axis=1)
    rows[rows == 0] = 1.0
    scale = np.abs(J0 / rows[:, None]).max(axis=0)
    scale[scale == 0] = 1.0
    if nunk > E:
        _, _, piv = qr(J0 / rows[:, None] / scale, pivoting=True)
        free = sorted(int(i) for i in piv[:E])
    else:
        free = list(range(nunk))
    try:
        eye = arb_mat(E, E, [1 if i == j else 0 for i in range(E) for j in range(E)])
        # approximate inverse of the midpoint Jacobian (200 bit), then exact numbers as preconditioner
        Y = arb_mat([[J0b[r][c].mid() for c in free] for r in range(E)]).solve(eye, algorithm="approx")
    except ZeroDivisionError:
        return dict(proved=False, mode=mode, reason="reduced Jacobian is singular")
    center = {c: arb(0) for c in free}

    def krawczyk(f, floor):
        step = Y * arb_mat(E, 1, f)
        s_mid = np.array([abs(float(step[i, 0].mid())) for i in range(E)])
        # A non-finite centre step cannot define a finite Krawczyk box.
        # Fail closed (the caller may still try its existing Newton retry).
        if not np.isfinite(s_mid).all() or s_mid.max() > np.finfo(float).max / 8:
            return False, INF, None
        radius = np.maximum(s_mid * 8, floor)
        ok, worst, ext = False, INF, None
        for _ in range(6):
            if not np.isfinite(radius).all():
                return False, INF, None
            box = {c: arb(0, float(radius[i])) for i, c in enumerate(free)}
            _, Jb = evaluate({c: center[c] + box[c] for c in free})
            Jm = arb_mat([[Jb[r][c] for c in free] for r in range(E)])
            K = -step + (eye - Y * Jm) * arb_mat(E, 1, [box[c] for c in free])
            ext = np.array([max(abs(float(K[i, 0].lower())), abs(float(K[i, 0].upper()))) for i in range(E)])
            # Non-finite enclosures cannot satisfy strict containment; avoid
            # evaluating an undefined diagnostic ratio such as inf / inf.
            if not np.isfinite(ext).all():
                return False, INF, None
            worst = float((ext / radius).max())
            ok = bool((ext < radius).all())
            if ok:
                break
            radius = np.maximum(radius * 4, ext * 2)
            if not radius.max() <= 1e-6:
                break
        return ok, worst, ext

    ok, worst, ext = krawczyk(f0, 1e-15)
    if not ok:
        # At high degree the recurrences in ball arithmetic widen a box of radius 1e-15 too much.  Move the centre to the solution by
        # Newton steps in ball arithmetic first; the box around it can then be very small.
        f = f0
        for _ in range(3):
            step = Y * arb_mat(E, 1, f)
            for i, c in enumerate(free):
                center[c] = (center[c] - step[i, 0].mid()).mid()
            f = evaluate(center)[0]
        ok, worst, ext = krawczyk(f, 1e-30)
    if not ok:
        return dict(proved=False, mode=mode, reason="the Krawczyk operator does not map the box into itself (ratio %.2g)" % worst)
    rk = np.zeros(nunk)
    for i, c in enumerate(free):
        rk[c] = ext[i] + abs(float(center[c]))
    dx, dw = 0.0, 0.0
    vol = float(volume.mid())
    for oi, o in enumerate(orbits):
        rad = {name: float(rk[col[oi, name]]) for name in o["free"]}
        t0 = o["t"] * math.pi / k if o["fix_t"] else o["t"]
        w = vol / N if equal else o["w"]
        for (sg, j, sz), m in o["members"]:
            q = sg * t0 + 2 * math.pi * j / k
            p = np.array([o["r"] * math.cos(q), o["r"] * math.sin(q), sz * o["z"]])
            move = rad.get("r", 0.0) + rad.get("z", 0.0) + o["r"] * rad.get("t", 0.0)
            dx = max(dx, float(np.linalg.norm(X0[m] - p)) + move)
            dw = max(dw, abs(float(W0[m]) - w) + rad.get("w", 0.0))
    dist = float(np.nextafter((max(dx, dw) + 1e-14) * (1 + 1e-9), INF))
    if dist > 1e-9:
        return dict(proved=False, mode=mode, reason="the exact rule found is too far from the stored numbers (%.1e)" % dist)
    pos = bool(float(W0.min()) - dw - 1e-14 > 0)
    neg = bool(float(W0.min()) + dw + 1e-14 < 0)
    wp = "P" if pos else "N" if neg else "?"
    return dict(proved=True, mode=mode, dist=dist, pos=pos, neg=neg, inside=True, outside=False, equations=E,
                unknowns=nunk, rotation_order=k, weights_proved=wp, quality_proved=wp + "I", dx=dx, dw=dw)


def stored_residual(dom, n, X0, W0):
    """Rigorous bound of max over all monomials of degree <= n of |sum w x^a - integral| / volume for the exact stored values."""
    from flint import arb, fmpq, ctx
    ctx.prec = 200
    N = len(W0)

    def ball(x):
        q = Fraction(x)
        return arb(fmpq(q.numerator,q.denominator))

    xs = [[ball(c) for c in p] for p in X0]
    ws = [ball(w) for w in W0]
    pw = [[[arb(1)] for _ in range(3)] for _ in range(N)]
    for i in range(N):
        for k in range(3):
            for _ in range(n):
                pw[i][k].append(pw[i][k][-1] * xs[i][k])
    pi = arb.pi()
    v = moment_over_pi(dom,0,0,0)
    vol = pi*v.numerator/v.denominator
    worst = 0.0
    for a, b, c in basis(n):
        tot = arb(0)
        for i in range(N):
            tot += ws[i] * pw[i][0][a] * pw[i][1][b] * pw[i][2][c]
        qv = moment_over_pi(dom, a, b, c)
        d = (tot - arb(qv.numerator) / qv.denominator * pi).abs_upper()
        worst = max(worst, float((d/vol).upper()))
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
    # equal weights: the orbit system keeps them exactly equal, so it is tried first
    provers = [(prove, "volume-krawczyk"), (prove_symmetric, "volume-krawczyk-symmetric"), (prove_axial, "volume-krawczyk-axial")]
    if len(set(Wq)) == 1 and len(Wq) > 1:
        provers.insert(0, provers.pop())
    if len(basis(n)) > LARGE_SYSTEM:
        # the ball arithmetic of the full system would run for hours at this size; only the orbit system is practical
        provers = [(prove_axial, "volume-krawczyk-axial")]
    if len(Wq) == len(basis(n)) and len(set(Wq)) > 1:
        provers.insert(0,(prove_fixed_nodes,"volume-fixed-node-arb"))
    failed = None
    for function, mode in provers:
        try:
            ex = function(dom, n, Xq, Wq)
        except (ArithmeticError, ValueError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            ex = dict(proved=False, mode=mode, reason=str(e))
        if ex.get("proved"):
            break
        failed = failed or ex
    else:
        ex = failed
    if not ex.get("proved"):
        return dict(res_bound=INF, res_ok=False, **base), ex
    res = stored_residual(dom, n, Xq, Wq)
    if marg < -INSIDE_TOL:
        ex["quality_proved"] = ex["weights_proved"] + "O"
    return dict(res_bound=res, res_ok=bool(res <= RES_TOL), **base), ex
