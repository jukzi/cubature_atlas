"""Interval proof for rules on R^d with the weight exp(-|x|^2) in the integral (domains line_gauss ... hyperspace_gauss).

The integral of x^a exp(-|x|^2) over R^d is pi^(d/2) times the rational number prod (a_i - 1)!! / 2^(a_i / 2) for even a_i
and zero if some a_i is odd.  A rule that is invariant under a group G of signed coordinate permutations is exact for the
degree n if and only if it integrates the G-averaged monomials.  Both sides are written down exactly; the unknowns are the
free coordinates and the weight of one node per orbit.  A Krawczyk test in ball arithmetic (python-flint) on a square choice
of the independent invariant equations shows that an exact invariant rule exists next to the stored numbers (the machinery
of tools/orbit_domain_proof.py).  A rule without a signed-permutation symmetry is proved with the trivial group, which needs
at least as many unknowns as moments.  The domain is the whole space, so every node is inside.
"""
import itertools
import math
from fractions import Fraction

import numpy as np

import orbit_domain_proof as odp

INF = float("inf")
RES_TOL = 1e-11
TOL = 1e-9
DIM = {"line_gauss": 1, "plane_gauss": 2, "space_gauss": 3, "hyperspace_gauss": 4}
MAX_ORBIT_GROUP = 384
odp.PRECISE_RADIUS_DIGITS = (30, 40, 50, 70, 100, 150)


def dfact(k):
    return odp.dfact(k)


def moment(e):
    """Integral of x^e exp(-|x|^2) divided by pi^(d/2) (exact rational)."""
    out = Fraction(1)
    for a in e:
        if a % 2:
            return Fraction(0)
        out *= Fraction(dfact(a - 1), 2 ** (a // 2))
    return out


def moment_scale(e):
    """Integral of |x^e| exp(-|x|^2) divided by pi^(d/2), as a float: the size against which a residual is measured."""
    return math.exp(sum(math.lgamma((a + 1) / 2) for a in e) - len(e) * math.log(math.pi) / 2)


def signed_perms(d):
    return [(p, s) for p in itertools.permutations(range(d)) for s in itertools.product((1, -1), repeat=d)]


def matrix(g, d):
    p, s = g
    m = np.zeros((d, d))
    for i in range(d):
        m[i, p[i]] = s[i]
    return m


def _rule_group_scan(X, W, d):
    """All signed coordinate permutations that carry the weighted nodes onto themselves."""
    scale = max(1.0, float(np.abs(X).max()))
    group = []
    for g in signed_perms(d):
        y = X @ matrix(g, d).T
        ok = True
        for i in range(len(X)):
            dist = np.abs(X - y[i]).max(axis=1)
            j = int(np.argmin(dist))
            if dist[j] > TOL * scale or abs(W[j] - W[i]) > TOL * max(1.0, abs(W[i])):
                ok = False
                break
        if ok:
            group.append(g)
    return group


def rule_group(X, W, d):
    """All signed coordinate permutations that carry the weighted nodes onto themselves."""
    # The linear scan is faster for tiny rules, or invalid/non-finite input.
    if len(X) < 64 or not np.isfinite(X).all() or not np.isfinite(W).all():
        return _rule_group_scan(X, W, d)
    return _rule_group_indexed(X, W, d)


def _rule_group_indexed(X, W, d):
    """All signed coordinate permutations that carry the weighted nodes onto themselves."""
    from scipy.spatial import cKDTree

    scale = max(1.0, float(np.abs(X).max()))
    limit = TOL * scale
    # Search a slightly enlarged infinity-norm ball, then perform the exact
    # original floating-point distance/weight tests. The extra radius only
    # protects the candidate lookup from boundary rounding; it is not an
    # acceptance tolerance. Retain numpy.argmin's first-index tie break.
    radius = np.nextafter(limit + 8 * np.finfo(float).eps * scale, INF)
    tree = cKDTree(X)
    group = []
    for g in signed_perms(d):
        y = X @ matrix(g, d).T
        candidates = tree.query_ball_point(y, radius, p=np.inf, eps=0, return_sorted=True)
        sizes = np.fromiter((len(ids) for ids in candidates), dtype=np.intp, count=len(X))
        if np.any(sizes == 0):
            continue
        if np.all(sizes == 1):
            # The common separated-node case admits the same final comparisons
            # in vector form, with no possible argmin ties.
            js = np.fromiter((ids[0] for ids in candidates), dtype=np.intp, count=len(X))
            dist = np.abs(X[js] - y).max(axis=1)
            if np.all(dist <= limit) and np.all(np.abs(W[js] - W) <= TOL * np.maximum(1.0, np.abs(W))):
                group.append(g)
            continue
        ok = True
        for i, ids in enumerate(candidates):
            if not ids:
                ok = False
                break
            dist = np.abs(X[ids] - y[i]).max(axis=1)
            k = int(np.argmin(dist))
            j = ids[k]
            if dist[k] > limit or abs(W[j] - W[i]) > TOL * max(1.0, abs(W[i])):
                ok = False
                break
        if ok:
            group.append(g)
    return group


def invariant_group(group, d):
    """Check exact group closure by adjoining generators, not floating-point matches.

    A numerical symmetry detector may return a set that is not closed. In that
    case the average over the set need not be invariant, so orbit multiplicities
    cannot be used to replace explicit image evaluations.
    """
    identity = (tuple(range(d)), (1,) * d)
    members = set(group)
    if len(members) != len(group) or identity not in members:
        return False

    def compose(a, b):
        p, s = a
        q, t = b
        return tuple(q[i] for i in p), tuple(s[j] * t[i] for j, i in enumerate(p))

    generated = {identity}
    generators = []
    for g in group:
        if g in generated:
            continue
        generators.append(g)
        todo = list(generated)
        for h in todo:
            for a in generators:
                k = compose(a, h)
                if k not in members:
                    return False
                if k not in generated:
                    generated.add(k)
                    todo.append(k)
    return generated == members


def equations(n, d, group):
    """Independent invariant equations: lists of (coefficient, exponent tuple)."""
    cands = []
    seen = set()
    for e0 in itertools.product(range(n + 1), repeat=d):
        if sum(e0) > n or e0 in seen:
            continue
        poly = {}
        for p, s in group:
            e = [0] * d
            sign = 1
            for i, power in enumerate(e0):
                e[p[i]] += power
                if power % 2:
                    sign *= s[i]
            seen.add(tuple(e))
            poly[tuple(e)] = poly.get(tuple(e), 0) + Fraction(sign, len(group))
        poly = {k: v for k, v in poly.items() if v}
        if poly:
            cands.append(poly)
    return [[(v, k) for k, v in cands[i].items()] for i in odp.independent_rows(cands)]


def orbits(X, W, group, d):
    """Orbits as (coordinates in the fixed-space basis, basis (d x k), weight, images, node indices) or None."""
    mats = [matrix(g, d) for g in group]
    free = np.ones(len(X), bool)
    out = []
    scale = max(1.0, float(np.abs(X).max()))
    for i in range(len(X)):
        if not free[i]:
            continue
        images, stab, used = [], [], []
        for g in mats:
            y = g @ X[i]
            dist = np.abs(X - y).max(axis=1)
            j = int(np.argmin(dist))
            if dist[j] > TOL * scale or abs(W[j] - W[i]) > TOL * max(1.0, abs(W[i])):
                return None
            if j == i:
                stab.append(g)
            if j not in used:
                if not free[j]:
                    return None
                used.append(j)
                images.append(g)
        for j in used:
            free[j] = False
        proj = sum(stab) / len(stab)
        _, _, piv = odp.qr(proj, pivoting=True)
        k = int(round(np.trace(proj)))
        basis = proj[:, sorted(piv[:k])]
        coef = np.linalg.lstsq(basis, X[i], rcond=None)[0]
        out.append((coef, basis, W[i], images, used))
    return out


def inclusion(evaluate, slots, eqs):
    """tools/orbit_domain_proof.inclusion, but the columns of the Jacobian are scaled before the free columns are chosen:
    the weights of the high-degree rules differ by many orders of magnitude, which makes the unscaled rows nearly dependent."""
    from flint import arb, ctx
    if not eqs:
        return [], np.zeros(0), None
    everything = list(range(len(slots)))
    _, Jarb = evaluate([arb(0)] * len(slots), everything, True)
    J = np.array([[float(v.mid()) for v in row] for row in Jarb])
    free = odp.select(J, len(eqs))
    T = odp.preconditioner(J[:, free])
    bound = None if T is None else odp.krawczyk(lambda d, j: evaluate(d, free, j), J[:, free], T)
    if bound is not None:
        return free, bound, None
    old = ctx.prec
    ctx.prec = max(old, 400)
    try:
        _, Jarb = evaluate([arb(0)] * len(slots), everything, True)
        norms = [sum((row[c] * row[c] for row in Jarb), arb(0)).sqrt() for c in range(len(slots))]
        scaled = [[row[c] / norms[c] if norms[c] > 0 else row[c] for c in range(len(slots))] for row in Jarb]
        rows = odp.orthonormal_rows(scaled)
        if rows is None:
            return free, None, "singular Jacobian"
        free = odp.select(rows, len(eqs))
        bound = odp.precise_krawczyk(lambda d, j: evaluate(d, free, j), [[row[c].mid() for c in free] for row in Jarb])
    finally:
        ctx.prec = old
    return free, bound, None if bound is not None else "the Krawczyk test fails"


def prove_group(n, d, X, W, group, *, representative=True):
    from flint import arb, ctx
    ctx.prec = max(ctx.prec, 200 + 10 * n)         # the weights of the high-degree rules are tiny: the system is badly conditioned
    orbs = orbits(X, W, group, d)
    if orbs is None:
        return None, "not invariant"
    eqs = equations(n, d, group)
    slots = []
    for o, (coef, basis, w, images, used) in enumerate(orbs):
        slots += [(o, i) for i in range(len(coef))]
        slots.append((o, -1))
    if len(slots) < len(eqs):
        return None, "more invariant equations (%d) than unknowns (%d)" % (len(eqs), len(slots))
    # basis: products of the orthonormal Hermite polynomials p_k (weight exp(-x^2)); p_0 = pi^(-1/4), so the integral of
    # the product of the p_k with all k = 0 is pi^(d/4) and that of every other product is zero (in exact arithmetic)

    def constants():
        """Targets and square roots at the current precision (the fallback of the inclusion test raises it)."""
        pi_d = arb.pi() ** (arb(d) / 4)
        target = []
        for eq in eqs:
            t = arb(0)
            for c, e in eq:
                if not any(e):
                    t += arb(c.numerator) / c.denominator * pi_d
            target.append(t)
        root = [arb(0)] + [arb(k).sqrt() for k in range(1, n + 2)]
        return target, root, arb.pi() ** (arb(-1) / 4)

    bases = [[[arb(float(b[a, i])) for i in range(b.shape[1])] for a in range(d)] for _, b, _, _, _ in orbs]
    # For a closed signed-permutation group, the averaged monomials in eqs
    # are invariant. The corresponding averaged Hermite products are likewise
    # invariant because h_k(-x)=(-1)^k h_k(x). Thus P(gx)=P(x) as polynomial
    # identities, also after differentiating w.r.t. representative coordinates.
    # This holds throughout the interval box, not just at its centre.
    # If numerical group detection gives a non-group, keep the old image sum.
    collapse = representative and invariant_group(group, d)
    mats = []
    multiplicities = []
    for o in orbs:
        if collapse:
            mats.append([[(a, 1) for a in range(d)]])
            multiplicities.append(len(o[3]))
            continue
        multiplicities.append(1)
        rows = []
        for g in o[3]:
            rows.append([(int(np.flatnonzero(g[a])[0]), int(g[a][np.flatnonzero(g[a])[0]])) for a in range(d)])
        mats.append(rows)

    def evaluate(offsets, free, want_jac):
        col = {slots[c]: k for k, c in enumerate(free)}
        target, root, quarter = constants()
        f = [-t for t in target]
        jac = [[arb(0)] * len(free) for _ in eqs] if want_jac else None
        for o, (coef, basis, w, images, used) in enumerate(orbs):
            c = [arb(float(v)) for v in coef]
            for i in range(len(c)):
                if (o, i) in col:
                    c[i] = c[i] + offsets[col[(o, i)]]
            weight = arb(float(w))
            if (o, -1) in col:
                weight = weight + offsets[col[(o, -1)]]
            x = [sum((bases[o][a][i] * c[i] for i in range(len(c))), arb(0)) for a in range(d)]
            for perm in mats[o]:
                y = [x[j] if s > 0 else -x[j] for j, s in perm]
                pw = []
                for a in range(d):
                    h = [quarter, y[a] * root[2] * quarter]
                    for k in range(1, n):
                        h.append(y[a] * root[2] / root[k + 1] * h[k] - root[k] / root[k + 1] * h[k - 1])
                    pw.append(h[:n + 1])
                for q, eq in enumerate(eqs):
                    val = arb(0)
                    grad = [arb(0)] * d
                    for coeff, e in eq:
                        cf = arb(coeff.numerator) / coeff.denominator
                        term = cf
                        for a in range(d):
                            term = term * pw[a][e[a]]
                        val += term
                        if want_jac:
                            for a in range(d):
                                if e[a]:
                                    g = cf * root[2] * root[e[a]]
                                    for b in range(d):
                                        g *= pw[b][e[b] - (a == b)]
                                    grad[a] = grad[a] + g
                    if collapse:
                        val *= multiplicities[o]
                    f[q] += weight * val
                    if want_jac:
                        if (o, -1) in col:
                            jac[q][col[(o, -1)]] += val
                        for i in range(len(c)):
                            if (o, i) in col:
                                dd = arb(0)
                                for a, (j, s) in enumerate(perm):
                                    dd += grad[a] * bases[o][j][i] * s
                                if collapse:
                                    dd *= multiplicities[o]
                                jac[q][col[(o, i)]] += weight * dd
        return f, jac

    free, bound, why = inclusion(evaluate, slots, eqs)
    if why:
        return None, why
    delta = {slots[c]: bound[k] for k, c in enumerate(free)}
    dx, dw = 0.0, 0.0
    positive, negative = True, False
    for o, (coef, basis, w, images, used) in enumerate(orbs):
        x = basis @ coef
        move = sum(np.linalg.norm(basis[:, i]) * delta.get((o, i), 0.0) for i in range(len(coef)))
        for g, j in zip(images, used):
            dx = max(dx, float(np.linalg.norm(g @ x - X[j])) * (1 + 1e-12) + move + 1e-16)
        weight_move = delta.get((o, -1), 0.0)
        dw = max(dw, max(abs(float(W[j]) - float(w)) for j in used) + weight_move)
        positive &= bool(float(w) - weight_move > 0)
        negative |= bool(float(w) + weight_move < 0)
    wp = "P" if positive else "N" if negative else "?"
    if wp == "?":
        return None, "the sign of a weight is not certified"
    return dict(dist=float(np.nextafter(max(dx, dw) * (1 + 1e-9), INF)), equations=len(eqs), unknowns=len(free),
                group=len(group), pos=positive, neg=negative, weights_proved=wp, quality_proved=wp + "I"), None


def stored_residual(n, d, Xq, Wq):
    """Bound of max |sum w x^a - integral| / (integral of |x^a| times the volume) over all monomials, in ball arithmetic."""
    from flint import arb, ctx
    ctx.prec = 200

    def exact(v):
        q = Fraction(v)
        return arb(q.numerator) / q.denominator

    pw = []
    for p in Xq:
        row = []
        for c in p:
            v = [arb(1)]
            c = exact(c)
            for _ in range(n):
                v.append(v[-1] * c)
            row.append(v)
        pw.append(row)
    ws = [exact(w) for w in Wq]
    pi = arb.pi()
    pi_d = pi ** (arb(d) / 2)
    worst = 0.0
    for e in itertools.product(range(n + 1), repeat=d):
        if sum(e) > n:
            continue
        tot = arb(0)
        for i in range(len(ws)):
            t = ws[i]
            for a in range(d):
                t = t * pw[i][a][e[a]]
            tot += t
        m = moment(e)
        diff = tot - arb(m.numerator) / m.denominator * pi_d
        worst = max(worst, float(diff.abs_upper()) / (math.pi ** d * moment_scale(e)))
    return float(np.nextafter(worst * (1 + 1e-9) + 1e-300, INF))


_NO_SIGN_ORBIT_WITNESS = object()


def check(dom, n, Xq, Wq, sign_orbit_witness=_NO_SIGN_ORBIT_WITNESS):
    """(stored, exist) in the form of tools/verify_rigorous.py."""
    from flint import ctx
    d = DIM[dom]
    ctx.prec = 200
    X = np.array([[float(v) for v in p] for p in Xq])
    W = np.array([float(v) for v in Wq])
    minw = float(W.min())
    quality = ("P" if minw > 0 else "N") + "I"
    base = dict(margin_exact=1.0, minw_exact=minw, quality_exact=quality)
    mode = "gauss-weight-orbit-group"
    res = stored_residual(n, d, Xq, Wq)
    if not res <= RES_TOL:
        return (dict(res_bound=res, res_ok=False, **base),
                dict(proved=False, mode=mode, reason="the stored numbers fail"))
    if sign_orbit_witness is not _NO_SIGN_ORBIT_WITNESS:
        from gaussian_sign_orbit_proof import MODE, prove
        proof, why = prove(n, d, Xq, Wq, sign_orbit_witness)
        if proof is not None:
            return dict(res_bound=res, res_ok=True, **base), proof
        return (dict(res_bound=res, res_ok=True, **base),
                dict(proved=False, mode=MODE, reason=why))
    # Complete interpolatory sets have a square linear moment system with
    # fixed nodes. Certify the weight correction before forming a much wider
    # nonlinear Jacobian. Every unsuccessful enclosure retains the old path.
    if len(Wq) == math.comb(n+d,d) and min(Wq)>0:
        from gaussian_interpolatory_proof import prove_interpolatory
        try:
            proof = prove_interpolatory(n,d,Xq,Wq)
        except (ArithmeticError,ValueError,MemoryError):
            proof = None
        if proof is not None:
            return dict(res_bound=res,res_ok=True,**base),proof
    reason = "no symmetry group fits"
    groups = []
    found = rule_group(X, W, d)
    if len(found) > 1:
        groups.append(found)
    groups.append([(tuple(range(d)), (1,) * d)])
    for group in groups:
        proof, why = prove_group(n, d, X, W, group)
        if proof:
            return (dict(res_bound=res, res_ok=True, **base),
                    dict(proved=True, mode=mode, inside=True, outside=False, **proof))
        reason = why
    return (dict(res_bound=res, res_ok=True, **base), dict(proved=False, mode=mode, reason=reason))
