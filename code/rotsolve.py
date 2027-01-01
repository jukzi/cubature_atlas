"""Rules with rotational symmetry C_k for the solids of revolution: cylinder, cone, shell (inner radius 1/2), torus (R=2, a=1).

A rule is a union of orbits under rotations by 2 pi/k about the z axis, optionally with the vertical mirrors (--mirrors) and
z -> -z.  Unknowns are the orbit parameters, the equations are the invariant polynomials of degree <= n, orthonormalised with
exact moments (dependencies, e.g. on the torus surface, are removed).  Levenberg-Marquardt, one deterministic start per orbit structure.
Weights are positive (w = t^2) or all equal (--equal). Nodes are inside the domain by the parametrisation.

    python rotsolve.py cylinder 5 9 --out results            # best PI rules of degree 5..9
    python rotsolve.py cone 7 --equal --out results          # equal weights
"""
import argparse, itertools, json, math, os, time
import numpy as np
from flint import arb, fmpq, ctx

INNER = fmpq(1, 2)
R_TORUS = 2
VOL = {"cylinder": 2 * math.pi, "cone": math.pi / 3, "shell": 4 * math.pi / 3 * (1 - 0.5 ** 3), "torus": 8 * math.pi ** 2}
CODE = {"cylinder": "Y3", "cone": "K3", "shell": "H3", "torus": "Q3"}
ZMIRROR = {"cylinder": True, "cone": False, "shell": True, "torus": True}
_MOM = {}


def _double_factorial(n):
    return math.prod(range(n, 0, -2))


def moment(dom, j, c):
    """Mean of r^(2j) z^c over the domain (r the distance from the axis)."""
    key = (dom, j, c)
    if key not in _MOM:
        if dom != "cone" and c % 2:
            v = fmpq(0)
        elif dom == "cylinder":
            v = fmpq(1, (j + 1) * (c + 1))
        elif dom == "cone":
            v = fmpq(3, (j + 1) * (c + 2 * j + 3))
        elif dom == "shell":
            p = 2 * j + c + 3
            beta = fmpq(math.factorial(j))
            for k in range(j + 1):
                beta /= fmpq(c + 1 + 2 * k, 2)
            v = (1 - INNER ** p) / (1 - INNER ** 3) * 3 / p * beta / 2
        else:   # torus surface: density (R + cos t), exact as a trigonometric sum
            e = 2 * j + 1
            tot = fmpq(0)
            for i in range(0, e + 1, 2):
                tot += fmpq(math.comb(e, i) * R_TORUS ** (e - i) * _double_factorial(i - 1) * _double_factorial(c - 1), _double_factorial(i + c))
            v = tot / R_TORUS
        _MOM[key] = v
    return _MOM[key]


_BASIS = {}


def block(dom, n, m, zeven):
    """Orthonormal polynomials in (r^2, z) times r^m: exponent list and coefficient matrix (rows = basis functions).

    The mean of (r^m cos(m t))^2 is half of r^(2m), for m = 0 it is the mean itself."""
    key = (dom, n, m, zeven)
    if key not in _BASIS:
        ex = [(j, c) for d in range(n - m + 1) for j in range(d // 2 + 1) for c in [d - 2 * j] if not (zeven and c % 2)]
        # Search basis only: use high-precision midpoint arithmetic, not
        # interval enclosures. Exact moments are retained as rational numbers.
        # Midpoints prevent dependency overestimation during Gram-Schmidt.
        with ctx.workprec(300):
            half = fmpq(1) if m == 0 else fmpq(1, 2)
            G = lambda a, b: arb(half * moment(dom, m + a[0] + b[0], a[1] + b[1])).mid()
            rows, gramrows = [], []
            for i, e in enumerate(ex):
                v = [arb(0)] * len(ex)
                v[i] = arb(1)
                g = [G(e, f) for f in ex]
                for q, h in zip(rows, gramrows):
                    p = sum(a * b for a, b in zip(q, g)).mid()
                    v = [(a - p * b).mid() for a, b in zip(v, q)]
                    g = [(a - p * b).mid() for a, b in zip(g, h)]
                norm = sum(a * b for a, b in zip(v, g)).mid()
                if norm > G(e, e) * arb("1e-40"):
                    scale = (1 / norm.sqrt()).mid()
                    rows.append([(a * scale).mid() for a in v])
                    gramrows.append([(a * scale).mid() for a in g])
        _BASIS[key] = (ex, np.array([[float(a) for a in q] for q in rows]).reshape(len(rows), len(ex)))
    return _BASIS[key]


class Basis:
    def __init__(self, dom, n, k, mirrors, zs):
        self.n = n
        self.parts = []
        for m in range(0, n + 1, k):
            ex, C = block(dom, n, m, zs)
            if len(C):
                self.parts.append((m, ex, C, [0] if (mirrors or m == 0) else [0, 1]))
        self.E = sum(len(C) * len(p) for m, ex, C, p in self.parts)

    def __call__(self, r, z, th, with_derivatives):
        P = len(r)
        pw = np.ones((2 * self.n + 1, P))
        zw = np.ones((self.n + 1, P))
        for i in range(1, self.n + 1):
            pw[i] = pw[i - 1] * r
            zw[i] = zw[i - 1] * z
        out = [[], [], [], []]
        for m, ex, C, parts in self.parts:
            e = np.array([m + 2 * j for j, c in ex])
            c = np.array([c for j, c in ex])
            V = C @ (pw[e] * zw[c])
            if with_derivatives:
                Vr = C @ (e[:, None] * pw[np.maximum(e - 1, 0)] * zw[c])
                Vz = C @ (c[:, None] * pw[e] * zw[np.maximum(c - 1, 0)])
            for s in parts:
                T = np.sin(m * th) if s else np.cos(m * th)
                out[0].append(V * T)
                if with_derivatives:
                    dT = m * np.cos(m * th) if s else -m * np.sin(m * th)
                    out[1].append(Vr * T)
                    out[2].append(Vz * T)
                    out[3].append(V * dT)
        return [np.vstack(o) if o else None for o in out]


# orbit types: has radius, has height, has angle
TYPES = {"gen": (1, 1, 1), "ringA": (1, 1, 0), "ringB": (1, 1, 0), "eqgen": (1, 0, 1), "eqA": (1, 0, 0), "eqB": (1, 0, 0),
         "v0": (0, 0, 0), "vpi": (0, 0, 0), "v0B": (0, 0, 0), "vpiB": (0, 0, 0), "axis": (0, 1, 0), "origin": (0, 0, 0)}


def orbit_size(t, k, mirrors, zs):
    if t == "origin":
        return 1
    if t == "axis":
        return 2 if zs else 1
    n = k * (2 if (t in ("gen", "eqgen") and mirrors) else 1)
    return n * (2 if zs and t in ("gen", "ringA", "ringB") else 1)


class Structure:
    def __init__(self, dom, k, mirrors, zs, counts):
        self.dom, self.k, self.mirrors, self.zs, self.counts = dom, k, mirrors, zs, counts
        self.orbits = [t for t, c in counts for _ in range(c)]
        self.size = np.array([orbit_size(t, k, mirrors, zs) for t in self.orbits], float)
        self.N = int(self.size.sum())
        self.nshape = sum(sum(TYPES[t]) for t in self.orbits)
        self.ir = np.array([i for i, t in enumerate(self.orbits) if TYPES[t][0]], int)
        self.iz = np.array([i for i, t in enumerate(self.orbits) if TYPES[t][1]], int)
        self.it = np.array([i for i, t in enumerate(self.orbits) if TYPES[t][2]], int)

    def geometry(self, u):
        """(r, z, angle) of the orbit representatives and the derivatives d(r,z)/d(a,b)."""
        O, dom = len(self.orbits), self.dom
        a = np.zeros(O)
        b = np.zeros(O)
        th = np.zeros(O)
        nr, nz = len(self.ir), len(self.iz)
        a[self.ir] = u[:nr]
        b[self.iz] = u[nr:nr + nz]
        th[self.it] = u[nr + nz:self.nshape]
        for i, t in enumerate(self.orbits):
            if t in ("ringB", "eqB", "v0B", "vpiB"):
                th[i] = math.pi / self.k
        hasr = np.array([TYPES[t][0] for t in self.orbits], float)
        hasz = np.array([TYPES[t][1] for t in self.orbits], float)
        zero = np.zeros(O)
        if dom == "cylinder":
            r, z = np.sin(a) * hasr, np.sin(b) * hasz
            return r, z, th, (np.cos(a), zero, zero, np.cos(b))
        if dom == "cone":
            z = np.sin(b) ** 2 * hasz
            dz = np.sin(2 * b)
            r = np.sin(a) * z * hasr
            return r, z, th, (np.cos(a) * z, np.sin(a) * dz * hasr, zero, dz)
        if dom == "shell":
            axis = np.array([t == "axis" for t in self.orbits])
            rad = np.where(hasr + hasz > 0, 0.75 + 0.25 * np.sin(np.where(axis, b, a)), 0.0)
            drad = 0.25 * np.cos(np.where(axis, b, a))
            psi = np.where(hasz * hasr > 0, b, np.where(axis, 0.0, math.pi / 2))
            r = np.where(axis, 0.0, rad * np.sin(psi))
            z = np.where(axis, rad, np.where(hasz > 0, rad * np.cos(psi), 0.0))
            # axis: z = rad(b)
            return r, z, th, (drad * np.sin(psi), rad * np.cos(psi) * hasr * hasz, np.where(hasz * hasr > 0, drad * np.cos(psi), 0.0),
                              np.where(axis, drad, -rad * np.sin(psi)))
        # torus: tube angle in a
        v = a.copy()
        for i, t in enumerate(self.orbits):
            if t in ("vpi", "vpiB"):
                v[i] = math.pi
        r = R_TORUS + np.cos(v)
        z = np.sin(v)
        return r, z, th, (-np.sin(v), zero, np.cos(v), zero)

    def start(self):
        g = 1.2207440846057596
        alpha = np.array([1 / g, 1 / g ** 2, 1 / g ** 3])
        nr, nz, nt = len(self.ir), len(self.iz), len(self.it)
        frac = (0.5 + np.outer(np.arange(len(self.orbits)), alpha)) % 1
        strat = (np.arange(nr) + 0.5) / max(nr, 1)
        dom = self.dom
        if dom in ("cylinder", "cone"):
            a = np.arcsin(np.sqrt(strat) * 0.97)
        elif dom == "shell":
            a = np.arcsin(4 * (np.cbrt(0.125 + 0.875 * strat) - 0.75) * 0.95)
        else:
            a = math.pi * (strat if self.zs else 2 * strat)
        t = frac[self.iz, 1] * 0.96 + 0.02
        if dom == "cylinder":
            b = np.arcsin(t if self.zs else 2 * t - 1)
        elif dom == "cone":
            b = np.arcsin(np.sqrt(np.cbrt(t)))
        elif dom == "shell":
            b = np.arccos(t if self.zs else 2 * t - 1)
            b[[self.orbits[i] == "axis" for i in self.iz]] = 0.3
        else:
            b = np.zeros(nz)
        ang = frac[self.it, 2] * math.pi / self.k * (1 if self.mirrors else 2)
        return np.concatenate([a, b, ang])

    def nodes(self, u):
        r, z, th, _ = self.geometry(u)
        out, idx = [], []
        for i, t in enumerate(self.orbits):
            if t == "origin":
                pts = [(0.0, 0.0, 0.0)]
            elif t == "axis":
                pts = [(0.0, 0.0, float(z[i]))] + ([(0.0, 0.0, float(-z[i]))] if self.zs else [])
            else:
                angles = [th[i], -th[i]] if (t in ("gen", "eqgen") and self.mirrors) else [th[i]]
                zz = [z[i], -z[i]] if (self.zs and t in ("gen", "ringA", "ringB")) else [z[i]]
                pts = [(r[i] * math.cos(q + 2 * math.pi * j / self.k), r[i] * math.sin(q + 2 * math.pi * j / self.k), h)
                       for h in zz for q in angles for j in range(self.k)]
            out += [[0.0 if abs(v) < 1e-15 else float(v) for v in p] for p in pts]
            idx += [i] * len(pts)
        return out, idx


def solve(s, basis, equal, seconds, warm=None):
    """Return (u, weights per orbit (fractions of the volume), max residual) or None."""
    O = len(s.orbits)
    target = np.zeros(basis.E)
    target[0] = 1.0
    ns = s.nshape

    def weights(u):
        return np.full(O, 1.0 / s.N) if equal else u[ns:] ** 2

    def residual(u):
        r, z, th, _ = s.geometry(u)
        return basis(r, z, th, False)[0] @ (s.size * weights(u)) - target

    def jacobian(u):
        r, z, th, (ra, rb, za, zb) = s.geometry(u)
        V, Vr, Vz, Vt = basis(r, z, th, True)
        f = s.size * weights(u)
        ir, iz, it = s.ir, s.iz, s.it
        cols = [(Vr[:, ir] * ra[ir] + Vz[:, ir] * za[ir]) * f[ir], (Vr[:, iz] * rb[iz] + Vz[:, iz] * zb[iz]) * f[iz], Vt[:, it] * f[it]]
        if not equal:
            cols.append(V * (2 * s.size * u[ns:]))
        return np.hstack(cols)

    if warm is None:
        u = s.start()
        if not equal:
            u = np.concatenate([u, np.full(O, math.sqrt(1.0 / s.N))])
    else:
        u = warm
    t0 = time.time()
    f = residual(u)
    cost, lam, last = f @ f, 1e-3, []
    for it in range(4000):
        if np.abs(f).max() < 1e-14:
            break
        A = jacobian(u)
        small = A.shape[0] <= A.shape[1]
        G = A @ A.T if small else A.T @ A
        while True:
            H = G + lam * np.eye(len(G))
            d = -A.T @ np.linalg.solve(H, f) if small else -np.linalg.solve(H, A.T @ f)
            g = residual(u + d)
            c = g @ g
            if c < cost:
                u, f, cost, lam = u + d, g, c, max(lam / 4, 1e-13)
                break
            lam *= 6
            if lam > 1e8:
                return None
        last.append(cost)
        if len(last) > 150 and cost > 0.3 * last[-150] or time.time() - t0 > seconds:
            break
    if np.abs(f).max() > 2e-13:
        return None
    w = weights(u)
    if w.min() < 1e-9 / s.N:
        return None
    return u, w, float(np.abs(f).max())


def structures(dom, n, N, equal):
    """All orbit structures with exactly N nodes and enough unknowns, cheapest symmetry first."""
    out, bases = [], {}
    for k in range(1, min(n + 1, N) + 1):
        for mirrors in ([False, True] if k > 1 else [False]):
            for zs in ([True, False] if ZMIRROR[dom] else [False]):
                if not mirrors and k == 1 and False:
                    continue
                basis = Basis(dom, n, k, mirrors, zs)
                special = []
                if mirrors:
                    special += ["ringA", "ringB"]
                main = "gen" if (mirrors or True) else "gen"
                if zs:
                    if dom == "torus":
                        special += ["v0", "vpi"] + (["v0B", "vpiB"] if mirrors else [])
                    else:
                        special += ["eqA", "eqB"] if mirrors else ["eqgen"]
                if dom != "torus":
                    special += ["axis"] + (["origin"] if zs and dom == "cylinder" else [])
                half = n // 2 + 2
                limit = {"ringA": half, "ringB": half, "eqA": half, "eqB": half, "eqgen": half, "axis": half, "origin": 1,
                         "v0": 1, "vpi": 1, "v0B": 1, "vpiB": 1}
                if mirrors and len(special) > 3:
                    special_ranges = [range(0, min(limit[t], 3 if n < 8 else half) + 1) for t in special]
                else:
                    special_ranges = [range(0, limit[t] + 1) for t in special]
                gsize = orbit_size(main, k, mirrors, zs)
                for combo in itertools.product(*special_ranges):
                    used = sum(c * orbit_size(t, k, mirrors, zs) for t, c in zip(special, combo))
                    rest = N - used
                    if rest < 0 or rest % gsize:
                        continue
                    counts = [(main, rest // gsize)] + list(zip(special, combo))
                    unknowns = sum(c * (sum(TYPES[t]) + (0 if equal else 1)) for t, c in counts)
                    excess = unknowns - basis.E + (1 if equal else 0)
                    if excess >= 0 and unknowns > 0 and unknowns <= 1.6 * basis.E + 8:
                        out.append((excess, k, mirrors, zs, counts, basis))
                    if len(out) > 20000:
                        break
    # round robin over the symmetry groups, small k first, tight systems first
    out.sort(key=lambda t: t[0])
    seen, ranked = {}, []
    order = {2: 0, 1: 1, 4: 2, 3: 3, 5: 4, 6: 5}
    for i, t in enumerate(out):
        key = t[1:4]
        seen[key] = seen.get(key, 0) + 1
        ranked.append((seen[key], order.get(t[1], 6), t[0], i, t))
    ranked.sort(key=lambda t: t[:4])
    return [(Structure(dom, t[1], t[2], t[3], t[4]), t[5]) for *_, t in ranked]


def split(s, u, equal):
    """Parameters per orbit: (a, b, angle, t) with t^2 the weight."""
    p = np.zeros((len(s.orbits), 4))
    nr, nz = len(s.ir), len(s.iz)
    p[s.ir, 0] = u[:nr]
    p[s.iz, 1] = u[nr:nr + nz]
    p[s.it, 2] = u[nr + nz:s.nshape]
    if not equal:
        p[:, 3] = u[s.nshape:]
    return p


def reduce_rule(dom, s, basis, u, equal, a, lower):
    """Node elimination: drop an orbit (smallest weight first, then the closest to another one) and solve again from the rest."""
    t0 = time.time()
    res = None
    while time.time() - t0 < a.reduce_seconds:
        p = split(s, u, equal)
        O = len(s.orbits)
        r, z, th, _ = s.geometry(u)
        xy = np.c_[r * np.cos(th), r * np.sin(th), z]
        near = np.array([np.sort(np.linalg.norm(xy - q, axis=1))[1] if O > 1 else 0 for q in xy])
        first = list(np.argsort(p[:, 3] ** 2 if not equal else near))[:a.drops]
        order = first + [i for i in np.argsort(near)[:a.drops] if i not in first]
        for i in order:
            counts = [(t, c - (1 if t == s.orbits[i] else 0)) for t, c in s.counts]
            new = Structure(dom, s.k, s.mirrors, s.zs, counts)
            if new.N < max(1, lower):
                continue
            q = np.delete(p, i, axis=0)
            if not equal:
                q[:, 3] *= 1.0 / math.sqrt(float(new.size @ q[:, 3] ** 2))
            warm = np.concatenate([q[new.ir, 0], q[new.iz, 1], q[new.it, 2]] + ([] if equal else [q[:, 3]]))
            sol = solve(new, basis, equal, a.seconds, warm)
            if sol and accept(dom, n_of(basis), new, sol, equal, a):
                s, u = new, sol[0]
                break
            if time.time() - t0 > a.reduce_seconds:
                break
        else:
            break
    return s, u


def n_of(basis):
    return basis.n


def accept(dom, n, s, sol, equal, a):
    """The rule of a solution as (structure, nodes, weights, residual), or None (double nodes, or no proof with --check)."""
    u, w, res = sol
    X, idx = s.nodes(u)
    arr = np.array(X)
    if len(X) > 1 and min(np.abs(arr[i + 1:] - arr[i]).max(1).min() for i in range(len(X) - 1)) < 1e-6:
        return None
    W = [float(w[i]) * VOL[dom] for i in idx]
    if equal:
        W = [VOL[dom] / len(X)] * len(X)
    if a.check and len(X) <= a.check_limit:
        stored, exist = a.check(dom, n, X, W)
        if not (exist.get("proved") and stored.get("res_ok")):
            return None
    return s, X, W, res


def attempt(dom, n, N, equal, a):
    t0 = time.time()
    for s, basis in structures(dom, n, N, equal)[:a.per_n]:
        sol = solve(s, basis, equal, a.seconds)
        if sol and accept(dom, n, s, sol, equal, a):
            if a.reduce_seconds:
                s, u = reduce_rule(dom, s, basis, sol[0], equal, a, a.lower)
                sol = (u, split(s, u, equal)[:, 3] ** 2 if not equal else np.full(len(s.orbits), 1.0 / s.N), sol[2])
            return accept(dom, n, s, sol, equal, a)
        if time.time() - t0 > a.n_seconds:
            break


def search(dom, n, lower, equal, a):
    """Smallest N found: climb from the moment count until a rule is found, then go down while it still works."""
    t0 = time.time()
    moments = {"torus": (n + 1) ** 2 * 0.6}.get(dom, math.comb(n + 3, 3))
    N = max(1, lower, int(a.guess * moments / (3 if equal else 4)))
    found = None
    while not found and time.time() - t0 < a.degree_seconds:
        found = attempt(dom, n, N, equal, a)
        if not found:
            N += max(1, N // 25)
    if not found:
        return None
    N = len(found[1])
    step, fails = max(1, N // 16), 0
    while time.time() - t0 < a.degree_seconds and N - step >= max(1, lower):
        low = attempt(dom, n, N - step, equal, a)
        if low:
            found, N = low, len(low[1])
        elif step > 1:
            step //= 2
        else:
            step = 1
            N -= 1
            fails += 1
            if fails > 3:
                break
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("domain", choices=sorted(VOL))
    ap.add_argument("degree", type=int)
    ap.add_argument("degree_max", type=int, nargs="?")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--equal", action="store_true", help="all weights equal")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seconds", type=float, default=15, help="per orbit structure")
    ap.add_argument("--n-seconds", type=float, default=90, help="per node count")
    ap.add_argument("--degree-seconds", type=float, default=900)
    ap.add_argument("--per-n", type=int, default=40, help="orbit structures tried per node count")
    ap.add_argument("--reduce-seconds", type=float, default=120, help="node elimination after a solution is found")
    ap.add_argument("--drops", type=int, default=4, help="orbits tried per elimination step")
    ap.add_argument("--check", action="store_true", help="accept only rules that tools/volume_proof.py proves (cylinder, cone)")
    ap.add_argument("--check-limit", type=int, default=600, help="largest rule that is proved during the search")
    ap.add_argument("--guess", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.check:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
        import volume_proof
        a.check = volume_proof.check
    lower = 1
    for n in range(a.degree, (a.degree_max or a.degree) + 1, a.step):
        t0 = time.time()
        a.lower = lower
        found = search(a.domain, n, lower, a.equal, a)
        if not found:
            print(a.domain, n, "nothing found", flush=True)
            break
        s, X, W, res = found
        N = lower = len(X)
        tag = "EQW" if a.equal else "MPC"
        rid = "CA-%s-%02d-%d-PI-%s" % (CODE[a.domain], n, N, tag)
        cmd = "OPENBLAS_NUM_THREADS=1 python code/rotsolve.py %s %d%s --out results" % (a.domain, n, " --equal" if a.equal else "")
        rule = {"id": rid, "family": "equal_weights" if a.equal else "minimal_pointcount_for_degree_n_PI", "domain": a.domain,
                "dimension": 3, "degree": n, "points": N, "quality": "PI", "origin": "found", "author": "Claude (AI-assisted)",
                "nodes": [x + [w] for x, w in zip(X, W)],
                "method": "Levenberg-Marquardt in the orbit parameters of rules invariant under rotations by 2 pi/%d%s%s, "
                          "deterministic start." % (s.k, ", vertical mirrors" if s.mirrors else "", ", z -> -z" if s.zs else ""),
                "reproduce": {"script": "code/rotsolve.py", "seed": None, "command": cmd}}
        with open(os.path.join(a.out, rid + ".json"), "w") as fh:
            json.dump(rule, fh, indent=1)
        print("%s n=%d N=%d k=%d M=%d Z=%d %s res=%.1e t=%.0fs %s" % (a.domain, n, N, s.k, s.mirrors, s.zs,
              " ".join("%s:%d" % (t, c) for t, c in s.counts if c), res, time.time() - t0, time.strftime("%H:%M:%S")), flush=True)


if __name__ == "__main__":
    main()
