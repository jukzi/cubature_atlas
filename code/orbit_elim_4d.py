"""Node elimination for fully symmetric (B4 tesseract, S5 pentatope) positive interior cubature.

Invariant orthonormal polynomials are built by Vandermonde-with-Arnoldi from the
elementary symmetric generators, so the moment system stays well conditioned at
high degree. A random positive start is obtained by linear programming on a pool
of orbits; then whole orbits are removed or collapsed to smaller orbit types and
the remaining nodes and weights are re-solved by Levenberg-Marquardt.
"""
import argparse
import itertools
import math
import pickle
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit
from scipy.linalg import solve_triangular
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

MARGIN = 6e-5
TOL = 4e-11  # raised to the round-off level of the basis at high degree; polish.py refines exactly
VERBOSE = False


def partitions(n, largest=None):
    largest = n if largest is None else largest
    if n == 0:
        yield ()
        return
    for k in range(min(n, largest), 0, -1):
        for rest in partitions(n-k, k):
            yield (k,)+rest


class Box:
    name = 'tesseract'
    nvar = 4
    gdeg = (2, 4, 6, 8)

    def __init__(self):
        self.types = []
        for zeros in range(5):
            for mult in partitions(4-zeros):
                size = math.factorial(4)//math.factorial(zeros)//math.prod(map(math.factorial, mult))*2**(4-zeros)
                A = np.zeros((4, len(mult)))
                row = 0
                for i, m in enumerate(mult):
                    A[row:row+m, i] = 1
                    row += m
                self.types.append(dict(mult=mult, zeros=zeros, size=size, A=A, b=np.zeros(4), dof=len(mult)))

    def gens(self, v, grad):
        y = v*v
        n = len(y)
        e = np.zeros((n, 5))
        e[:, 0] = 1
        for c in range(4):
            for k in range(4, 0, -1):
                e[:, k] += e[:, k-1]*y[:, c]
        if not grad:
            return e[:, 1:], None
        de = np.zeros((n, 4, 4))
        for c in range(4):
            d = np.ones(n)
            de[:, 0, c] = 1
            for k in range(2, 5):
                d = e[:, k-1]-y[:, c]*d
                de[:, k-1, c] = d
        return e[:, 1:], de*(2*v)[:, None, :]

    def inner(self, degree):
        x, w = np.polynomial.legendre.leggauss(degree+1)
        x, w = (x+1)/2, w/2
        P, W = [], []
        for c in itertools.combinations_with_replacement(range(degree+1), 4):
            mult = math.factorial(4)
            for i in set(c):
                mult //= math.factorial(c.count(i))
            P.append(x[list(c)])
            W.append(mult*np.prod(w[list(c)]))
        return np.array(P), np.array(W)

    def project(self, T, t):
        return np.clip(t, MARGIN, 1-MARGIN)

    def random_param(self, T, rng, n):
        # arcsine distributed, as Gauss nodes are
        return np.clip(np.sin(rng.uniform(0, np.pi/2, (n, T['dof']))), 2*MARGIN, 1-2*MARGIN)

    def expand(self, T, t):
        v = T['A']@t
        pts = set()
        for p in set(itertools.permutations(v)):
            for s in itertools.product(*[(-1, 1) if z else (1,) for z in p]):
                pts.add(tuple(a*b for a, b in zip(p, s)))
        return np.array(sorted(pts))

    volume = 16.


class Simplex:
    name = 'pentatope'
    nvar = 5
    gdeg = (2, 3, 4, 5)

    def __init__(self):
        self.types = []
        for mult in partitions(5):
            k = len(mult)
            A = np.zeros((5, k-1))
            b = np.zeros(5)
            row = 0
            for i, m in enumerate(mult):
                if i < k-1:
                    A[row:row+m, i] = 1
                else:
                    A[row:row+m, :] = -np.array(mult[:-1])/m
                    b[row:row+m] = 1/m
                row += m
            size = 120//math.prod(map(math.factorial, mult))
            self.types.append(dict(mult=mult, size=size, A=A, b=b, dof=k-1))

    def gens(self, v, grad):
        u = v-.2
        n = len(u)
        e = np.zeros((n, 6))
        e[:, 0] = 1
        for c in range(5):
            for k in range(5, 0, -1):
                e[:, k] += e[:, k-1]*u[:, c]
        scale = np.array([5., 20., 80., 400.])
        if not grad:
            return e[:, 2:]*scale, None
        de = np.zeros((n, 4, 5))
        for c in range(5):
            d = np.ones(n)
            for k in range(2, 6):
                d = e[:, k-1]-u[:, c]*d
                de[:, k-2, c] = d
        return e[:, 2:]*scale, de*scale[None, :, None]

    def inner(self, degree):
        # conical product on the ordered region l0<=...<=l4 (a simplex)
        from scipy.special import roots_jacobi
        n = degree+1
        rules = []
        for a in (3, 2, 1, 0):
            x, w = roots_jacobi(n, a, 0)
            rules.append(((x+1)/2, w/w.sum()))
        V = np.array([[.2]*5, [0, .25, .25, .25, .25], [0, 0, 1/3, 1/3, 1/3], [0, 0, 0, .5, .5], [0, 0, 0, 0, 1]])
        g = np.meshgrid(*[r[0] for r in rules], indexing='ij')
        W = np.einsum('i,j,k,l->ijkl', *[r[1] for r in rules]).ravel()
        rest = 1.
        bary = []
        for d in range(4):
            bary.append((g[d]*rest).ravel())
            rest = rest*(1-g[d])
        bary.append(np.ravel(rest))
        return np.array(bary).T@V, W

    def project(self, T, t):
        lam = T['A']@t+T['b']
        if lam.min() >= MARGIN:
            return t
        lam = np.maximum(lam, MARGIN)
        lam[lam > MARGIN] -= (lam.sum()-1)*(lam[lam > MARGIN]-MARGIN)/(lam[lam > MARGIN]-MARGIN).sum()
        starts = np.cumsum((0,)+T['mult'])[:-2]
        return lam[starts]

    def random_param(self, T, rng, n):
        m = np.array(T['mult'])
        q = rng.dirichlet(m*.8, n)
        lam = q/m
        lam = lam*(1-5*2*MARGIN)+2*MARGIN
        return lam[:, :-1]

    def expand(self, T, t):
        lam = T['A']@t+T['b']
        return np.array(sorted(set(itertools.permutations(lam))))[:, :4]

    volume = 1/24


class Basis:
    """Orthonormal invariant polynomials w.r.t. the normalized volume measure."""

    def __init__(self, dom, degree):
        self.dom = dom
        ex = []
        for a in itertools.product(*[range(degree//d+1) for d in dom.gdeg]):
            s = sum(i*d for i, d in zip(a, dom.gdeg))
            if s <= degree:
                ex.append((s, a[::-1], a))
        ex.sort()
        index = {a: j for j, (_, _, a) in enumerate(ex)}
        self.m = m = len(ex)
        self.parent = np.zeros(m, int)
        self.gen = np.zeros(m, int)
        P, W = dom.inner(degree)
        W = W/W.sum()
        G = dom.gens(P, False)[0]
        sw = np.sqrt(W)
        Q = np.zeros((m, len(W)))
        Q[0] = sw
        self.H = np.zeros((m, m))
        self.H[0, 0] = 1
        for j in range(1, m):
            a = ex[j][2]
            # multiply by the generator that keeps the largest independent part: much less round-off
            cand = []
            for k in range(4):
                if a[k]:
                    b = list(a)
                    b[k] -= 1
                    p = index[tuple(b)]
                    u = G[:, k]*Q[p]
                    size = np.linalg.norm(u)
                    u -= (Q[:j]@u)@Q[:j]
                    cand.append((np.linalg.norm(u)/size, k, p))
            _, k, p = max(cand)
            self.parent[j], self.gen[j] = p, k
            v = G[:, k]*Q[p]
            for _ in range(2):
                h = Q[:j]@v
                v -= h@Q[:j]
                self.H[:j, j] += h
            self.H[j, j] = np.linalg.norm(v)
            Q[j] = v/self.H[j, j]
        deg = [e[0] for e in ex]
        starts = [j for j in range(1, m) if deg[j] != deg[j-1]]
        self.blocks = list(zip(starts, starts[1:]+[m]))

    def eval(self, v, grad=True):
        """Return values (m,npts) and gradients (m,npts,nvar)."""
        n = len(v)
        G, dG = self.dom.gens(v, grad)
        nv = self.dom.nvar
        c = 1+nv if grad else 1
        Q = np.zeros((self.m, c*n))
        Q[0, :n] = 1
        for s0, s1 in self.blocks:
            p, k = self.parent[s0:s1], self.gen[s0:s1]
            V = Q[p]
            g = G[:, k].T
            if grad:
                base = V[:, :n].copy()
                for d in range(nv):
                    V[:, (d+1)*n:(d+2)*n] *= g
                    V[:, (d+1)*n:(d+2)*n] += dG[:, k, d].T*base
            V[:, :n] *= g
            V -= self.H[:s0, s0:s1].T@Q[:s0]
            Q[s0:s1] = solve_triangular(self.H[s0:s1, s0:s1], V, trans='T', check_finite=False, overwrite_b=True)
        if not grad:
            return Q, None
        return Q[:, :n], Q[:, n:].reshape(self.m, nv, n).transpose(0, 2, 1)


@njit(cache=False)
def _perm_eval(T, dT, lam, scale, Q, dQ, grad):
    """Scaled permanents of M[i,c] = T[lam[j,i], p, c] and their derivatives."""
    M = np.zeros((4, 4))
    cof = np.zeros((4, 4))
    for p in range(T.shape[1]):
        for j in range(lam.shape[0]):
            for i in range(4):
                for c in range(4):
                    M[i, c] = T[lam[j, i], p, c]
            ncol = 4 if grad else 1
            for c in range(ncol):
                a = 1 if c == 0 else 0
                b = 2 if c <= 1 else 1
                d = 3 if c <= 2 else 2
                for i in range(4):
                    r = 1 if i == 0 else 0
                    u = 2 if i <= 1 else 1
                    v = 3 if i <= 2 else 2
                    cof[i, c] = (M[r, a]*(M[u, b]*M[v, d]+M[u, d]*M[v, b])
                                 + M[r, b]*(M[u, a]*M[v, d]+M[u, d]*M[v, a])
                                 + M[r, d]*(M[u, a]*M[v, b]+M[u, b]*M[v, a]))
            Q[j, p] = scale[j]*(M[0, 0]*cof[0, 0]+M[1, 0]*cof[1, 0]+M[2, 0]*cof[2, 0]+M[3, 0]*cof[3, 0])
            if grad:
                for c in range(4):
                    g = 0.
                    for i in range(4):
                        g += dT[lam[j, i], p, c]*cof[i, c]
                    dQ[j, p, c] = scale[j]*g


class LegendreBasis:
    """B4 invariant basis of the tesseract as symmetrized products of even Legendre polynomials.

    Orthonormal by construction and evaluated by the stable three-term recurrence,
    so it stays accurate at degrees where the Arnoldi recurrence loses all digits.
    """

    def __init__(self, dom, degree):
        self.dom = dom
        half = degree//2
        lam = [a for a in itertools.combinations_with_replacement(range(half+1), 4) if sum(a) <= half]
        lam.sort(key=lambda a: (sum(a), a[::-1]))
        self.m = len(lam)
        self.lam = 2*np.array(lam, np.int64)
        self.scale = np.array([1/math.sqrt(24*math.prod(math.factorial(a.count(i)) for i in set(a))) for a in lam])
        self.top = 2*half

    def eval(self, v, grad=True):
        n = self.top
        P = np.zeros((n+1,)+v.shape)
        D = np.zeros((n+1,)+v.shape)
        P[0] = 1
        if n:
            P[1] = v
            D[1] = 1
        for k in range(1, n):
            P[k+1] = ((2*k+1)*v*P[k]-k*P[k-1])/(k+1)
            D[k+1] = D[k-1]+(2*k+1)*P[k]
        norm = np.sqrt(2*np.arange(n+1)+1.)[:, None, None]
        P *= norm
        D *= norm
        Q = np.zeros((self.m, len(v)))
        dQ = np.zeros((self.m, len(v), 4))
        _perm_eval(P, D, self.lam, self.scale, Q, dQ, grad)
        return Q, (dQ if grad else None)


class Rule:
    def __init__(self, types, w, t):
        self.types = list(types)  # type index per orbit
        self.w = np.array(w, float)  # orbit mass
        self.t = [np.array(x, float) for x in t]

    def copy(self):
        return Rule(self.types, self.w.copy(), [x.copy() for x in self.t])

    def delete(self, i):
        del self.types[i], self.t[i]
        self.w = np.delete(self.w, i)


def points(dom, r):
    return sum(dom.types[i]['size'] for i in r.types)


def dofs(dom, r):
    return sum(dom.types[i]['dof']+1 for i in r.types)


def system(B, r, jac=True):
    dom = B.dom
    v = np.array([dom.types[i]['A']@t+dom.types[i]['b'] for i, t in zip(r.types, r.t)])
    Q, dQ = B.eval(v, jac)
    res = Q@r.w
    res[0] -= 1
    if not jac:
        return res, None, None
    cols = [Q*r.w.mean()]  # weight columns, scaled
    owner = []
    groups = {}
    for o, i in enumerate(r.types):
        groups.setdefault(i, []).append(o)
    for i, os in groups.items():
        T = dom.types[i]
        if not T['dof']:
            continue
        D = np.einsum('mnd,dk->mnk', dQ[:, os], T['A'])*r.w[os][None, :, None]*.1
        cols.append(D.reshape(B.m, -1))
        owner += [(o, k) for o in os for k in range(T['dof'])]
    return res, np.hstack(cols), owner


def step_for(J, res, mu):
    m, n = J.shape
    if n >= m:
        A = J@J.T
        A[np.diag_indices(m)] += mu*mu
        try:
            return -(J.T@np.linalg.solve(A, res))
        except np.linalg.LinAlgError:  # dependent equations and a vanishing damping
            return -np.linalg.lstsq(J, res, rcond=None)[0]
    A = J.T@J
    A[np.diag_indices(n)] += mu*mu
    return -np.linalg.lstsq(A, J.T@res, rcond=None)[0]


def solve(B, r, maxit=40, tol=None):
    """Levenberg-Marquardt with an active set for the bounds; returns the solved rule or None."""
    dom = B.dom
    tol = TOL if tol is None else tol
    res, J, owner = system(B, r)
    norm = np.linalg.norm(res)
    mu = min(1e-2, norm)*.1+1e-10
    first = norm
    hist = [norm]
    for it in range(maxit):
        if norm < tol:
            return r
        if it >= 10 and norm > .5*hist[-7]:
            return None
        n = len(r.w)
        wm = r.w.mean()
        cols = {}
        for c, (o, k) in enumerate(owner):
            cols.setdefault(o, []).append(n+c)
        for _ in range(7):
            K = J
            for pas in range(3):
                step = step_for(K, res, mu)
                changed = False
                for o, cs in cols.items():
                    T = dom.types[r.types[o]]
                    d = step[cs]*.1
                    lam = T['A']@r.t[o]+T['b']
                    nl = lam+T['A']@d
                    low = (nl < MARGIN) & (lam < 1.5*MARGIN)
                    high = (nl > 1-MARGIN) & (lam > 1-1.5*MARGIN) if dom.name == 'tesseract' else low & False
                    bad = low | high
                    if bad.any() and pas < 2:
                        if K is J:
                            K = J.copy()
                        Qm = np.linalg.qr(T['A'][bad].T)[0][:, :min(bad.sum(), len(cs))]
                        K[:, cs] = K[:, cs]-(K[:, cs]@Qm)@Qm.T
                        changed = True
                if not changed:
                    break
            new = r.copy()
            new.w = np.maximum(r.w+step[:n]*wm, .1*r.w)
            for o, cs in cols.items():
                d = step[cs]*.1
                big = np.abs(d).max()
                if big > .12:
                    d = d*(.12/big)
                new.t[o] = dom.project(dom.types[r.types[o]], r.t[o]+d)
            nn = np.linalg.norm(system(B, new, False)[0])
            if nn < norm:
                break
            mu *= 8
        else:
            return None
        r = new
        mu = max(mu*.15, 1e-11)
        # an orbit whose mass vanishes is removed during the iteration
        tiny = np.flatnonzero(r.w < 1e-9)
        for o in tiny[::-1]:
            r.delete(o)
        res, J, owner = system(B, r)
        norm = np.linalg.norm(res)
        hist.append(norm)
    return r if norm < tol*2 else None


def tidy(B, r):
    """Merge coinciding orbits and turn nearly degenerate orbits into the smaller type."""
    dom = B.dom
    while True:
        change = None
        for o, i in enumerate(r.types):
            for dist, j, t in collapses(dom, r, o):
                if dist < 2e-3 and dom.types[j]['size'] < dom.types[i]['size']:
                    new = r.copy()
                    new.types[o] = j
                    new.t[o] = dom.project(dom.types[j], t)
                    change = solve(B, new)
                    if change is not None:
                        break
            if change is not None:
                break
        if change is None:
            seen = {}
            for o, i in enumerate(r.types):
                key = (i,)+tuple(np.round(np.sort(dom.types[i]['A']@r.t[o]+dom.types[i]['b']), 3))
                if key in seen:
                    new = r.copy()
                    new.w[seen[key]] += new.w[o]
                    new.delete(o)
                    change = solve(B, new)
                    if change is not None:
                        break
                seen[key] = o
        if change is None:
            return r
        r = change


def lp_start(B, rng, npool, power):
    dom = B.dom
    types, ts, vs = [], [], []
    share = np.array([1. if T['dof'] == 0 else T['dof']**2 for T in dom.types])
    share /= share.sum()
    for i, T in enumerate(dom.types):
        n = 1 if T['dof'] == 0 else max(20, int(npool*share[i]))
        t = dom.random_param(T, rng, n)
        types += [i]*n
        ts += list(t)
        vs += list(t@T['A'].T+T['b'])
    Q = B.eval(np.array(vs), False)[0]
    b = np.zeros(B.m)
    b[0] = 1
    cost = np.array([dom.types[i]['size'] for i in types], float)**power*rng.uniform(.5, 1.5, len(types))
    # the dual simplex loses feasibility on the large dense systems; interior point with crossover does not
    res = linprog(cost, A_eq=Q, b_eq=b, bounds=(0, None), method='highs-ipm' if B.m > 260 else 'highs')
    if not res.success:
        return None
    keep = np.flatnonzero(res.x > 1e-12)
    return Rule([types[k] for k in keep], res.x[keep], [ts[k] for k in keep])


def collapses(dom, r, o):
    """Smaller orbit types close to orbit o: merge two values or send one to zero."""
    T = dom.types[r.types[o]]
    v = T['A']@r.t[o]+T['b']
    values = []
    row = 0
    for m in T['mult']:
        values.append((v[row], m))
        row += m
    zeros = T.get('zeros', 0)
    out = []

    def build(vals, zeros, dist):
        vals = sorted(vals, key=lambda a: -a[1])
        mult = tuple(m for _, m in vals)
        for i, U in enumerate(dom.types):
            if U['mult'] == mult and U.get('zeros', 0) == zeros:
                flat = [a for a, _ in vals]
                t = np.array(flat[:U['dof']])
                out.append((dist, i, t))
                return
    for a, b in itertools.combinations(range(len(values)), 2):
        (x, m), (y, n) = values[a], values[b]
        merged = ((m*x+n*y)/(m+n), m+n)
        build([merged]+[values[c] for c in range(len(values)) if c not in (a, b)], zeros, abs(x-y))
    if dom.name == 'tesseract':
        for a, (x, m) in enumerate(values):
            build(values[:a]+values[a+1:], zeros+m, x)
    return out


def eliminate(B, r, rng, deadline, noise, log=None, power=.5):
    dom = B.dom
    batch = 64
    while time.monotonic() < deadline:
        cands = []
        phi = np.sum(B.eval(np.array([dom.types[i]['A']@t+dom.types[i]['b'] for i, t in zip(r.types, r.t)]), False)[0]**2, axis=0)
        n = points(dom, r)
        excess = dofs(dom, r)-B.m
        for o, i in enumerate(r.types):
            T = dom.types[i]
            sig = r.w[o]*phi[o]
            cands.append((sig/T['size']**power*math.exp(noise*rng.normal()), 0, o, None))
            for dist, j, t in collapses(dom, r, o):
                U = dom.types[j]
                if U['size'] < T['size']:
                    score = (dist+.01)*sig/(T['size']-U['size'])**power*4*math.exp(noise*rng.normal())
                    cands.append((score, 1, o, (j, t)))
        cands.sort(key=lambda c: c[0])
        done = False
        fails = 0
        batch = min(batch, max(1, excess//20))
        while batch > 1:
            drop, lost = [], 0
            for score, kind, o, data in cands:
                if kind == 0 and len(drop) < batch and lost+dom.types[r.types[o]]['dof']+1 < excess:
                    drop.append(o)
                    lost += dom.types[r.types[o]]['dof']+1
            new = r.copy()
            mass = new.w[drop].sum()
            for o in sorted(drop, reverse=True):
                new.delete(o)
            new.w *= 1+mass/new.w.sum()
            s = solve(B, new)
            if s is not None:
                r = s
                done = True
                break
            batch //= 2
        if done:
            if log:
                log(r)
            continue
        for score, kind, o, data in cands:
            T = dom.types[r.types[o]]
            lost = T['dof']+1 if kind == 0 else T['dof']-dom.types[data[0]]['dof']
            if dofs(dom, r)-lost < B.m-6:
                continue
            new = r.copy()
            if kind == 0:
                mass = new.w[o]
                new.delete(o)
                new.w *= 1+mass/new.w.sum()
            else:
                new.types[o] = data[0]
                new.t[o] = dom.project(dom.types[data[0]], data[1])
            s = solve(B, new)
            if s is not None:
                r = s
                done = True
                break
            fails += 1
            if fails > (150 if excess < 40 else 60) or time.monotonic() > deadline:
                break
        if not done:
            break
        batch = 8
        if len(r.w) % 5 == 0:
            r = tidy(B, r)
        if log:
            log(r)
    return tidy(B, r)


def hop(B, best, rng, deadline, save_cb):
    """Basin hopping: exchange a few orbits for fewer or smaller ones, re-solve, eliminate again."""
    dom = B.dom
    cur = best
    trials = 0
    while time.monotonic() < deadline:
        trials += 1
        new = cur.copy()
        n0 = points(dom, cur)
        k = int(rng.integers(1, 5))
        removed = 0
        for _ in range(k):
            size = np.array([dom.types[i]['size'] for i in new.types], float)
            prob = size/new.w**.3
            o = int(rng.choice(len(size), p=prob/prob.sum()))
            removed += int(size[o])
            new.delete(o)
        added = 0
        ids, ts, ws = [], [], []
        for _ in range(int(rng.integers(1, 2*k+3))):
            choices = [i for i, T in enumerate(dom.types) if T['size'] <= removed-added-1]
            if not choices:
                break
            p = np.array([(dom.types[i]['dof']+1)**2/dom.types[i]['size']**.5 for i in choices])
            i = int(rng.choice(choices, p=p/p.sum()))
            T = dom.types[i]
            if not T['dof'] and i in new.types+ids:
                continue
            ids.append(i)
            ts.append(dom.random_param(T, rng, 1)[0])
            ws.append(float(rng.choice(cur.w))*.7)
            added += T['size']
        new.types += ids
        new.t += ts
        new.w = np.concatenate([new.w, ws])
        new.w /= new.w.sum()
        if dofs(dom, new) < B.m-4:
            continue
        s = solve(B, new, 60)
        if s is None:
            continue
        s = eliminate(B, s, rng, deadline, float(rng.uniform(.2, 1.2)), None, float(rng.uniform(.3, 1.3)))
        n = points(dom, s)
        if n <= n0:
            cur = s
        if n < points(dom, best):
            best = s
            print('hop', trials, 'nodes', n, 'dof', dofs(dom, s), flush=True)
            save_cb(best)
    return best


def export(B, r):
    X, W = [], []
    for i, w, t in zip(r.types, r.w, r.t):
        T = B.dom.types[i]
        P = B.dom.expand(T, t)
        assert len(P) == T['size'], 'degenerate orbit'
        X += P.tolist()
        W += [w*B.dom.volume/T['size']]*len(P)
    return np.array(X), np.array(W)


def save(B, r, degree, out, seed, command):
    from build_atlas import margin, moment_residual
    from rule_io import write_rule
    from scipy.spatial import cKDTree
    X, W = export(B, r)
    d = cKDTree(X).query(X, k=2)[0][:, 1].min()
    res = moment_residual(B.dom.name, degree, X, W)
    mg = margin(B.dom.name, X)
    if d < 1e-6 or W.min() <= 0 or mg <= 3e-5 or res > 1e-11:
        print('rejected', d, W.min(), mg, res, flush=True)
        return False
    code = 'T4' if B.dom.name == 'pentatope' else 'C4'
    rid = f'CA-{code}-{degree:02d}-{len(W)}-PI-MSYM'
    out = Path(out)/'atlas/sym/PI'/B.dom.name
    out.mkdir(parents=True, exist_ok=True)
    write_rule(out/(rid+'.json'), dict(
        id=rid, domain=B.dom.name, dimension=4, degree=degree, points=len(W), quality='PI',
        family='minimal_fully_symmetric', symmetry='full', origin='found', status='proposed',
        author='Cubature Atlas numerical search',
        method='Node elimination on fully symmetric orbits (orbit deletion and collapse) from a random linear-programming start, '
               'Levenberg-Marquardt with an orthonormal invariant basis '
               + ('of symmetrized Legendre products.' if isinstance(B, LegendreBasis) else 'built by Vandermonde-with-Arnoldi.'),
        reproduce=dict(script='code/orbit_elim_4d.py', seed=seed, command=command),
        nodes=X.tolist(), weights=W.tolist()))
    print('saved', rid, 'residual', res, 'margin', mg, 'mindist', d, flush=True)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain', choices=('tesseract', 'pentatope'), required=True)
    p.add_argument('--degree', type=int, required=True)
    p.add_argument('--seconds', type=float, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--pool', type=int, default=0)
    p.add_argument('--max-nodes', type=int, default=10**9)
    p.add_argument('--checkpoint', help='pickle of the current rule, written during elimination')
    p.add_argument('--resume', help='pickle to start the elimination from')
    p.add_argument('--hop', help='after the first elimination run basin hopping until the deadline, state in this pickle')
    p.add_argument('--out', required=True)
    p.add_argument('--basis', choices=('arnoldi', 'legendre'), default='arnoldi')
    p.add_argument('--lp-power', type=float, help='fix the node-count exponent of the start cost')
    a = p.parse_args()
    end = time.monotonic()+a.seconds
    dom = Box() if a.domain == 'tesseract' else Simplex()
    B = (LegendreBasis if a.basis == 'legendre' else Basis)(dom, a.degree)
    assert a.basis == 'arnoldi' or a.domain == 'tesseract'
    global TOL
    P, W = dom.inner(a.degree+2)
    Q = B.eval(P, False)[0]
    noise = np.abs(Q@(W/W.sum())-np.eye(B.m)[0]).max()
    TOL = max(4e-11, 8*noise, 1e-7 if B.m > 260 and a.basis == 'arnoldi' else 0)
    del P, W, Q
    print('basis', B.m, 'noise', noise, 'tol', TOL, flush=True)
    best = a.max_nodes+1
    seed = a.seed
    while time.monotonic() < end:
        rng = np.random.default_rng(seed)
        t0 = time.monotonic()
        power = .5 if B.m > 260 else float(rng.choice([0., .5, 1.]))
        r = pickle.load(open(a.resume, 'rb')) if a.resume else lp_start(
            B, rng, a.pool or (60 if B.m > 260 else 25)*B.m, power if a.lp_power is None else a.lp_power)
        if r is None:
            print('lp failed', flush=True)
            seed += 1
            continue
        r = solve(B, r, 40, min(TOL, 1e-12) if B.m < 150 else TOL) or r
        print('start', seed, points(dom, r), dofs(dom, r), len(r.w), np.linalg.norm(system(B, r, False)[0]), flush=True)
        last = [time.monotonic(), time.monotonic()]

        def log(x):
            if a.checkpoint and time.monotonic()-last[1] > 10:
                last[1] = time.monotonic()
                pickle.dump(x, open(a.checkpoint, 'wb'))
            if time.monotonic()-last[0] > 15:
                last[0] = time.monotonic()
                print('  ', points(dom, x), dofs(dom, x), flush=True)
        r = eliminate(B, r, rng, end, float(rng.uniform(.0, .8)), log, float(rng.uniform(.4, 1.3)))
        n = points(dom, r)
        if a.checkpoint:
            pickle.dump(r, open(a.checkpoint, 'wb'))
        if a.hop:
            def keep(x):
                pickle.dump(x, open(a.hop, 'wb'))
                if points(dom, x) <= a.max_nodes:
                    cmd = f'python code/orbit_elim_4d.py --domain {a.domain} --degree {a.degree} --seed {seed} --seconds {int(a.seconds)} --hop state.pkl --out results' + (' --resume state.pkl' if a.resume else '')
                    save(B, x, a.degree, a.out, seed, cmd)
            keep(r)
            r = hop(B, r, rng, end, keep)
            n = points(dom, r)
        print('seed', seed, 'nodes', n, 'dof', dofs(dom, r), 'eq', B.m, f'{time.monotonic()-t0:.0f}s', flush=True)
        if n < best:  # keep the elimination state as input for orbit_polish_4d.py
            Path(a.out).mkdir(parents=True, exist_ok=True)
            with open(f'{a.out}/state-{a.degree}-{seed}-{n}.pkl', 'wb') as f:
                pickle.dump(r, f)
        if n < best and TOL < 1e-10:
            command = f'python code/orbit_elim_4d.py --domain {a.domain} --degree {a.degree} --seed {seed} --seconds {int(a.seconds)} --out results' + ('' if a.lp_power is None else f' --lp-power {a.lp_power}') + ('' if a.basis == 'arnoldi' else f' --basis {a.basis}')
            if save(B, r, a.degree, a.out, seed, command):
                best = n
        seed += 1


if __name__ == '__main__':
    sys.modules.setdefault('orbit_elim_4d', sys.modules['__main__'])
    main()
