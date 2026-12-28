"""minimize_l2: minimise the L2 norm of the weights (sum of w^2) of a rule under all moment equations, keeping the symmetry of the rule, plus a penalty for nodes outside the domain.
A rule with more unknowns than independent equations lies on a family of rules; among them the one with the smallest sum of w^2 has the weights spread most evenly and, in the tests so far,
the nodes farthest from the boundary.  CI runs this program on eligible rules before the interval proof (AGENTS.md).
The objective is  f = sum(w^2) / sum(w^2 at the start) + lambda * sum over all nodes i and all faces k of (exp(a_ik / tau) - 1 - a_ik / tau),  where a_ik = max(0, -c_ik) is the distance of node i outside face k and c_ik its distance from the face measured in barycentric coordinates
(simplices: the barycentric coordinates; boxes: half the distance to the two faces of every axis).  Only nodes outside are punished: a node inside or on the boundary costs nothing, a node 0.1 outside a face costs lambda * (e^(0.1 / tau) - 1 - 0.1 / tau).  The penalty is smooth where the boundary is crossed (value and slope are 0 there) and grows exponentially outward.
The penalty is soft: it trades the weights against the distance outside instead of a hard bound, and for a PO rule it pulls the outer nodes back towards the domain.
The method: projected gradient on the solution manifold, inside the rules with the symmetry group G of the rule (the subgroup of the symmetries of the domain that maps the nodes and weights of the
rule onto themselves).  The unknowns are, per orbit of G, the coordinates of one representative node in the fixed space of its stabiliser and one v with w = v^2 for every node of the orbit (so the
weights stay positive); the other nodes of the orbit are images of the representative, so every rule of this parametrisation is exactly symmetric.  The equations are the moments of an orthonormal
basis of the G-invariant polynomials; for a symmetric rule they hold exactly when all moments hold.  This shrinks the Jacobian from M x (d + 1) N to about M / |G| x (d + 1) N / |G| and it is built
from the representative nodes only (tetrahedron degree 49, 5856 nodes, A4: 1856 x 1960 instead of 22100 x 23424).  In every step the gradient of f is projected onto the null space of the Jacobian
(singular value decomposition or Cholesky factorisation of the Gram matrix), a step along the projected direction is corrected back onto the solution manifold by Gauss-Newton steps, and a step is
accepted only if the full moment residual (all M moments, all nodes) stays below 1e-13, f falls and, for a PI rule, every node stays inside.  When the nodes come within 1e-4 of a larger symmetry
group during the descent, they are made exactly symmetric and the descent goes on with the larger group (the minimum often has more symmetry than the start).  Everything is deterministic (the
invariant basis is found from Halton probe points).
Usage: python tools/minimize_l2.py <rule.json> [--write] [--lambda 0.05] [--tau 0.1] [--allow-closer] [--max-iter 1000] [--time-limit 3000] [--verbose]
Without --write the result is only reported.  With --write the nodes, the weights and residual_reported of the rule file are replaced and a sentence is added to its method text; the interval proof has to be
made again afterwards (python tools/verify_rigorous.py --strict --save <rule.json>).
Needs numpy and scipy (code/cubature_atlas.py)."""
import argparse
import itertools
import json
from rule_io import unpack_rule, dumps_rule
import os
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, lsmr
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import cubature_atlas as C
import pyramid

SENTENCE = "; the weights were then minimised in the L2 norm under all moment equations with a penalty for nodes outside the domain and the symmetry kept (tools/minimize_l2.py)"


def domain_symmetries(domain):
    """list of functions that map the nodes X (N x d) of the domain onto the nodes of a symmetric image"""
    out = []
    if domain == "prism":
        for perm in itertools.permutations(range(3)):
            for sz in (1.0, -1.0):
                def f(X, perm=perm, sz=sz):
                    L = np.c_[1 - X[:, :2].sum(axis=1), X[:, :2]]
                    return np.c_[L[:, list(perm)][:, 1:], sz * X[:, 2]]
                out.append(f)
    elif domain in ("triangle", "tetra"):
        d = 2 if domain == "triangle" else 3
        for perm in itertools.permutations(range(d + 1)):
            def f(X, perm=perm):
                L = np.c_[1 - X.sum(axis=1), X]
                return L[:, list(perm)][:, 1:]
            out.append(f)
    else:
        d = 2 if domain == "square" else 3
        for perm in itertools.permutations(range(d)):
            for signs in itertools.product([1.0, -1.0], repeat=d):
                if domain == "pyramid" and (perm[2] != 2 or signs[2] != 1):
                    continue
                def f(X, perm=perm, signs=signs):
                    return X[:, list(perm)] * np.array(signs)
                out.append(f)
    return out


def rule_group(domain, X, W, tol=1e-8):
    """the symmetries of the domain that map the rule onto itself: list of (function, permutation of the node indices)"""
    tree = cKDTree(X)
    group = []
    for f in domain_symmetries(domain):
        Y = f(X)
        dist, idx = tree.query(Y)
        if dist.max() > tol or len(set(idx.tolist())) != len(X):
            continue
        if np.abs(W[idx] - W).max() > tol * max(1.0, W.max()):
            continue
        group.append((f, idx))
    return group


def symmetrize(X, W, group):
    """average over the group: node j gets the mean of the images of the nodes that the group maps onto j"""
    Xs = np.zeros_like(X)
    Ws = np.zeros_like(W)
    for f, idx in group:
        Y = f(X)
        Xs[idx] += Y
        Ws[idx] += W
    return Xs / len(group), Ws / len(group)


def inside_margin(domain, X):
    """distance to the boundary: smallest barycentric coordinate (simplices) or 1 - max |x| (boxes)"""
    if domain in ("triangle", "tetra"):
        return float(np.c_[1 - X.sum(axis=1), X].min())
    if domain == "prism":
        return float(prism_faces(X).min())
    if domain == "pyramid":
        return float(pyramid.faces(X).min())
    return float(1.0 - np.abs(X).max())


# slacks of the five faces of the prism (triangle (0,0),(1,0),(0,1) times [-1,1]): x, y, 1 - x - y, (1 - z) / 2, (1 + z) / 2
PRISM_FACE_GRADIENTS = np.array([[1, 0, 0], [0, 1, 0], [-1, -1, 0], [0, 0, -0.5], [0, 0, 0.5]], dtype=float)


def prism_faces(X):
    return np.c_[X[:, 0], X[:, 1], 1 - X[:, 0] - X[:, 1], (1 - X[:, 2]) / 2, (1 + X[:, 2]) / 2]


def face_distances(domain, X):
    """distances c_ik of every node from every face (barycentric coordinates, or half the distance to the faces of a box)"""
    if domain in ("triangle", "tetra"):
        return np.c_[1 - X.sum(axis=1), X]
    if domain == "prism":
        return prism_faces(X)
    if domain == "pyramid":
        return pyramid.faces(X)
    return np.c_[(1 - X) / 2, (1 + X) / 2]


def penalty(domain, X, tau):
    """penalty for nodes outside the domain: sum over nodes and faces of exp(a / tau) - 1 - a / tau with a = max(0, -c) the distance outside the face, and its gradient with respect to the node coordinates;
    nodes inside (also on the boundary) cost nothing"""
    c = face_distances(domain, X)
    a = np.maximum(0.0, -c)
    e = np.exp(np.minimum(a / tau, 600.0))
    value = float((e - 1.0 - a / tau).sum())
    g = np.where(c < 0, -(e - 1.0) / tau, 0.0)      # derivative of the penalty with respect to c
    if domain in ("triangle", "tetra"):
        grad = -g[:, :1] + g[:, 1:]
    elif domain == "pyramid":
        grad = g @ pyramid.FACE_GRADIENTS
    elif domain == "prism":
        grad = g @ PRISM_FACE_GRADIENTS
    else:
        d = X.shape[1]
        grad = (-g[:, :d] + g[:, d:]) / 2
    return value, grad


def halton(count, d):
    """the first count points of the Halton sequence in (0, 1)^d (bases 2, 3, 5): deterministic, well spread"""
    primes = [2, 3, 5][:d]
    out = np.zeros((count, d))
    for c, p in enumerate(primes):
        for i in range(count):
            f = 1.0
            x = 0.0
            j = i + 1
            while j > 0:
                f /= p
                x += f * (j % p)
                j //= p
            out[i, c] = x
    return out


def probe_points(domain, count, d):
    """deterministic points well inside the domain (Halton points; for simplices mapped by stick breaking)"""
    H = halton(count, d)
    if domain in ("triangle", "tetra"):
        Y = np.zeros_like(H)
        rest = np.ones(count)
        for a in range(d):
            Y[:, a] = rest * (0.05 + 0.85 * H[:, a]) / (d - a + 1)
            rest = rest - Y[:, a]
        return Y
    if domain in ("pyramid", "prism"):
        return C.duffy(domain, .05 + .9 * H)
    return 0.9 * (2 * H - 1)


def linear_part(f, d):
    """the affine map f(x) = L x + t of a symmetry: (L, t)"""
    t = f(np.zeros((1, d)))[0]
    L = (f(np.eye(d)) - t[None, :]).T
    return L, t


class Reduced:
    """the moment system restricted to rules with the symmetry group G of the rule.
    Unknowns: per orbit the coordinates of one representative node inside the fixed space of its stabiliser and one v (w = v^2 for every node of the orbit); every other node of the orbit is
    the image of the representative under a fixed group element, so every rule of the parametrisation is exactly symmetric.  A parameter is scaled by the square root of the orbit size, so that its
    Euclidean length is (for isometries exactly, otherwise nearly) the length of the motion of all nodes of the orbit.
    Equations: the moments of an orthonormal basis of the G-invariant polynomials (the composition with a symmetry is an orthogonal map on every block of the orthonormal basis of one total degree,
    so its fixed space per block is found from the averages over G of the basis at deterministic probe points by a singular value decomposition).  For a symmetric rule the full residual lies in
    this space and has the same Euclidean norm; the Jacobian needs only the representative nodes, so it has about M / |G| rows and (d + 1) N / |G| columns instead of M x (d + 1) N."""

    def __init__(self, domain, B, X, W, group):
        n, d = X.shape
        self.domain = domain
        self.B = B
        self.n = n
        self.d = d
        self.group = group
        self.maps = [linear_part(f, d) for f, _ in group]
        perms = np.array([idx for _, idx in group])
        # orbits: representative = smallest index; member j is reached from the representative by the first group element that maps it there
        rep_of = -np.ones(n, dtype=int)
        self.gidx = np.zeros(n, dtype=int)
        reps = []
        for i in range(n):
            if rep_of[i] >= 0:
                continue
            k = len(reps)
            reps.append(i)
            for gi in range(len(group)):
                j = int(perms[gi, i])
                if rep_of[j] < 0:
                    rep_of[j] = k
                    self.gidx[j] = gi
        self.orbit = rep_of
        self.reps = np.array(reps)
        self.size = np.bincount(rep_of).astype(float)
        self.scale = np.sqrt(self.size)
        no = len(reps)
        # tangent space of every representative: fixed space of the linear parts of its stabiliser, orthonormal basis U; base point = the mean of the images of the node under the stabiliser
        self.U = []
        base = np.zeros((no, d))
        for k, r in enumerate(reps):
            stab = [gi for gi in range(len(group)) if perms[gi, r] == r]
            P = sum(self.maps[gi][0] for gi in stab) / len(stab)
            u, s, _ = np.linalg.svd(P)
            self.U.append(u[:, :int((s > 0.5).sum())])
            base[k] = np.mean([group[gi][0](X[r:r + 1])[0] for gi in stab], axis=0)
        self.base = base
        self.offs = np.cumsum([0] + [U.shape[1] for U in self.U])
        self.ncoord = int(self.offs[-1])
        self.nvar = self.ncoord + no
        self.coord_index = np.concatenate([np.full(U.shape[1], k) for k, U in enumerate(self.U)]).astype(int)
        # the members per group element, for expanding the representatives to all nodes
        self.by_g = [np.flatnonzero(self.gidx == gi) for gi in range(len(group))]
        # the invariant basis: per block of total degree, an orthonormal basis of the fixed space
        deg = np.array([sum(t) for t in B.idx])
        self.blocks = []
        G = len(group)
        if G == 1:
            self.blocks.append((np.arange(len(deg)), None))
        else:
            dims = [int((deg == k).sum()) for k in range(B.n + 1)]
            count = 2 * int(np.ceil(max(dims) / G)) + 32
            Y = probe_points(domain, count, d)
            # Measure cancellation relative to the unprojected basis. For a
            # zero invariant block (e.g. odd degree with central inversion),
            # the group average consists only of floating-point roundoff.
            # A threshold relative to its largest singular value alone would
            # then count that noise as independent moment equations.
            columns = [np.flatnonzero(deg == k) for k in range(B.n + 1)]
            A = B(group[0][0](Y))
            scales = [np.linalg.norm(A[:, cols]) for cols in columns]
            for f, _ in group[1:]:
                A += B(f(Y))
            A /= G
            for k, (cols, scale) in enumerate(zip(columns, scales)):
                _, s, Vt = np.linalg.svd(A[:, cols], full_matrices=False)
                noise_floor = 64 * G * np.finfo(A.dtype).eps * scale
                rank = int((s > max(1e-9 * s[0], noise_floor)).sum())
                if rank == len(s) and len(s) < len(cols):
                    raise RuntimeError("too few probe points for the invariant basis of degree %d" % k)
                self.blocks.append((cols, Vt[:rank]))
        self.neq = sum(len(c) if Q is None else Q.shape[0] for c, Q in self.blocks)

    def reduce(self, r):
        """coefficients of a full moment vector in the invariant basis"""
        return np.concatenate([r[c] if Q is None else Q @ r[c] for c, Q in self.blocks])

    def to_invariant(self, Phi):
        """values of the invariant basis from values of the full basis (rows = points)"""
        return np.concatenate([Phi[:, c] if Q is None else Phi[:, c] @ Q.T for c, Q in self.blocks], axis=1)

    def start(self, W):
        """parameters of the representatives (base points, root of the mean weight of the orbit)"""
        v = np.sqrt(np.bincount(self.orbit, weights=W) / self.size)
        return np.concatenate([np.zeros(self.ncoord), v * self.scale])

    def reps_of(self, q):
        no = len(self.reps)
        xr = self.base.copy()
        a = q[:self.ncoord] / self.scale[self.coord_index]
        for k in range(no):
            if self.offs[k + 1] > self.offs[k]:
                xr[k] = xr[k] + self.U[k] @ a[self.offs[k]:self.offs[k + 1]]
        vr = q[self.ncoord:] / self.scale
        return xr, vr

    def expand(self, q):
        """all nodes and v of the rule with parameters q"""
        xr, vr = self.reps_of(q)
        X = np.empty((self.n, self.d))
        for gi, mem in enumerate(self.by_g):
            if len(mem):
                X[mem] = self.group[gi][0](xr[self.orbit[mem]])
        return X, vr[self.orbit]

    def residual(self, q):
        X, v = self.expand(q)
        return self.reduce(C.residual(self.B, X, v ** 2))

    def jacobian(self, q):
        """Jacobian of the invariant moments with respect to q, from the representatives only"""
        xr, vr = self.reps_of(q)
        no, d = xr.shape
        J = np.empty((self.neq, self.nvar))
        wr = self.size * vr ** 2
        fv = 2 * self.size * vr / self.scale
        D = [np.empty((no, self.neq)) for c in range(d)]
        # the basis is evaluated for a block of representatives at a time: for the cube at degree 71 (64,824 basis functions, 2658 representatives) the complex matrix of all of them would take several GB
        block = max(1, 4_000_000 // max(1, len(self.B.idx)))
        for a in range(0, no, block):
            sl = slice(a, min(no, a + block))
            J[:, self.ncoord + sl.start:self.ncoord + sl.stop] = (self.to_invariant(self.B(xr[sl])) * fv[sl, None]).T
            for c in range(d):
                Xc = xr[sl].astype(complex)
                Xc[:, c] += 1e-30j
                D[c][sl] = self.to_invariant(self.B(Xc).imag / 1e-30)
        for k in range(no):
            U = self.U[k]
            for e in range(U.shape[1]):
                col = sum(D[c][k] * U[c, e] for c in range(d))
                J[:, self.offs[k] + e] = col * (wr[k] / self.scale[k])
        return J

    def gradient(self, gx, gv):
        """gradient with respect to q of a function with gradient gx (nodes) and gv (v of every node)"""
        no = len(self.reps)
        # derivative of node j with respect to the representative: the linear part of its group element
        gr = np.zeros((no, self.d))
        for gi, mem in enumerate(self.by_g):
            if len(mem):
                np.add.at(gr, self.orbit[mem], gx[mem] @ self.maps[gi][0])
        out = np.empty(self.nvar)
        for k in range(no):
            if self.offs[k + 1] > self.offs[k]:
                out[self.offs[k]:self.offs[k + 1]] = (gr[k] @ self.U[k]) / self.scale[k]
        out[self.ncoord:] = np.bincount(self.orbit, weights=gv) / self.scale
        return out


class Linear:
    """projection onto the null space of J and minimum norm solutions of J dq = -r, three ways by size:
    svd   (at most dense_limit equations or unknowns): singular value decomposition, exact;
    gram  (at most gram_limit): Cholesky factorisation of the smaller of J J^T (equations x equations) and J^T J (unknowns x unknowns) with a tiny ridge, one factorisation for the projection and all corrections of a step;
    lsmr  (larger): matrix-free least squares, needs only the Jacobian itself and a few vectors (slow)."""

    def __init__(self, J, dense_limit, gram_limit, lsmr_iter):
        self.J = J
        m, nv = J.shape
        small = min(m, nv)
        self.mode = "svd" if small <= dense_limit else ("gram" if small <= gram_limit else "lsmr")
        self.lsmr_iter = lsmr_iter
        if self.mode == "svd":
            U, S, Vt = np.linalg.svd(J, full_matrices=False)
            rank = int((S > 1e-10 * S[0]).sum())
            self.U, self.S, self.Vt = U[:, :rank], S[:rank], Vt[:rank]
        elif self.mode == "gram":
            self.rows = m <= nv
            G = J @ J.T if self.rows else J.T @ J
            G[np.diag_indices(small)] += 1e-11 * float(np.trace(G)) / small
            self.cf = cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
        else:
            self.op = LinearOperator(J.shape, matvec=lambda x: J @ x, rmatvec=lambda y: J.T @ y, dtype=float)
            self.opT = LinearOperator((nv, m), matvec=lambda y: J.T @ y, rmatvec=lambda x: J @ x, dtype=float)

    def project(self, g):
        if self.mode == "svd":
            return g - self.Vt.T @ (self.Vt @ g)
        if self.mode == "gram":
            if self.rows:
                return g - self.J.T @ cho_solve(self.cf, self.J @ g, check_finite=False)
            return g - cho_solve(self.cf, self.J.T @ (self.J @ g), check_finite=False)
        y = lsmr(self.opT, g, atol=1e-14, btol=1e-14, conlim=1e10, maxiter=self.lsmr_iter)[0]
        return g - self.J.T @ y

    def solve(self, r):
        if self.mode == "svd":
            return -(self.Vt.T @ ((self.U.T @ r) / self.S))
        if self.mode == "gram":
            if self.rows:
                return -(self.J.T @ cho_solve(self.cf, r, check_finite=False))
            return -cho_solve(self.cf, self.J.T @ r, check_finite=False)
        return -lsmr(self.op, r, atol=1e-14, btol=1e-14, conlim=1e10, maxiter=self.lsmr_iter)[0]


def minimise(domain, degree, X, W, inside, lam=0.05, tau=0.1, max_iter=1000, time_limit=3000.0, dense_limit=600, gram_limit=12000, lsmr_iter=3000, B=None, log=None):
    if B is None:
        B = C.Basis(domain, degree, check_ortho=False)
    group = rule_group(domain, X, W)
    s0 = float(np.sum(W ** 2))

    def objective(Xq, vq):
        # Overflow in a rejected trial is not a finite objective value.
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(np.sum(vq ** 4)) / s0 + lam * penalty(domain, Xq, tau)[0]
        return value if np.isfinite(value) else np.inf

    t0 = time.time()
    f_start = objective(X, np.sqrt(W))
    total_iters = 0

    def say(text):
        if log is not None:
            log("%7.1f s  %s" % (time.time() - t0, text))

    def correct(R, q, lin=None, steps=4):
        """Gauss-Newton corrections onto the solution manifold (minimum norm steps)"""
        for _ in range(steps):
            if lin is None:
                step_lin = Linear(R.jacobian(q), dense_limit, gram_limit, lsmr_iter)
            else:
                step_lin = lin
            q = q + step_lin.solve(R.residual(q))
        return q

    def full_ok(R, q):
        Xq, vq = R.expand(q)
        r = float(np.linalg.norm(C.residual(B, Xq, vq ** 2)))
        return Xq, vq, r

    def descend(R, q):
        X, v = R.expand(q)
        fval = objective(X, v)
        step = 1.0
        stall = 0
        iters = 0
        for it in range(max_iter):
            if time.time() - t0 > time_limit:
                say("time limit")
                break
            iters = it + 1
            lin = Linear(R.jacobian(q), dense_limit, gram_limit, lsmr_iter)
            gx = lam * penalty(domain, X, tau)[1]
            g = R.gradient(gx, 4 * v ** 3 / s0)
            direction = -lin.project(g)
            gnorm = float(np.linalg.norm(direction))
            if gnorm < 1e-12:
                break
            direction = direction / gnorm
            accepted = False
            for _ in range(40):
                qq = q + step * direction * min(1.0, 1e3 * gnorm + 0.05)
                # a long trial step may throw nodes far outside, where the basis overflows; such a step fails the tests below and is halved
                with np.errstate(over="ignore", invalid="ignore"):
                    qq = correct(R, qq, lin)
                    Xq, vq, r_new = full_ok(R, qq)
                if not np.isfinite(r_new) or r_new >= 1e-13:
                    step *= 0.5
                    continue
                f_new = objective(Xq, vq)
                ok = f_new < fval and np.isfinite(f_new) and vq.min() > 0
                if ok and inside:
                    ok = inside_margin(domain, Xq) > 1e-12
                if ok:
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            gain = fval - f_new
            q, X, v, fval = qq, Xq, vq, f_new
            say("step %d: f %.8f, sum w^2 %.8f, distance to the boundary %.3e" % (iters, fval, float(np.sum(v ** 4)), inside_margin(domain, X)))
            step = min(step * 1.5, 1.0)
            stall = stall + 1 if gain < 1e-10 * abs(fval) else 0
            if stall >= 4:
                break
        return q, X, v, fval, iters

    R = Reduced(domain, B, X, W, group)
    say("symmetry group of order %d, %d orbits, %d unknowns, %d invariant equations" % (len(group), len(R.reps), R.nvar, R.neq))
    q = correct(R, R.start(W), steps=3)
    Xq, vq, r0 = full_ok(R, q)
    say("exactly symmetric start, residual %.1e" % r0)
    if r0 < 1e-13 and vq.min() > 0 and (not inside or inside_margin(domain, Xq) > 1e-12):
        q, X, v, fval, iters = descend(R, q)
        total_iters += iters
    else:
        v = np.sqrt(W)
        fval = f_start
    # the minimum often has more symmetry than the start: when the nodes are within 1e-4 of a larger group, make them exactly symmetric, correct onto the solution manifold and go on
    for _ in range(3):
        if total_iters == 0:
            break
        bigger = rule_group(domain, X, v ** 2, tol=1e-4)
        if len(bigger) <= len(group):
            break
        Xs, Ws = symmetrize(X, v ** 2, bigger)
        Rb = Reduced(domain, B, Xs, Ws, bigger)
        qb = correct(Rb, Rb.start(Ws), steps=8)
        Xb, vb, rb = full_ok(Rb, qb)
        f_s = objective(Xb, vb)
        ok = rb < 1e-13 and f_s <= fval + 1e-6 * abs(fval) and vb.min() > 0 and len(rule_group(domain, Xb, vb ** 2, tol=1e-9)) >= len(bigger)
        if ok and inside:
            ok = inside_margin(domain, Xb) > 1e-12
        if not ok:
            break
        group = bigger
        say("larger symmetry group of order %d" % len(group))
        qb, X, v, fval, iters = descend(Rb, qb)
        total_iters += iters
    W = v ** 2
    return X, W, f_start, fval, len(group), total_iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rule")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--lambda", dest="lam", type=float, default=0.05, help="weight of the penalty for nodes outside, in units of the starting sum of w^2")
    ap.add_argument("--tau", type=float, default=0.1, help="length scale of the penalty exp(a / tau) - 1 - a / tau, a the barycentric distance outside a face")
    ap.add_argument("--max-vars", type=int, default=40000, help="skip rules with more unknowns than this after the symmetry reduction (about (d + 1) N / |G|; the dense Jacobian needs (equations x unknowns) x 8 bytes)")
    ap.add_argument("--verbose", action="store_true", help="print the progress of the descent")
    ap.add_argument("--dense-limit", type=int, default=600, help="systems with at most this many equations or unknowns (the smaller of the two) use the singular value decomposition")
    ap.add_argument("--gram-limit", type=int, default=12000, help="systems up to this size use a Cholesky factorisation of J J^T or J^T J (memory: size squared x 8 bytes), larger ones LSMR")
    ap.add_argument("--lsmr-iter", type=int, default=3000, help="iteration limit of every LSMR solve")
    ap.add_argument("--allow-closer", action="store_true", help="with --write: also write a PI rule whose smallest distance to the boundary became smaller (the penalty only punishes outer nodes, so the descent may move inner nodes onto the boundary)")
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--time-limit", type=float, default=3000.0)
    a = ap.parse_args()
    with open(a.rule, encoding="utf-8-sig") as fh:
        rule = unpack_rule(json.load(fh))
    domain = rule["domain"]
    X = np.array(rule["nodes"], float)
    W = np.array(rule["weights"], float)
    n, d = X.shape
    unknowns = (d + 1) * n // len(rule_group(domain, X, W))
    if unknowns > a.max_vars:
        print("%s: about %d unknowns after the symmetry reduction, skipped" % (rule["id"], unknowns))
        return
    inside = rule.get("quality") == "PI"
    m0 = inside_margin(domain, X)
    B = C.Basis(domain, rule["degree"], check_ortho=False)
    log = (lambda text: print(text, flush=True)) if a.verbose else None
    X1, W1, f0, f1, ng, iters = minimise(domain, rule["degree"], X, W, inside, a.lam, a.tau, a.max_iter, a.time_limit, a.dense_limit, a.gram_limit, a.lsmr_iter, B=B, log=log)
    r1 = float(np.max(np.abs(C.residual(B, X1, W1))))
    m1 = inside_margin(domain, X1)
    out0 = int((face_distances(domain, X).min(axis=1) < 0).sum())
    out1 = int((face_distances(domain, X1).min(axis=1) < 0).sum())
    print("%s: f %.5f -> %.5f; sum w^2 %.6f -> %.6f (%.1f%%), distance to the boundary %.3e -> %.3e, nodes outside %d -> %d, min weight %.3e -> %.3e, symmetry group of order %d, residual %.1e, %d steps" % (
        rule["id"], f0, f1, np.sum(W ** 2), np.sum(W1 ** 2), 100 * (np.sum(W1 ** 2) / np.sum(W ** 2) - 1), m0, m1, out0, out1, W.min(), W1.min(), ng, r1, iters))
    if a.write and inside and m1 < 0.99 * m0 and not a.allow_closer:
        print("not written: the distance to the boundary of the PI rule became smaller (%.3e -> %.3e); use --allow-closer to write it anyway" % (m0, m1))
        return
    if a.write and f1 < f0 * (1 - 1e-6) and r1 < 1e-12:
        rule["nodes"] = X1.tolist()
        rule["weights"] = W1.tolist()
        rule["residual_reported"] = r1
        if SENTENCE not in rule.get("method", ""):
            rule["method"] = rule.get("method", "") + SENTENCE
        old_check = rule.get("numerical_check")
        if old_check is not None:
            cert = C.certificate(domain, rule["degree"], X1, W1)
            old_check.update({"res": float(cert["resid"]), "sigma": float(cert["sigma"]), "h": float(cert["h"]), "rad": float(cert["radius"]), "cert": bool(cert["certified"]),
                              "inside": bool(cert["inside"])})
        with open(a.rule, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(dumps_rule(rule))
        print("written; make the interval proof again: python tools/verify_rigorous.py --strict %s --save" % a.rule)


if __name__ == "__main__":
    main()
