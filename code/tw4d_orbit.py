"""Theoretical-weight rules on the tesseract and pentatope with mixed orbit types of a finite group.

Orbit types are the fixed spaces of the group; in angle coordinates (cube: x = cos(theta), simplex:
lambda = u^2/|u|^2) each is linear, z = z0 + T t. A mix of types is chosen such that the generic Jacobian
has full row rank, then the moment equations are solved by Levenberg-Marquardt from random starts.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import itertools
import json
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tw4d_lm as base
import orbit_screen as osc


class Group:
    def __init__(self, domain, matrices):
        """matrices: integer matrices on x (cube, 4x4) or permutations of barycentric coordinates (5x5)."""
        self.domain = domain
        self.simplex = domain == "pentatope"
        self.mats = [np.array(a, int) for a in matrices]
        self.order = len(self.mats)
        self.types = self.orbit_types()

    def affine(self, P):
        if not self.simplex:
            return P.astype(float), np.zeros(4)
        lin = np.vstack((-np.ones(4), np.eye(4)))
        c = np.array([1.0, 0, 0, 0, 0])
        return (P @ lin)[1:], (P @ c)[1:]

    def orbit_types(self):
        E = {i: a for i, a in enumerate(self.mats)}
        out = []
        for k, size, H in osc.types(self.simplex, E, frozenset(E)):
            T, z0 = self.parametrize([E[h] for h in H])
            if T is None:
                continue
            # coset representatives: distinct images of a random point of the fixed space
            x = self.point(T, z0, np.random.default_rng(3))
            maps = []
            images = []
            for P in self.mats:
                A, b = self.affine(P)
                y = A @ x + b
                if not any(np.abs(y - q).max() < 1e-9 for q in images):
                    images.append(y)
                    maps.append((A, b))
            assert len(maps) == size, (len(maps), size)
            out.append(dict(T=T, z0=z0, k=T.shape[1], size=size, maps=maps))
        out.sort(key=lambda t: (t["k"], t["size"]))
        return out

    def point(self, T, z0, rng):
        if self.simplex:
            u = T @ rng.uniform(0.3, 1.5, T.shape[1])
            return (u * u / (u @ u))[1:]
        return np.cos(z0 + T @ rng.uniform(0.2, 2.9, T.shape[1]))

    def parametrize(self, stab):
        if self.simplex:
            # equal barycentric coordinates
            label = list(range(5))
            for P in stab:
                for i in range(5):
                    j = int(np.argmax(P[i]))
                    a, b = label[i], label[j]
                    label = [a if v == b else v for v in label]
            names = sorted(set(label))
            T = np.zeros((5, len(names)))
            for i in range(5):
                T[i, names.index(label[i])] = 1
            return T, np.zeros(5)
        # x_i = s x_j, or x_i = 0
        parent = list(range(4))
        sign = [1] * 4
        zero = [False] * 4

        def find(i):
            if parent[i] == i:
                return i, 1
            r, s = find(parent[i])
            parent[i] = r
            sign[i] *= s
            return r, sign[i]

        for A in stab:
            for i in range(4):
                j = int(np.argmax(np.abs(A[i])))
                s = int(A[i, j])
                ri, si = find(i)
                rj, sj = find(j)
                if ri == rj:
                    if si != s * sj:
                        zero[ri] = True
                else:
                    parent[rj] = ri
                    sign[rj] = si * s * sj
                    zero[ri] = zero[ri] or zero[rj]
        roots = []
        for i in range(4):
            r, s = find(i)
            if not zero[r] and r not in roots:
                roots.append(r)
        T = np.zeros((4, len(roots)))
        z0 = np.zeros(4)
        for i in range(4):
            r, s = find(i)
            if zero[r]:
                z0[i] = np.pi / 2
            else:
                T[i, roots.index(r)] = s
                z0[i] = 0 if s > 0 else np.pi
        return T, z0


class Mixed:
    def __init__(self, group, degree):
        self.G = group
        self.P = base.Problem(group.domain, degree, "1")
        self.d = degree
        M = len(self.P.E)
        if group.order > 1:
            rng = np.random.default_rng(12345)
            S = np.zeros((2 * M, M))
            y = rng.dirichlet(np.ones(5), 2 * M)[:, 1:] if group.simplex else rng.uniform(-1, 1, (2 * M, 4))
            for Q in group.mats:
                A, b = group.affine(Q)
                S += self.P.basis_values(y @ A.T + b)
            _, sv, vt = np.linalg.svd(S / group.order, full_matrices=False)
            keep = vt[sv > sv[0] * 1e-9].T[1:]
            u, sv, _ = np.linalg.svd(keep, full_matrices=False)
            self.P.U = u[:, sv > 1e-8]
        self.m = M - 1 if self.P.U is None else self.P.U.shape[1]

    def set_mix(self, mix):
        """mix: list of type indices, one per orbit."""
        self.mix = list(mix)
        types = [self.G.types[i] for i in self.mix]
        self.size = np.array([t["size"] for t in types], float)
        self.nodes = int(self.size.sum())
        nz = 5 if self.G.simplex else 4
        n = len(types)
        self.n = n
        self.nz = nz
        self.npar = sum(t["k"] for t in types) + (sum(1 for t in types) if False else 0)
        kmax = [t["T"].shape[1] for t in types]
        self.T = np.zeros((n * nz, sum(kmax)))
        self.z0 = np.zeros((n, nz))
        c = 0
        for i, t in enumerate(types):
            self.T[i * nz:(i + 1) * nz, c:c + kmax[i]] = t["T"]
            self.z0[i] = t["z0"]
            c += kmax[i]
        self.ncol = c

    def z(self, t):
        return self.z0 + (self.T @ t).reshape(self.n, self.nz)

    def system(self, t, jac=True):
        x, rho, dx, drho = self.P.geometry(self.z(t))
        V, dV = self.P.values(x, jac)
        V = self.P.project(V)
        total = self.size @ rho
        r = (self.size * rho) @ V / total
        if not jac:
            return r
        G = np.einsum("imk,ikl->lim", dV, dx)
        out = np.empty((self.nz, self.n, V.shape[1]))
        for l in range(self.nz):
            H = self.P.project(G[l])
            out[l] = (self.size / total)[:, None] * (rho[:, None] * H + drho[:, l, None] * (V - r))
        J = out.transpose(2, 1, 0).reshape(V.shape[1], self.n * self.nz)
        return r, J @ self.T

    def start(self, rng):
        k = self.T.shape[1]
        if self.G.simplex:
            return rng.normal(size=k)
        return rng.uniform(0, np.pi, size=k)

    radius = 0.3

    def solve(self, t, maxit=1500, deadline=1e18, verbose=False):
        r, J = self.system(t)
        cost = r @ r
        mu = 1e-3 * np.max(np.einsum("ij,ij->i", J, J))
        history = []
        tall = J.shape[0] > J.shape[1]
        for it in range(maxit):
            A = J.T @ J if tall else J @ J.T
            g = J.T @ r if tall else None
            while True:
                ct = np.inf
                try:
                    c = cho_factor(A + mu * np.eye(len(A)), check_finite=False)
                    if tall:
                        step = -cho_solve(c, g, check_finite=False)
                    else:
                        step = -(J.T @ cho_solve(c, r, check_finite=False))
                    if np.abs(step).max() < self.radius * 1.5:
                        trial = t + step
                        rt = self.system(trial, False)
                        ct = rt @ rt
                        lin = r + J @ step
                        gain = (cost - ct) / max(cost - lin @ lin, 1e-300)
                except np.linalg.LinAlgError:
                    pass
                if ct < cost:
                    t = trial
                    if gain > 0.6:
                        mu /= 4
                    elif gain < 0.2:
                        mu *= 2
                    mu = max(mu, 1e-13)
                    break
                mu = mu * 4
                if mu > 1e9:
                    return t, np.sqrt(cost)
            r, J = self.system(t)
            cost = r @ r
            history.append(cost)
            if verbose and it % 50 == 0:
                print("  it", it, np.sqrt(cost), flush=True)
            if cost < 1e-22:
                break
            if it > 150 and cost > 0.7 * history[-100]:
                break
            if it > 300 and cost > 1e-8 and cost > 0.3 * history[-200]:
                break
            if time.time() > deadline:
                break
        if cost < 1e-14:
            for _ in range(5):
                r, J = self.system(t)
                trial = t - np.linalg.lstsq(J, r, rcond=1e-12)[0]
                rt = self.system(trial, False)
                if rt @ rt >= r @ r:
                    break
                t = trial
        return t, np.linalg.norm(self.system(t, False))

    def rule(self, t):
        x = self.P.geometry(self.z(t))[0]
        nodes = []
        for i, k in enumerate(self.mix):
            for A, b in self.G.types[k]["maps"]:
                nodes.append(A @ x[i] + b)
        nodes = np.array(nodes) + 0.0
        if self.G.simplex:
            lam = np.c_[1 - nodes.sum(1), nodes]
            dens = np.sqrt(np.prod(np.maximum(lam, 0), axis=1))
            volume = 1 / 24
        else:
            dens = np.prod(np.sqrt(np.maximum(1 - nodes * nodes, 0)), axis=1)
            volume = 16.0
        return nodes, volume * dens / dens.sum()

    def columns(self, rng):
        """Jacobian columns (at the exact moments) of one random orbit of every type."""
        out = []
        for i, ty in enumerate(self.G.types):
            if ty["k"] == 0:
                x = self.G.point(ty["T"], ty["z0"], rng)[None]
                v = self.P.project(self.P.basis_values(x))[0]
                out.append(v[:, None])
                continue
            self.set_mix([i])
            t = self.start(rng)
            x, rho, dx, drho = self.P.geometry(self.z(t))
            V, dV = self.P.values(x, True)
            V = self.P.project(V)[0]
            C = []
            for l in range(self.nz):
                g = np.einsum("imk,ik->im", dV, dx[:, :, l])
                C.append(rho[0] * self.P.project(g)[0] + drho[0, l] * V)
            C = np.array(C).T @ ty["T"]
            out.append(C / max(np.linalg.norm(C), 1e-300))
        return out


def full_mix(M, limit, trials, rng, verbose=False, collect=None, spread=0.6):
    """Randomized greedy search for the mix with the fewest nodes and full generic rank."""
    types = M.G.types
    pool = [M.columns(rng) for _ in range(3)]
    best = None
    for trial in range(trials):
        Q = np.zeros((M.m, 0))
        mix = []
        nodes = 0
        used = set()
        noise = 0.0 if trial == 0 else spread
        while Q.shape[1] < M.m and nodes < limit:
            cand = None
            count = {i: mix.count(i) for i in set(mix)}
            for i, ty in enumerate(types):
                if ty["k"] == 0 and i in used:
                    continue
                C = pool[(count.get(i, 0) + trial) % 3][i]
                if count.get(i, 0) >= 3:
                    C = M.columns(rng)[i]
                R = C - Q @ (Q.T @ C)
                R -= Q @ (Q.T @ R)
                u, s, _ = np.linalg.svd(R, full_matrices=False)
                gain = int((s > 1e-7).sum())
                if not gain:
                    continue
                score = gain / ty["size"] * np.exp(noise * rng.standard_normal())
                if cand is None or score > cand[0]:
                    cand = (score, i, u[:, s > 1e-7])
            if cand is None:
                break
            _, i, u = cand
            u = u - Q @ (Q.T @ u)
            u = np.linalg.qr(u)[0]
            Q = np.hstack((Q, u))
            mix.append(i)
            used.add(i)
            nodes += types[i]["size"]
        if Q.shape[1] < M.m:
            continue

        def ranked(mx):
            M.set_mix(mx)
            t = M.start(rng)
            r, J = M.system(t)
            x, rho, dx, drho = M.P.geometry(M.z(t))
            V, dV = M.P.values(x, True)
            V = M.P.project(V)
            cols = []
            G = np.einsum("imk,ikl->lim", dV, dx)
            out = np.empty((M.nz, M.n, V.shape[1]))
            for l in range(M.nz):
                out[l] = rho[:, None] * M.P.project(G[l]) + drho[:, l, None] * V
            A = out.transpose(2, 1, 0).reshape(V.shape[1], -1) @ M.T
            const = [i for i, k in enumerate(mx) if types[k]["k"] == 0]
            if const:
                A = np.hstack((A, V[const].T))
            A = A / np.maximum(np.linalg.norm(A, axis=0), 1e-300)
            s = np.linalg.svd(A, compute_uv=False)
            return int((s > 1e-8).sum()) >= M.m

        # prune redundant orbits, largest first
        for i in sorted(set(mix), key=lambda i: -types[i]["size"]):
            while i in mix:
                smaller = list(mix)
                smaller.remove(i)
                if smaller and ranked(smaller):
                    mix = smaller
                else:
                    break
        n = sum(types[i]["size"] for i in mix)
        if collect is not None:
            if n < limit and tuple(sorted(mix)) not in collect and ranked(mix):
                collect[tuple(sorted(mix))] = n
            continue
        if n < limit and (best is None or n < best[0]) and ranked(mix):
            best = (n, sorted(mix))
            limit = n
            if verbose:
                print("   mix", n, flush=True)
    return best


def text_of(P):
    """Compact name of a matrix: images of the coordinates, 1-based, negative for a sign change."""
    return ",".join(str(int(np.argmax(np.abs(r)) + 1) * int(r.sum())) for r in P)


def matrix_of(text):
    v = [int(s) for s in text.split(",")]
    P = np.zeros((len(v), len(v)), int)
    for i, j in enumerate(v):
        P[i, abs(j) - 1] = 1 if j > 0 else -1
    return P


def closure(gens, simplex):
    """All elements of the generated group, in the order used to number the orbit types."""
    everything = osc.mats(simplex)
    found = {np.eye(5 if simplex else 4, dtype=int).tobytes()}
    frontier = [np.eye(5 if simplex else 4, dtype=int)]
    while frontier:
        a = frontier.pop()
        for g in gens:
            b = g @ a
            if b.tobytes() not in found:
                found.add(b.tobytes())
                frontier.append(b)
    return [m for m in everything if m.astype(int).tobytes() in found]


def generators(matrices, simplex):
    gens = []
    have = 1
    for m in matrices:
        n = len(closure(gens + [m], simplex))
        if n > have:
            gens.append(m)
            have = n
    return gens


def attempt(M, mix, seed, deadline, maxit=1500):
    """One random start; returns (nodes, weights) of a valid rule, else the residual."""
    M.set_mix(mix)
    rng = np.random.default_rng(seed)
    t, res = M.solve(M.start(rng), maxit=maxit, deadline=deadline)
    if res >= 1e-10:
        return None, res
    x, w = M.rule(t)
    err, wmin, margin = base.check(M.G.domain, M.d, x, w)
    dist = np.linalg.norm(x[:, None] - x[None], axis=2)[np.triu_indices(len(x), 1)].min()
    if err < 1e-12 and wmin > 1e-9 and margin > 1e-9 and dist > 1e-5:
        return (x, w, err, wmin, margin, dist), res
    return None, -res


def save(out, M, mix, seed, x, w):
    gens = ";".join(text_of(g) for g in generators(M.G.mats, M.G.simplex))
    command = (f"python code/tw4d_orbit.py {M.G.domain} {M.d} --generators=\"{gens}\" "
               f"--mix {','.join(map(str, mix))} --seed {seed} --seeds 1 --out results")
    method = ("Levenberg-Marquardt on moments in an orthonormal basis, weights fixed to the theoretical weights, "
              f"nodes in orbits of a group of order {M.G.order} including orbits on its fixed spaces "
              "(angle coordinates), random start.")
    path = base.write(out, M.G.domain, M.d, x, w, seed, command, method)
    text = path.read_text(encoding="utf8").replace("code/tw4d_lm.py", "code/tw4d_orbit.py")
    path.write_text(text, encoding="utf8")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=("tesseract", "pentatope"))
    p.add_argument("degree", type=int)
    p.add_argument("--generators", required=True)
    p.add_argument("--mix", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    simplex = a.domain == "pentatope"
    G = Group(a.domain, closure([matrix_of(s) for s in a.generators.split(";")], simplex))
    M = Mixed(G, a.degree)
    mix = [int(s) for s in a.mix.split(",")]
    for seed in range(a.seed, a.seed + a.seeds):
        found, res = attempt(M, mix, seed, 1e18)
        print("seed", seed, "residual", abs(res), flush=True)
        if found:
            print("WROTE", save(a.out, M, mix, seed, found[0], found[1]))
            return


if __name__ == "__main__":
    main()
