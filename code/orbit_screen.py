"""Count orbit types of every finite symmetry group and list the smallest node count with enough parameters."""
import itertools, random, sys
import numpy as np

CUBE = []
for p in itertools.permutations(range(4)):
    for s in itertools.product((1, -1), repeat=4):
        A = np.zeros((4, 4), int)
        for i in range(4):
            A[i, p[i]] = s[i]
        CUBE.append(A)
L = np.vstack((-np.ones(4), np.eye(4))).astype(int)


def mats(simplex):
    if not simplex:
        return CUBE
    out = []
    for p in itertools.permutations(range(5)):
        A = np.zeros((5, 5), int)
        for i in range(5):
            A[i, p[i]] = 1
        out.append(A)
    return out


def table(E):
    key = {e.tobytes(): i for i, e in enumerate(E)}
    n = len(E)
    mul = np.array([[key[(a @ b).tobytes()] for b in E] for a in E])
    return mul


def closure(mul, gens, identity):
    G = {identity}
    frontier = [identity]
    while frontier:
        a = frontier.pop()
        for g in gens:
            b = int(mul[g, a])
            if b not in G:
                G.add(b)
                frontier.append(b)
    return frozenset(G)


def subgroups(E, mul):
    n = len(E)
    identity = next(i for i, e in enumerate(E) if np.array_equal(e, np.eye(len(e))))
    inv = [int(np.where(mul[i] == identity)[0][0]) for i in range(n)]
    seen = {}
    classes = []

    def add(G):
        if G in seen:
            return False
        for g in range(n):
            seen[frozenset(int(mul[mul[g, a], inv[g]]) for a in G)] = 1
        return True

    add(frozenset([identity]))
    classes.append((frozenset([identity]), ()))
    queue = [classes[0]]
    while queue:
        G, gens = queue.pop()
        for g in range(n):
            if g not in G:
                H = closure(mul, gens + (g,), identity)
                if H not in seen and add(H):
                    classes.append((H, gens + (g,)))
                    queue.append(classes[-1])
    return classes, identity


def monomials(simplex, d):
    if simplex:
        return [e for e in itertools.product(range(d + 1), repeat=5) if sum(e) == d]
    return [e for e in itertools.product(range(d + 1), repeat=4) if sum(e) <= d]


def traces(E, mon):
    M = np.array(mon)
    out = []
    for A in E:
        perm = np.abs(A).argmax(1)
        sign = A.sum(1)
        image = np.zeros_like(M)
        image[:, perm] = M
        fixed = (image == M).all(1)
        s = np.prod(np.where((M[fixed] % 2 == 1) & (sign[None, :] < 0), -1, 1), axis=1)
        out.append(s.sum())
    return np.array(out)


def rank(rows, dim):
    if not len(rows):
        return dim
    return dim - np.linalg.matrix_rank(rows)


def types(simplex, E, G):
    """Isotropy types of the group: (parameters, orbit size), one entry per conjugacy class of fixed spaces."""
    dim = 5 if simplex else 4
    G = list(G)
    rng = np.random.default_rng(1)

    def fix_basis(stab):
        rows = np.vstack([E[g] - np.eye(dim) for g in stab])
        u, s, vt = np.linalg.svd(rows)
        r = int((s > 1e-8).sum())
        return vt[r:].T

    spaces = {}
    full = np.eye(dim)

    def stabilizer(B):
        x = B @ rng.normal(size=B.shape[1])
        return frozenset(g for g in G if np.abs(E[g] @ x - x).max() < 1e-8)

    start = stabilizer(full)
    frontier = [start]
    spaces[start] = full
    singles = [fix_basis([g]) for g in G]
    singles = [B for B in singles if B.shape[1]]
    for B in singles:
        H = stabilizer(B)
        if H not in spaces:
            spaces[H] = fix_basis(H)
            frontier.append(H)
    while frontier:
        H = frontier.pop()
        for g in G:
            if g not in H:
                B = fix_basis(list(H) + [g])
                if B.shape[1]:
                    K = stabilizer(B)
                    if K not in spaces:
                        spaces[K] = fix_basis(K)
                        frontier.append(K)
    out = []
    done = []
    for H, B in spaces.items():
        P = B @ B.T
        if any(np.abs(P - Q).max() < 1e-8 for Q in done):
            continue
        for g in G:
            done.append(E[g] @ P @ E[g].T)
        k = B.shape[1] - (1 if simplex else 0)
        if simplex and k < 0:
            continue
        out.append((k, len(G) // len(H), H))
    return out


def smallest(tp, m, limit):
    """Fewest nodes below limit with sum of parameters >= m."""
    best = [10 ** 9] * (m + 1)
    pick = [None] * (m + 1)
    best[0] = 0
    pick[0] = ()
    for i, (k, size, H) in enumerate(tp):
        if k == 0:
            continue
        for p in range(1, m + 1):
            q = max(p - k, 0)
            if best[q] + size < best[p]:
                best[p] = best[q] + size
                pick[p] = pick[q] + (i,)
    fixed = [size for k, size, H in tp if k == 0]
    extra = 0
    return best[m], pick[m], fixed


if __name__ == "__main__":
    pass
