"""Equal-weight triangle rules (family equal_weights) for high degrees, C3-symmetric orbits.

Unknowns: one pair of angles (a, b) per orbit, lambda = (cos a, sin a cos b, sin a sin b)^2, so the nodes stay
inside the triangle without bounds. Every weight is (1/2)/N. Equations: all orthonormal Dubiner moments
(except the constant) vanish; the Jacobian is built by complex step per Dubiner row block and the damped step is
solved from the normal equations.

Start (deterministic): centroids of the m^2 sub-triangles of the m-fold subdivision (uniform density, D3 lattice),
grouped into C3 orbits. A degree needs a minimal m; smaller m does not converge.

Usage: python code/equal_weights_triangle_sym.py --degree 25 --m 30 --out /tmp/eqw
"""
import argparse, json, math, os, sys, time
import numpy as np
from simplex_fixed_kernels import dubiner_blocks,dubiner_blocks_fast

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))


def dubiner_rows(lam, d):
    """Yield blocks of orthonormal Dubiner moments rows phi_ij (i + j <= d, (0,0) excluded) at lam (N,3)."""
    l1 = lam[:, 0]
    s = 1 - l1
    xi = (lam[:, 1] - lam[:, 2]) / s
    t = 1 - 2 * s
    Pm = np.ones_like(xi)
    P = xi.copy()
    spow = np.ones_like(xi)
    for i in range(d + 1):
        if i >= 2:
            Pn = ((2 * i - 1) * xi * P - (i - 1) * Pm) / i
            Pm, P = P, Pn
            Pi = P
        elif i == 0:
            Pi = np.ones_like(xi)
        else:
            Pi = xi
        base = Pi * spow
        a = 2 * i + 1
        nj = d - i + 1
        J = np.empty((nj,) + base.shape, dtype=base.dtype)
        J[0] = 1
        if nj > 1:
            J[1] = (a + 1) + (a + 2) * (t - 1) / 2
        for n in range(1, nj - 1):
            A = 2 * (n + 1) * (n + a + 1) * (2 * n + a)
            B = (2 * n + a + 1) * ((2 * n + a + 2) * (2 * n + a) * t + a * a)
            C = 2 * (n + a) * n * (2 * n + a + 2)
            J[n + 1] = (B * J[n] - C * J[n - 1]) / A
        c = np.sqrt((2 * i + 1) * (i + np.arange(nj) + 1.0))[:, None]
        R = J * base[None] * c
        if i == 0:
            R = R[1:]
        yield R
        spow = spow * s


MIRROR_B = math.pi / 4  # an orbit on a symmetry axis has b = pi/4 exactly and keeps it (3 nodes instead of 6)


def slot_weights(par):
    """(O, 6) multiplicity of the six node slots of every orbit: 1 1 1 1 1 1, or 1 1 1 0 0 0 on a mirror axis."""
    w = np.ones((len(par), 6))
    w[np.real(par[:, 1]) == MIRROR_B, 3:] = 0.0
    return w


def build(par, cent):
    """Six slots per orbit: the three cyclic images of the node and of its mirror image (l2 and l3 exchanged)."""
    a, b = par[:, 0], par[:, 1]
    u = np.stack([np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)], 1)
    lam = u * u
    um = lam[:, [0, 2, 1]]
    both = [np.stack([np.roll(x, k, axis=1) for k in range(3)], 1) for x in (lam, um)]
    out = np.concatenate(both, axis=1).reshape(-1, 3)
    return out


def used_nodes(par, cent):
    """The real nodes (slots with weight 1) plus the centroid."""
    lam = build(par, cent)
    w = slot_weights(par).reshape(-1)
    lam = lam[w > 0]
    if cent:
        lam = np.vstack([lam, np.full((1, 3), 1 / 3, dtype=lam.dtype)])
    return lam


def count_nodes(par, cent):
    return int(slot_weights(par).sum()) + (1 if cent else 0)


CHUNK = 1500  # orbits per block


def _residual(p, d, cent):
    O = len(p) // 2
    par = p.reshape(2, O).T
    N = count_nodes(par, cent)
    r = None
    for lo in range(0, O, CHUNK):
        lam = build(par[lo:lo + CHUNK], False)
        w = slot_weights(par[lo:lo + CHUNK]).reshape(-1)
        part = dubiner_blocks(lam,w,d,len(lam))[:,0] if dubiner_blocks_fast is not None else np.concatenate([(R * w).sum(1) for R in dubiner_rows(lam, d)])
        r = part if r is None else r + part
    if cent:
        r = r + (dubiner_blocks(np.full((1,3),1/3),np.ones(1),d,1)[:,0] if dubiner_blocks_fast is not None else np.concatenate([R.sum(1) for R in dubiner_rows(np.full((1, 3), 1 / 3), d)]))
    return r / N


def _jac_block(par, d, N):
    """Columns (2 per orbit: a block then b block) of J for the orbits in par, all moment rows."""
    O = len(par)
    h = 1e-30
    pa = par.astype(complex); pa[:, 0] += 1j * h
    pb = par.astype(complex); pb[:, 1] += 1j * h
    la, lb = build(pa, False), build(pb, False)
    w = slot_weights(par).reshape(-1)
    free = (par[:, 1] != MIRROR_B).astype(float)  # a mirror orbit keeps b = pi/4
    if dubiner_blocks_fast is not None:
        return dubiner_blocks(la,w,d,6,True)/h/N,dubiner_blocks(lb,w,d,6,True)/h/N*free
    Ja, Jb = [], []
    for Ra, Rb in zip(dubiner_rows(la, d), dubiner_rows(lb, d)):
        Ja.append((Ra.imag / h * w).reshape(len(Ra), O, 6).sum(2) / N)
        Jb.append((Rb.imag / h * w).reshape(len(Rb), O, 6).sum(2) / N * free)
    return np.vstack(Ja), np.vstack(Jb)


NPROC = int(os.environ.get("EQW_PROCS", "1"))


def _split(O):
    """Block starts, dealt out to the worker processes."""
    starts = list(range(0, O, CHUNK))
    return [starts[i::NPROC] for i in range(NPROC) if starts[i::NPROC]]


def _gram_work(args):
    par, d, N, starts = args
    G = None
    for lo in starts:
        Ja, Jb = _jac_block(par[lo:lo + CHUNK], d, N)
        g = Ja @ Ja.T + Jb @ Jb.T
        G = g if G is None else G + g
    return G


def _jt_work(args):
    par, d, N, starts, y = args
    res = []
    for lo in starts:
        Ja, Jb = _jac_block(par[lo:lo + CHUNK], d, N)
        res.append((lo, Ja.T @ y, Jb.T @ y))
    return res


def _map(fn, jobs):
    if NPROC == 1:
        return [fn(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(NPROC) as pool:
        return pool.map(fn, jobs)


def gram(p, d, cent):
    """J J^T accumulated over orbit blocks (in NPROC processes); J itself is never stored whole."""
    O = len(p) // 2
    par = p.reshape(2, O).T
    N = count_nodes(par, cent)
    parts = _map(_gram_work, [(par, d, N, st) for st in _split(O)])
    return sum(parts[1:], parts[0])


def jt_times(p, d, cent, y):
    """J^T y, again blockwise."""
    O = len(p) // 2
    par = p.reshape(2, O).T
    N = count_nodes(par, cent)
    out = np.zeros(2 * O)
    for res in _map(_jt_work, [(par, d, N, st, y) for st in _split(O)]):
        for lo, ga, gb in res:
            hi = min(lo + CHUNK, O)
            out[lo:hi] = ga
            out[O + lo:O + hi] = gb
    return out


def lm(p, d, cent, it=400, tol=1e-13, log=True, stall=60, checkpoint=None):
    """Damped step dx = -J^T (J J^T + lam I)^-1 r (Cholesky); the system is underdetermined."""
    r = _residual(p, d, cent)
    lam = 1e-3  # relative to the mean diagonal of J J^T
    t0 = time.time()
    best = np.abs(r).max(); since = 0
    for k in range(it):
        m = np.abs(r).max()
        if log:
            print(k, "res %.3e lam %.1e t %d" % (m, lam, time.time() - t0), flush=True)
        if m < tol:
            break
        if m < best * 0.9: best, since = m, 0
        else: since += 1
        if since >= stall: break
        G = gram(p, d, cent)
        scale = np.trace(G) / len(G)
        ok = False
        for _ in range(30):
            try:
                L = np.linalg.cholesky(G + lam * scale * np.eye(len(G)))
                y = np.linalg.solve(L.T, np.linalg.solve(L, r))
            except np.linalg.LinAlgError:
                lam *= 4; continue
            pn = p - jt_times(p, d, cent, y)
            rn = _residual(pn, d, cent)
            if rn @ rn < r @ r:
                p, r = pn, rn
                lam = max(lam / 4, 1e-16); ok = True
                if checkpoint:
                    np.save(checkpoint, p)
                break
            lam *= 4
        if not ok:
            break
    return p, r


def _js_work(args):
    par, d, N, starts, sa, sb = args
    out = 0
    for lo in starts:
        hi = min(lo + CHUNK, len(par))
        Ja, Jb = _jac_block(par[lo:hi], d, N)
        out = out + Ja @ sa[lo:hi] + Jb @ sb[lo:hi]
    return out


def j_times(p, d, cent, s):
    """J s, blockwise."""
    O = len(p) // 2
    par = p.reshape(2, O).T
    N = count_nodes(par, cent)
    parts = _map(_js_work, [(par, d, N, st, s[:O], s[O:]) for st in _split(O)])
    return sum(parts[1:], parts[0])


def node_xy(p, cent):
    lam = nodes(p, cent)
    return lam[:, 1:3]


def repulsion(p, cent, dmin):
    """Energy sum max(0, dmin - dist)^2 over all node pairs and its gradient with respect to the orbit angles."""
    from scipy.spatial import cKDTree
    O = len(p) // 2
    par = p.reshape(2, O).T
    xy = node_xy(p, cent)
    tree = cKDTree(xy)
    pairs = tree.query_pairs(dmin, output_type="ndarray")
    if len(pairs) == 0:
        return 0.0, np.zeros(2 * O), 0
    diff = xy[pairs[:, 0]] - xy[pairs[:, 1]]
    dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-12)
    coef = -2 * (dmin - dist) / dist
    gnode = np.zeros_like(xy)
    np.add.at(gnode, pairs[:, 0], coef[:, None] * diff)
    np.add.at(gnode, pairs[:, 1], -coef[:, None] * diff)
    h = 1e-30
    idx = np.where(slot_weights(par).reshape(-1) > 0)[0]
    gslot = np.zeros((6 * O, 2))
    gslot[idx] = gnode[:len(idx)]
    grad = np.zeros(2 * O)
    for col in range(2):
        pc = par.astype(complex); pc[:, col] += 1j * h
        dxy = build(pc, False)[:, 1:3].imag / h
        grad[col * O:(col + 1) * O] = (gslot * dxy).sum(1).reshape(O, 6).sum(1)
    grad[O:] *= (par[:, 1] != MIRROR_B)
    energy = float((((dmin - dist)) ** 2).sum())
    return energy, grad, len(pairs)


def min_dist(p, cent):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(node_xy(p, cent)).query(node_xy(p, cent), k=2)
    return float(d[:, 1].min())


def spread(p, d, cent, ratio=0.1, rounds=200, tol=1e-13, log=print, checkpoint=None):
    """Push close nodes apart inside the null space of the moment equations, then repair the residual with lm.

    Minimum distance wanted: ratio * sqrt(volume / N)."""
    O = len(p) // 2
    N = count_nodes(p.reshape(2, O).T, cent)
    dmin = ratio * math.sqrt(0.5 / N)
    for k in range(rounds):
        e, g, npairs = repulsion(p, cent, dmin)
        md = min_dist(p, cent)
        log("spread %d: min distance %.3f of mean spacing, %d close pairs" % (k, md / math.sqrt(0.5 / N), npairs))
        if npairs == 0:
            return p, True
        G = gram(p, d, cent)
        s = -g
        y = np.linalg.solve(G + 1e-12 * np.trace(G) / len(G) * np.eye(len(G)), j_times(p, d, cent, s))
        s = s - jt_times(p, d, cent, y)
        # largest allowed move: a quarter of dmin per orbit parameter
        step = 0.25 * dmin / max(np.abs(s).max(), 1e-300)
        p = p + step * s
        p, r = lm(p, d, cent, it=30, log=False, stall=10, tol=tol)
        if np.abs(r).max() > 1e-12:
            log("repair failed, residual %.1e" % np.abs(r).max())
            return p, False
        if checkpoint:
            np.save(checkpoint, p)
    return p, False


def reduce_orbits(p, d, cent, ratio=0.1, log=print, checkpoint=None, frac=0.03, keep_states=8):
    """Remove whole orbits (those whose nearest neighbour is closest first) and re-solve with the smaller equal
    weight; a batch of frac * orbits is tried first and halved while the solve fails. The nodes are pushed apart
    (spread) after every step. When no orbit can be removed any more, the last states are spread with many rounds,
    smallest first; the first one that keeps the minimum distance ratio * sqrt(volume / N) is returned (None if
    none does)."""
    from scipy.spatial import cKDTree
    quiet = lambda *a: None
    states = [p]
    while True:
        O = len(p) // 2
        N = count_nodes(p.reshape(2, O).T, cent)
        xy = node_xy(p, cent)
        nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
        owner = np.repeat(np.arange(O), 6)[np.where(slot_weights(p.reshape(2, O).T).reshape(-1) > 0)[0]]
        dn = np.full(O, 9.0)
        np.minimum.at(dn, owner, nn[:len(owner)])
        order = np.argsort(dn)
        batch = max(1, int(O * frac))
        accepted = False
        while True:
            keep = np.setdiff1d(np.arange(O), order[:batch])
            pn = np.concatenate([p[:O][keep], p[O:][keep]])
            pn, r = lm(pn, d, cent, it=100, log=False, stall=15)
            if np.abs(r).max() < 1e-13:
                accepted = True
                break
            if batch == 1:
                break
            batch = max(1, batch // 2)
        if not accepted:
            break
        q, ok = spread(pn, d, cent, ratio, rounds=40, log=quiet)
        p = q if np.abs(_residual(q, d, cent)).max() < 1e-12 else pn
        states.append(p)
        states = states[-keep_states:]
        log("N %d -> %d (removed %d orbits), minimum distance %s" % (N, count_nodes(p.reshape(2, -1).T, cent), batch, "reached" if ok else "not reached"))
        if checkpoint:
            np.save(checkpoint + ".raw.npy", p)
    for st in reversed(states):
        q, ok = spread(st, d, cent, ratio, rounds=400, log=quiet)
        log("final spread of N = %d: %s" % (count_nodes(st.reshape(2, -1).T, cent), "reached" if ok else "not reached"))
        if ok:
            return q
    return None


def lattice(m):
    out = []
    for i in range(m):
        for j in range(m - i):
            out.append(((i + 1 / 3) / m, (j + 1 / 3) / m, (m - 1 - i - j + 1 / 3) / m))
    for i in range(m - 1):
        for j in range(m - 1 - i):
            out.append(((i + 2 / 3) / m, (j + 2 / 3) / m, (m - 2 - i - j + 2 / 3) / m))
    return np.array(out)


def start(m):
    """D3 orbits of the centroid lattice: (a, b) of a representative, mirror-axis orbits get b = pi/4."""
    pts = lattice(m)
    key = lambda q: tuple(np.round(q, 9))
    left = {key(q) for q in pts}
    reps = []
    cent = False
    for q in pts[np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0]))]:
        if key(q) not in left:
            continue
        images = [np.roll(q, k) for k in range(3)] + [np.roll(q[[0, 2, 1]], k) for k in range(3)]
        for im in images:
            left.discard(key(im))
        if np.abs(q - 1 / 3).max() < 1e-9:
            cent = True
            continue
        axis = [im for im in images if abs(im[1] - im[2]) < 1e-9]
        if axis:
            ax = axis[0]
            reps.append((math.acos(math.sqrt(ax[0])), MIRROR_B))
        else:
            u = np.sqrt(q)
            reps.append((math.acos(min(1.0, u[0])), math.atan2(u[2], u[1])))
    reps = np.array(reps)
    return cent, np.concatenate([reps[:, 0], reps[:, 1]])


def orbit_params(lam_nodes):
    """D3 orbit representatives (a, b) of a symmetric node set (rows (l1, l2, l3)); returns (cent, a, b)."""
    key = lambda q: tuple(np.round(q, 7))
    left = {key(q) for q in lam_nodes}
    cent, A, B = False, [], []
    for q in lam_nodes[np.lexsort((lam_nodes[:, 2], lam_nodes[:, 1], lam_nodes[:, 0]))]:
        if key(q) not in left:
            continue
        images = [np.roll(q, k) for k in range(3)] + [np.roll(q[[0, 2, 1]], k) for k in range(3)]
        for im in images:
            left.discard(key(im))
        if np.abs(q - 1 / 3).max() < 1e-7:
            cent = True
            continue
        axis = [im for im in images if abs(im[1] - im[2]) < 1e-7]
        if axis:
            A.append(math.acos(math.sqrt(min(1.0, max(0.0, axis[0][0]))))); B.append(MIRROR_B)
        else:
            u = np.sqrt(np.maximum(q, 0))
            A.append(math.acos(min(1.0, u[0]))); B.append(math.atan2(u[2], u[1]))
    return cent, np.array(A), np.array(B)


def start_from_rule(path, target, grid=6):
    """Start for a higher degree: the nodes of a solved lower-degree rule plus whole D3 orbits placed one by one at
    the centre of the largest empty circle (candidates on a lattice of spacing h/grid in the fundamental domain)
    until the node count reaches target."""
    from scipy.spatial import cKDTree
    rule = json.load(open(path))
    xy = np.array(rule["nodes"], float)[:, :2]
    lam = np.column_stack([1 - xy.sum(1), xy[:, 0], xy[:, 1]])
    cent, A, B = orbit_params(lam)
    p = np.concatenate([A, B])
    h = math.sqrt(0.5 / target)
    step = h / grid
    cand = []
    for i in range(int(1 / step) + 1):
        for j in range(int(1 / step) + 1 - i):
            l = np.array([1 - (i + j) * step, i * step, j * step])
            if l[1] <= l[2] + 1e-12 and l[0] >= 0:   # fundamental domain l2 <= l3
                cand.append(l)
    cand = np.array(cand)
    nodes_now = list(node_xy(p, cent))
    tree = cKDTree(np.array(nodes_now))
    dist = tree.query(cand[:, 1:3])[0]
    N = count_nodes(p.reshape(2, -1).T, cent)
    newA, newB = [], []
    while N < target:
        k = int(np.argmax(dist))
        q = cand[k]
        on_axis = abs(q[1] - q[2]) < 1e-12
        u = np.sqrt(np.maximum(q, 0))
        a = math.acos(min(1.0, u[0]))
        b = MIRROR_B if on_axis else math.atan2(u[2], u[1])
        par = np.array([[a, b]])
        new_xy = used_nodes(par, False)[:, 1:3]
        newA.append(a); newB.append(b)
        N += len(new_xy)
        d2 = cKDTree(new_xy).query(cand[:, 1:3])[0]
        dist = np.minimum(dist, d2)
    return cent, np.concatenate([A, newA, B, newB]) if False else np.concatenate([np.concatenate([A, newA]), np.concatenate([B, newB])])


def nodes(p, cent):
    return used_nodes(p.reshape(2, -1).T, cent)


def write_rule(d, X, out, command):
    from rule_io import write_rule as wr
    N = len(X)
    pts = [[float(l[1]), float(l[2])] for l in X]
    margin = min(min(x, y, 1 - x - y) for x, y in pts)
    q = "PI" if margin >= 0 else "PO"
    rule = {"id": "CA-T2-%02d-%d-%s-EQW" % (d, N, q), "family": "equal_weights", "domain": "triangle",
            "dimension": 2, "degree": d, "points": N, "quality": q, "symmetry": "none", "origin": "found",
            "author": "Claude (AI-assisted)", "status": "numerical",
            "method": "Equal weights 1/(2N). Start: centroid lattice of the m^2 sub-triangles grouped in C3 orbits, Levenberg-Marquardt on one angle pair per orbit with all Dubiner moments, complex-step Jacobian",
            "reproduce": {"script": "code/equal_weights_triangle_sym.py", "seed": None, "command": command},
            "nodes": pts, "weights": [0.5 / N] * N}
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, rule["id"] + ".json")
    wr(path, rule)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--from-rule", default=None, help="solved lower-degree rule file used as the start")
    ap.add_argument("--target", type=int, default=0, help="node count of the start with --from-rule")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=None, help="npy file with the orbit angles, written after every step, read to resume")
    ap.add_argument("--min-ratio", type=float, default=0.1, help="minimum node distance as a fraction of sqrt(volume/N); 0 = off")
    ap.add_argument("--reduce", action="store_true", help="remove orbits while the system stays solvable and the minimum distance holds")
    args = ap.parse_args()
    if args.from_rule:
        cent, p0 = start_from_rule(args.from_rule, args.target)
    else:
        cent, p0 = start(args.m)
    print("start N =", count_nodes(p0.reshape(2, -1).T, cent), flush=True)
    ck = args.checkpoint
    if ck and os.path.exists(ck):
        p0 = np.load(ck)
        print('resume', ck, flush=True)
    p, r = lm(p0, args.degree, cent, checkpoint=ck)
    X = nodes(p, cent)
    res = np.abs(r).max()
    print("degree", args.degree, "N", len(X), "res %.2e" % res)
    if res < 1e-13 and args.min_ratio > 0:
        p, ok = spread(p, args.degree, cent, args.min_ratio, checkpoint=ck)
        if not ok:
            print('minimum distance not reached')
            return 1
        red = reduce_orbits(p, args.degree, cent, args.min_ratio, checkpoint=ck) if args.reduce else None
        if red is not None:
            p = red
        X = nodes(p, cent)
    if res < 1e-13:
        print(write_rule(args.degree, X, args.out, "python " + " ".join(sys.argv)))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
