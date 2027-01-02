"""Gauss-weight rule in R^d from a ball rule of the same degree: radial map via the incomplete Gamma law, LM on all nodes, orbit removal."""
import sys, json, math, glob, re, os, itertools
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaincinv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def basis(x, n):
    H = np.zeros((n + 1, len(x))); H[0] = math.pi ** -0.25
    if n >= 1: H[1] = math.sqrt(2) * x * H[0]
    for a in range(2, n + 1): H[a] = math.sqrt(2.0 / a) * x * H[a - 1] - math.sqrt((a - 1.0) / a) * H[a - 2]
    D = np.zeros_like(H)
    for a in range(1, n + 1): D[a] = math.sqrt(2.0 * a) * H[a - 1]
    return H, D

def make(d, n, rhs_over=None):
    idx = [m for m in itertools.product(range(n + 1), repeat=d) if sum(m) <= n]
    A = np.array(idx)
    rhs = np.zeros(len(idx)); rhs[0] = math.pi ** (d / 4.0)
    if rhs_over is not None: rhs = rhs_over
    rhs_ref = rhs
    def rj(u):
        N = len(u) // (d + 1)
        X = u[:d * N].reshape(d, N); w = u[d * N:]
        Hs = []; Ds = []
        for k in range(d):
            H, D = basis(X[k], n); Hs.append(H[A[:, k]]); Ds.append(D[A[:, k]])
        P = np.ones((len(idx), N))
        for k in range(d): P = P * Hs[k]
        r = P @ w - rhs
        J = np.empty((len(idx), (d + 1) * N))
        for k in range(d):
            Q = Ds[k].copy()
            for j in range(d):
                if j != k: Q = Q * Hs[j]
            J[:, k * N:(k + 1) * N] = Q * w
        J[:, d * N:] = P
        return r, J
    return rj

def solve(d, n, u, nfev=1500, rhs=None):
    rj = make(d, n, rhs); N = len(u) // (d + 1)
    lo = np.r_[-np.inf * np.ones(d * N), 1e-14 * np.ones(N)]
    s = least_squares(lambda v: rj(v)[0], u, jac=lambda v: rj(v)[1], bounds=(lo, np.inf * np.ones((d + 1) * N)), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=nfev, method='trf')
    return np.abs(s.fun).max(), s.x

def orbits(d, u):
    N = len(u) // (d + 1); X = u[:d * N].reshape(d, N); w = u[d * N:]
    keys = {}
    for i in range(N): keys.setdefault((round(float(np.linalg.norm(X[:, i])), 6), round(float(w[i]), 8)), []).append(i)
    return list(keys.values())

def drop(d, u, ids):
    N = len(u) // (d + 1); keep = [i for i in range(N) if i not in set(ids)]
    X = u[:d * N].reshape(d, N)[:, keep]
    return np.r_[X.ravel(), u[d * N:][keep]]

def load(dom, d, n):
    c = []
    for f in glob.glob('' + ROOT + '/rules/**/%s/**/CA-*-%02d-*-PI-*.json' % (dom, n), recursive=True):
        if any(s in f for s in ('interpolation', 'boundary', 'collocated')): continue
        m = re.search(r'-%02d-(\d+)-PI-' % n, f)
        if m: c.append((int(m.group(1)), f))
    c.sort(); best = c[int(os.environ.get('IDX', 0))]
    a = np.array(json.load(open(best[1]))['nodes'])
    return a[:, :d], a[:, d], best[1]

if __name__ == '__main__':
    dom, d, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    nodes, w, f = load(dom, d, n)
    r = np.linalg.norm(nodes, axis=1)
    q = np.minimum(r ** d, 1 - 1e-9) * (1 - math.exp(-(2.0 * n + 8)))
    if os.environ.get('MAP') == 'cdf':
        o = np.argsort(r, kind='stable'); cw = np.cumsum(np.abs(w)[o]); tot = cw[-1]; qq = np.empty(len(r))
        qq[o] = (cw - 0.5 * np.abs(w)[o]) / tot
        tg = gammaincinv(d / 2.0, np.clip(qq, 1e-12, 1 - 1e-9))
    else:
        tg = gammaincinv(d / 2.0, q)
    if os.environ.get('CM'): tg = tg * (float(os.environ['CM']) * n / tg.max())
    rg = np.sqrt(tg); sc = np.where(r > 1e-9, rg / np.maximum(r, 1e-300), 1.0)
    X = nodes * sc[:, None]
    w0 = np.maximum(w, 1e-3 * np.abs(w).max()); w0 = w0 * math.pi ** (d / 2.0) / w0.sum()
    u = np.r_[X.T.ravel(), w0]
    if os.environ.get('HOM'):
        rj0 = make(d, n); r0 = rj0(u)[0]
        rhsG = np.zeros_like(r0); rhsG[0] = math.pi ** (d / 4.0)
        M0 = r0 + rhsG
        sv = 0.0; step = 0.05
        while sv < 1:
            s2 = min(1.0, sv + step)
            rh = (1 - s2) * M0 + s2 * rhsG
            res, v = solve(d, n, u, 200, rh)
            if res < 1e-12: u, sv = v, s2; step = min(step * 1.5, 0.25); print("  s=%.3f" % sv, flush=True)
            else:
                step /= 2
                if step < 1e-3: print("  stuck at s=%.4f res=%.1e" % (sv, res)); break
    res, u = solve(d, n, u)
    print("%s n=%d start N=%d from %s residual %.2e" % (dom, n, len(w), os.path.basename(f), res), flush=True)
    if res > 1e-10: print("RESULT unsolved"); sys.exit(0)
    while True:
        orb = sorted(orbits(d, u), key=lambda o: u[d * (len(u) // (d + 1)) + o[0]] * len(o))
        done = False
        for o in orb[:4]:
            v = drop(d, u, o); r2, v2 = solve(d, n, v, 300)
            if r2 < 1e-13: u, done = v2, True; print("  N=%d" % (len(u) // (d + 1)), flush=True); break
        if not done: break
    N = len(u) // (d + 1); X = u[:d * N].reshape(d, N).T; w = u[d * N:]
    print("RESULT %s n=%d N=%d minw=%.2e maxr=%.3f" % (dom, n, N, w.min(), np.linalg.norm(X, axis=1).max()), flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump({"degree": n, "dim": d, "nodes": X.tolist(), "weights": w.tolist()}, open(os.path.join(out, "g%d_d%d_N%d.json" % (d, n, N)), "w"))
