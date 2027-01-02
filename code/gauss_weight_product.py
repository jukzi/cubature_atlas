"""Spherical product rule for e^(-r^2): sphere rule of degree >= n times generalized Gauss-Laguerre in t=r^2 (weight t^(d/2-1) e^-t)."""
import sys, os, re, glob, json, math
import numpy as np
from scipy.special import roots_genlaguerre
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gauss_weight_from_ball as G
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPH = {3: 'sphere', 4: 'hypersphere'}
def sphere_rule(d, n):
    if d == 2:
        M = n + 1; a = 2 * np.pi * np.arange(M) / M
        return np.column_stack((np.cos(a), np.sin(a))), np.full(M, 2 * np.pi / M), 'polygon'
    best = None
    for f in glob.glob('' + ROOT + '/rules/**/%s/**/CA-S*-*.json' % SPH[d], recursive=True):
        if 'interpolation' in f or '-PO-' in f or '-NO-' in f or '-NI-' in f: continue
        m = re.search(r'CA-S\d-(\d+)-(\d+)-', os.path.basename(f))
        if not m or int(m.group(1)) < n: continue
        N = int(m.group(2))
        if best is None or N < best[0]: best = (N, f)
    a = np.array(json.load(open(best[1]))['nodes'])
    if (a[:, d] < 0).any(): raise SystemExit('negative sphere weights')
    return a[:, :d], a[:, d], os.path.basename(best[1])
METHOD = 'Spherical product: unit-sphere rule %s of at least this degree times a generalized Gauss-Laguerre rule with %d radii in t = r^2 (weight t^(d/2-1) e^(-t)); exact and positive (code/gauss_weight_product.py)'
def product(d, n):
    S, ws, nm = sphere_rule(d, n)
    ws = ws * (2 * math.pi ** (d / 2.0) / math.gamma(d / 2.0)) / ws.sum()
    m = -(-((n // 2) + 1) // 2)
    t, lam = roots_genlaguerre(m, d / 2.0 - 1)
    X = np.array([math.sqrt(tk) * s for tk in t for s in S]); w = np.array([0.5 * lk * wj for lk in lam for wj in ws])
    return X, w, nm, m
if __name__ == '__main__':
    d, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    X, w, nm, m = product(d, n)
    u = np.r_[X.T.ravel(), w]; N = len(w)
    res = np.abs(G.make(d, n)(u)[0]).max()
    print("product d=%d n=%d sphere %s x %d radii = %d nodes, residual %.1e" % (d, n, nm, m, N, res), flush=True)
    os.makedirs(out, exist_ok=True)
    def save(u, tag):
        N = len(u) // (d + 1); json.dump({"degree": n, "dim": d, "nodes": u[:d * N].reshape(d, N).T.tolist(), "weights": u[d * N:].tolist(), "method": METHOD % (nm, m) , "script": "code/gauss_weight_product.py"}, open(os.path.join(out, "g%d_d%d_N%d.json" % (d, n, N)), "w"))
    if res > 1e-10: print("RESULT bad residual"); sys.exit(1)
    save(u, 'prod')
    if os.environ.get('REDUCE'):
        while True:
            orb = sorted(G.orbits(d, u), key=lambda o: u[d * (len(u) // (d + 1)) + o[0]] * len(o))
            if os.environ.get('K') and d == 2:
                Kk = int(os.environ['K']); Nn = len(u) // (d + 1); Xs = u[:d * Nn].reshape(d, Nn); ww = u[d * Nn:]; gr = {}
                for i in range(Nn):
                    th = math.atan2(Xs[1, i], Xs[0, i]) % (2 * math.pi / Kk)
                    gr.setdefault((round(float(math.hypot(Xs[0, i], Xs[1, i])), 5), round(float(ww[i]), 7), round(th * 1e4) % round(2 * math.pi / Kk * 1e4)), []).append(i)
                orb = sorted(gr.values(), key=lambda o: ww[o[0]] * len(o))
            if os.environ.get('SINGLE'):
                Nn = len(u) // (d + 1); orb = [[i] for i in np.argsort(u[d * Nn:])[:int(os.environ.get('SINGLE'))]]
            done = False
            for o in orb[:3]:
                v = G.drop(d, u, o); r2, v2 = G.solve(d, n, v, 200)
                if r2 < 1e-13: u, done = v2, True; save(u, 'red'); print("  N=%d" % (len(u) // (d + 1)), flush=True); break
            if not done: break
    print("RESULT d=%d n=%d N=%d" % (d, n, len(u) // (d + 1)))
