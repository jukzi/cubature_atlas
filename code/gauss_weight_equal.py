import sys, os, math, json
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaincinv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gauss_weight_from_ball as G
dom, d, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
import glob, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
c = []
for f in glob.glob('' + ROOT + '/rules/**/%s/**/CA-*-%02d-*-PI-EQW.json' % (dom, int(os.environ.get('SRC', n))), recursive=True):
    if 'interp' in f: continue
    m = re.search(r'-%02d-(\d+)-PI-' % int(os.environ.get('SRC', n)), f)
    if m: c.append((int(m.group(1)), f))
c.sort(); N0, f = c[int(os.environ.get('IDX', 0))]
a = np.array(json.load(open(f))['nodes']); nodes = a[:, :d]
r = np.linalg.norm(nodes, axis=1)
if os.environ.get('MAP') == 'rank':
    o = np.argsort(r, kind='stable'); q = np.empty(N0); q[o] = (np.arange(N0) + 0.5) / N0
else:
    q = np.minimum(r ** d, 1 - 1e-9) * (1 - math.exp(-(2.0 * n + 8)))
tg = gammaincinv(d / 2.0, np.clip(q, 1e-12, 1 - 1e-9))
sc = np.where(r > 1e-9, np.sqrt(tg) / np.maximum(r, 1e-300), 1.0)
X = nodes * sc[:, None]
if os.environ.get('PERT'): X = X + float(os.environ['PERT']) * np.random.default_rng(int(os.environ.get('SEED', 1))).standard_normal(X.shape)
rj = G.make(d, n); w = np.full(N0, math.pi ** (d / 2.0) / N0)
def fun(x): return rj(np.r_[x, w])[0]
def jac(x): return rj(np.r_[x, w])[1][:, :d * N0]
s = least_squares(fun, X.T.ravel(), jac=jac, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=int(os.environ.get('NFEV', 1500)), method='lm' if len(fun(X.T.ravel())) >= d * N0 else 'trf')
res = np.abs(s.fun).max()
print("%s n=%d N=%d from %s residual %.2e" % (dom, n, N0, os.path.basename(f), res), flush=True)
if res < 1e-12:
    Xs = s.x.reshape(d, N0).T
    os.makedirs(out, exist_ok=True)
    json.dump({"degree": n, "dim": d, "nodes": Xs.tolist(), "weights": w.tolist(), "method": "Equal weights: start from the atlas equal-weight rule of the same degree on the disk/ball/hyperball, map radii to the e^(-r^2) distribution (incomplete gamma), Levenberg-Marquardt on the node coordinates only (code/gauss_weight_equal.py)", "script": "code/gauss_weight_equal.py"}, open(os.path.join(out, "e%d_d%d_N%d.json" % (d, n, N0)), "w"))
    print("RESULT ok", flush=True)
else: print("RESULT unsolved", flush=True)
