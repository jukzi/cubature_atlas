"""Continue prescribed cyclic-orbit masses directly to uniform masses."""
import argparse
import time
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from hyperball_cyclic_equal import basis, polys
from rule_io import load_rule, write_rule
import build_atlas as atlas

def search(a):
    rng = np.random.default_rng(a.seed)
    src = load_rule(a.source)
    q, g, f = (a.degree, a.group, a.frequency)
    X = np.asarray(src['nodes'])
    W = np.asarray(src['weights'])
    x = X[::g].copy()
    w = W.reshape(-1, g).sum(1)
    w /= w.sum()
    e, im, tar, A = basis(q, g, f)
    idx = np.argsort(w)[-a.add_orbits:] if a.add_orbits else np.empty(0,dtype=int)
    y = x[idx] + rng.normal(0, 0.01, (len(idx), 4))
    y /= np.maximum(1, np.linalg.norm(y, axis=1) / 0.9995)[:, None]
    w[idx] *= 0.5
    w = np.r_[w, w[idx]]
    x = np.vstack([x, y])
    end = time.monotonic() + a.seconds

    def fit(x, w, seconds=15):
        x = x.copy()
        stop = min(end, time.monotonic() + seconds)
        damp = 1e-05

        def f(x, jac=False):
            v, j = polys(x, e, im)
            r = A @ (v @ w - tar)
            return (r, A @ (j * w[None, :, None]).reshape(len(e), -1)) if jac else r
        for _ in range(500):
            if time.monotonic() > stop:
                break
            r, J = f(x, True)
            err = np.linalg.norm(r)
            if err < 9e-11:
                break
            G = J @ J.T
            s = np.diag(G).max()
            for _ in range(10):
                d = (J.T @ cho_solve(cho_factor(G + np.eye(len(G)) * s * damp), r)).reshape(-1, 4)
                u = x - d * min(1, 0.2 / max(1e-15, np.linalg.norm(d, axis=1).max()))
                u /= np.maximum(1, np.linalg.norm(u, axis=1) / 0.9995)[:, None]
                if np.linalg.norm(f(u)) < err:
                    x = u
                    damp = max(1e-14, damp * 0.3)
                    break
                damp *= 5
            else:
                break
        return (x, np.linalg.norm(f(x)))

    def spread(x):
        ang=2*np.pi*np.arange(g)/g
        R=np.zeros((g,4,4))
        for k,t in enumerate(ang):
            for i,b in enumerate((t,f*t)):
                c,s=np.cos(b),np.sin(b)
                R[k,2*i:2*i+2,2*i:2*i+2]=[[c,-s],[s,c]]
        x=x.copy()
        for it in range(8):
            pts=np.einsum("kij,mj->mki",R,x).reshape(-1,4)
            tree=cKDTree(pts)
            sep=tree.query(pts,k=2)[0][:,1].min()
            if sep>=.002:break
            step=np.zeros_like(x); pairs=set()
            for a in range(len(x)):
                for b in tree.query_ball_point(x[a],.005):
                    m,k=divmod(b,g)
                    if a==m and k==0:continue
                    key=(m,a,(-k)%g) if a>m else (a,m,min(k,(-k)%g) if a==m else k)
                    if key in pairs:continue
                    pairs.add(key)
                    delta=x[a]-R[k]@x[m];length=np.linalg.norm(delta)
                    if length<1.e-10:delta=rng.normal(size=4);length=np.linalg.norm(delta)
                    direction=.003*delta/length
                    step[a]+=direction;step[m]-=R[k].T@direction
            y=x+step
            y/=np.maximum(1,np.linalg.norm(y,axis=1)/.9995)[:,None]
            y,err=fit(y,np.full(len(y),1/len(y)),9)
            yp=np.einsum("kij,mj->mki",R,y).reshape(-1,4)
            d=cKDTree(yp).query(yp,k=2)[0][:,1].min()
            print('spread',it,err,d,flush=True)
            if err<1e-9 and d>sep:x=y
        return x

    def polish(x):
        from scipy.linalg import lstsq
        for _ in range(5):
            v,j=polys(x,e,im)
            r=v.mean(1)-tar
            if np.max(abs(r))<1e-15:break
            J=j.reshape(len(e),-1)/len(x)
            norms=np.maximum(np.linalg.norm(J,axis=1),1e-16)
            dx=lstsq(J/norms[:,None],-r/norms,cond=1e-10,lapack_driver='gelsy')[0].reshape(x.shape)
            if np.linalg.norm(dx,axis=1).max()>.0001:break
            y=x+dx
            if np.max(np.linalg.norm(y,axis=1))>=.9999:break
            x=y
        return x

    def save(x):
        x=polish(x)
        theta = 2 * np.pi * np.arange(g) / g
        z = ((x[:, 0] + 1j * x[:, 1])[:, None] * np.exp(1j * theta)).ravel()
        v = ((x[:, 2] + 1j * x[:, 3])[:, None] * np.exp(1j * f * theta)).ravel()
        pts = np.c_[z.real, z.imag, v.real, v.imag]
        n = len(pts)
        weights = np.full(n, atlas.VOL['hyperball'] / n)
        raw = atlas.moment_residual('hyperball', q, pts, weights)
        sep = cKDTree(pts).query(pts, k=2)[0][:, 1].min()
        print('candidate', n, raw, 'sep', sep, flush=True)
        if raw > 1e-13 or sep < 1e-05 or atlas.margin('hyperball', pts) < 1e-06:
            return False
        rid = f'CA-B4-{q:02d}-{n}-PI-EQW'
        script = 'code/hyperball_eqw_mass_spread.py'
        prior = src['reproduce']
        p = f'results/{a.source.name}' if a.start_equal else f'rules/atlas/asym/theoretical_weights/hyperball/{a.source.name}'
        cmd = prior['command'] + ' && ' + f'python {script} --source {p} --degree {q} --group {g} --frequency {f} --seed {a.seed} --add-orbits {a.add_orbits} --seconds {a.seconds} --out results' + (' --start-equal' if a.start_equal else '')
        record = dict(id=rid, domain='hyperball', family='equal_weights', dimension=4, degree=q, points=n, quality='PI', origin='found', status='proposed', author='OpenAI (AI-assisted)', method='Cyclic orbit mass-vector homotopy from split theoretical-weight nodes with orbit-aware separation spreading, Cartesian minimum-norm refits and orbit removal; ' + src['method'], reproduce=dict(script=script, seed=(prior.get('seed') if isinstance(prior.get('seed'),list) else [prior.get('seed')])+[a.seed], command=cmd), nodes=pts.tolist(), weights=weights.tolist())
        write_rule(a.out / (rid + '.json'), record)
        return True
    if a.start_equal:
        x=spread(x)
        if not save(x):return
    t = 1.0 if a.start_equal else 0.0
    step = 0.1
    x, err = fit(x, w)
    print('alpha', t, err, flush=True)
    if err > 1e-08:
        return
    while t < 1 - 1e-12 and time.monotonic() < end:
        t1 = min(1.0, t + step)
        m = (1 - t1) * w + t1 / len(x)
        y, err = fit(x, m)
        print('alpha', t1, err, flush=True)
        if err > 1e-09:
            step *= 0.5
            if step < 0.002:
                return
        else:
            x = y
            t = t1
            step = min(0.1, step * 1.3)
    if t < 1 - 1e-12:
        return
    x=spread(x)
    save(x)
    while time.monotonic() < end:
        for k in rng.permutation(len(x))[:12]:
            y, err = fit(np.delete(x, k, 0), np.full(len(x) - 1, 1 / (len(x) - 1)), 7)
            print('delete', len(y) * g, err, flush=True)
            if err < 1e-09 and save(y := spread(y)):
                x = y
                break
            if time.monotonic() > end:
                return
        else:
            return
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start-equal', action='store_true')
    for k, v in [('degree', 18), ('group', 25), ('frequency', 9), ('seed', 202612311628), ('add-orbits', 35), ('seconds', 120)]:
        p.add_argument('--' + k, type=int, default=v)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    search(a)
