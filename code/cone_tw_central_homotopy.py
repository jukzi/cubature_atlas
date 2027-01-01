"""Warm central-pair cone theoretical-density deletion using invariant moments."""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from cone_tw_gap import evaluate, project, collapsed, physical, start
from round_volume_warm import modes, verify
from rule_io import load_rule, write_rule


def fit(points, degree, seconds, margin=3e-6, target=None):
    mode = modes(degree, 'none')[1:]
    mode = mode[mode[:, 0] % 2 == 0]
    p = project(points.copy(), margin)
    stop = time.monotonic() + seconds
    R, J = evaluate(p, degree, mode, True)
    R = R - target if target is not None else R
    err = np.linalg.norm(R)
    lam = .001
    for _ in range(500):
        if time.monotonic() > stop or err < 2e-14:
            break
        H = J @ J.T
        diag = max(np.mean(np.diag(H)), 1e-12)
        for _ in range(14):
            try:
                delta = J.T @ cho_solve(cho_factor(H + lam * diag * np.eye(len(R))), R)
            except np.linalg.LinAlgError:
                lam *= 5
                continue
            u = project(p - delta.reshape(p.shape), margin)
            T, _ = evaluate(u, degree, mode, False)
            T = T - target if target is not None else T
            et = np.linalg.norm(T)
            if et < err:
                p, R, err = u, T, et
                lam = max(lam * .3, 1e-12)
                break
            lam *= 4
        else:
            break
        R, J = evaluate(p, degree, mode, True)
        R = R - target if target is not None else R
    return p, err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degree', type=int, required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--seconds', type=int, default=120)
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--add-pairs',type=int,default=0)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    src = load_rule(a.source)
    X = np.array(src['nodes'])
    X1 = X.copy()
    X1[:, :2] *= -1
    d, idx = cKDTree(X).query(X1)
    if d.max() > 1e-8 or not np.array_equal(idx[idx], np.arange(len(X))) or (idx == np.arange(len(X))).any():
        raise ValueError('central orbit pairing failed')
    reps = np.arange(len(X)) < idx
    P = collapsed((X[reps] + X1[idx[reps]]) * .5)
    mode = modes(a.degree, 'none')[1:]
    evaluate(start(2, np.random.default_rng(a.seed)), a.degree, mode[:2], True)
    rng = np.random.default_rng(a.seed)
    if a.add_pairs:
        Q=start(4096,rng)
        qx=physical(Q)
        for _ in range(a.add_pairs):
            X=physical(P)
            Y=X.copy();Y[:,:2]*=-1
            ds=cKDTree(np.vstack((X,Y))).query(qx)[0]
            # Fill holes but avoid overly dense apex and cap regions.
            k=np.argmax(ds)
            P=np.vstack((P,Q[k]))
    stop = time.monotonic() + a.seconds
    a.out.mkdir(parents=True, exist_ok=True)

    def save(p, err):
        x = physical(p)
        y = x.copy()
        y[:, :2] *= -1
        X = np.vstack((x, y))
        rho = np.sqrt((X[:, 2]**2 - (X[:, :2]**2).sum(1)) * (1-X[:, 2]))
        W = math.pi/3 * rho/rho.sum()
        ok, mono, margin = verify('cone', a.degree, X, W)
        sep = cKDTree(X).query(X, k=2)[0][:, 1].min()
        if not (ok and mono < 1e-13 and sep > 1e-5 and margin > 1e-7):
            print('stock reject', len(X), err, mono, margin, sep, flush=True)
            return False
        rid = f'CA-K3-{a.degree:02d}-{len(X)}-PI-TW'
        old = src.get('reproduce', {})
        chain = old.get('command', '')
        cmd = 'python code/cone_tw_central_homotopy.py ' + shlex.join(sys.argv[1:])
        rec = dict(id=rid, domain='cone', dimension=3, degree=a.degree, points=len(X), family='theoretical_weights', quality='PI', origin='found', status='proposed', author='ChatGPT (AI-assisted)', method='Warm central-pair deletion in collapsed orthonormal cone theoretical-density moments; '+src.get('method', ''), reproduce=dict(script='code/cone_tw_central_homotopy.py', seed=old.get('seed') if old.get('seed') is not None else a.seed, command=chain+' && '+cmd if chain else cmd), nodes=X.tolist(), weights=W.tolist())
        write_rule(a.out/(rid+'.json'),rec)
        print('ACCEPT',rid,err,mono,margin,sep,flush=True)
        return True

    if a.add_pairs or a.degree!=src['degree']:
        mode = mode[mode[:, 0] % 2 == 0]
        R0, _ = evaluate(P, a.degree, mode, False)
        q = P.copy()
        for t in (.15,.35,.60,.85,1.):
            q, err = fit(q,a.degree,min(stop-time.monotonic(),45 if t < 1 else 90),target=(1-t)*R0)
            print('stage',t,err,flush=True)
            np.savez(a.out/'checkpoint.npz',p=q,t=t,err=err)
            if err > 1e-10: return
        print('lift',2*len(q),err,flush=True)
        if err>1e-11 or not save(q,err):return
        P=q
    batch = a.batch
    while time.monotonic() < stop:
        X = physical(P)
        Y = X.copy()
        Y[:, :2] *= -1
        sep, idx = cKDTree(np.vstack([X,Y])).query(X,k=2)
        rho = np.sqrt((X[:,2]**2-(X[:,:2]**2).sum(1))*(1-X[:,2]))
        good = False
        for order in (np.argsort(rho*sep[:,1]), np.argsort(sep[:,1]), np.argsort(rho), rng.permutation(len(P))):
            if time.monotonic() >= stop:
                break
            remove = order[:batch]
            q, err = fit(np.delete(P,remove,axis=0),a.degree,min(stop-time.monotonic(),25))
            print('attempt',2*len(q),'batch',batch,'norm',err,flush=True)
            if err < 1e-11 and save(q,err):
                P = q
                good = True
                break
        if not good:
            if batch == 1:break
            batch = max(1,batch//2)


if __name__ == '__main__':
    main()
