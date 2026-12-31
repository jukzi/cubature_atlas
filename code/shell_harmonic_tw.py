"""Orthogonal spherical harmonic / radial shell moments with fixed weights.

The shell's normalized volume basis consists of real spherical harmonics
times r**l times polynomials in r**2, with deg(l+2*k) <= q. A small QR
of positive radial Gaussian samples makes the radial polynomials orthonormal
for r**(2*l+2) dr. The analytic angular/radial derivatives and the normalized
density derivative are evaluated together in Numba; antipodal layouts only
need even l. This avoids ill-conditioned raw monomial Gram matrices.
"""
import argparse, math, sys, time, shlex
from pathlib import Path
import numpy as np
from scipy.linalg import cho_solve, cho_factor, solve_triangular, qr
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from numpy.polynomial.legendre import legvander, leggauss
from numba import njit
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import build_atlas as a
from rule_io import load_rule, write_rule

def radial(q):
    rr, ww = leggauss(48)
    rr = 0.75 + 0.25 * rr
    ww = ww * 0.25 * rr ** 2 / (7 / 24)
    A = np.zeros((q + 1, q // 2 + 1, q // 2 + 1))
    for l in range(0, q + 1):
        k = (q - l) // 2 + 1
        values = legvander((2 * rr ** 2 - 1.25) / 0.75, k - 1)
        R = qr(values * rr[:, None] ** l * np.sqrt(ww[:, None]), mode='economic')[1]
        A[l, :k, :k] = solve_triangular(R, np.eye(k))
        if l == 0 and A[0, 0, 0] < 0:
            A[0, :, 0] *= -1
    return A

@njit(cache=True)
def moment(p, rows, A, q, jac, tw):
    n = len(p)
    m = len(rows)
    J = np.zeros((m, 3 * n if jac else 0))
    V = np.empty((m, n))
    dens = np.sin(p[:, 0]) if tw else np.ones(n)
    w = dens / dens.sum()
    for i in range(n):
        t, theta, phi = p[i]
        st = math.sin(theta)
        ct = math.cos(theta)
        r = 0.75 + 0.25 * math.cos(t)
        dr = -0.25 * math.sin(t)
        z = (2 * r * r - 1.25) / 0.75
        dz = 4 * r / 0.75
        L = np.zeros(q // 2 + 1)
        D = L.copy()
        L[0] = 1.0
        if len(L) > 1:
            L[1] = z
            D[1] = 1.0
        for k in range(1, len(L) - 1):
            L[k + 1] = ((2 * k + 1) * z * L[k] - k * L[k - 1]) / (k + 1)
            D[k + 1] = ((2 * k + 1) * (L[k] + z * D[k]) - k * D[k - 1]) / (k + 1)
        Y = np.zeros((q + 1, q + 1))
        G = Y.copy()
        Y[0, 0] = 1.0
        RP = np.zeros((q + 1, q // 2 + 1))
        RD = RP.copy()
        for l in range(q + 1):
            kmax = (q - l) // 2 + 1
            rpower = r ** l
            for k in range(kmax):
                u = 0.0
                v = 0.0
                for j in range(kmax):
                    u += L[j] * A[l, j, k]
                    v += D[j] * A[l, j, k]
                RP[l, k] = rpower * u
                RD[l, k] = dr * (l * rpower * u / r + rpower * v * dz)
        for k in range(1, q + 1):
            c = -math.sqrt((2 * k + 1) / (2 * k))
            Y[k, k] = c * st * Y[k - 1, k - 1]
            G[k, k] = c * (ct * Y[k - 1, k - 1] + st * G[k - 1, k - 1])
        for k in range(q):
            c = math.sqrt(2 * k + 3)
            Y[k + 1, k] = c * ct * Y[k, k]
            G[k + 1, k] = c * (-st * Y[k, k] + ct * G[k, k])
            for l in range(k + 2, q + 1):
                aa = math.sqrt((4 * l * l - 1) / (l * l - k * k))
                bb = math.sqrt((2 * l + 1) * ((l - 1) * (l - 1) - k * k) / ((2 * l - 3) * (l * l - k * k)))
                Y[l, k] = aa * ct * Y[l - 1, k] - bb * Y[l - 2, k]
                G[l, k] = aa * (-st * Y[l - 1, k] + ct * G[l - 1, k]) - bb * G[l - 2, k]
        C = np.cos(phi * np.arange(q + 1))
        S = np.sin(phi * np.arange(q + 1))
        for j in range(m):
            l, k, b, s = rows[j]
            trig = (S[b] if s else C[b]) * (math.sqrt(2.0) if b else 1.0)
            dt = (C[b] if s else -S[b]) * b * math.sqrt(2.0)
            y = Y[l, b] * trig
            v = RP[l, k] * y
            V[j, i] = v
            if jac:
                J[j, 3 * i] = w[i] * RD[l, k] * y
                J[j, 3 * i + 1] = w[i] * RP[l, k] * G[l, b] * trig
                J[j, 3 * i + 2] = w[i] * RP[l, k] * Y[l, b] * dt
    R = V @ w
    if jac and tw:
        for i in range(n):
            t = p[i, 0]
            for j in range(m):
                J[j, 3 * i] += (V[j, i] - R[j]) * w[i] / math.tan(t)
    return (R, J)

def polar(x):
    r = np.linalg.norm(x, axis=1)
    return np.c_[np.arccos(np.clip((r - 0.75) / 0.25, -0.99999, 0.99999)), np.arccos(np.clip(x[:, 2] / r, -1, 1)), np.arctan2(x[:, 1], x[:, 0])]

def xyz(p):
    t, th, ph = p.T
    r = 0.75 + 0.25 * np.cos(t)
    return r[:, None] * np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]

def fit(p, degree, seconds, tw, central, checkpoint):
    end = time.monotonic() + seconds
    rows = np.array([(l, k, m, s) for l in range(degree + 1) if not central or l % 2 == 0 for k in range((degree - l) // 2 + 1) for m in range(l + 1) for s in range(1 + (m > 0)) if l or k])
    A = radial(degree)
    R, J = moment(p, rows, A, degree, True, tw)
    target = np.zeros_like(R)
    for it in range(3000):
        err = np.linalg.norm(R - target)
        if time.monotonic() > end or err < 2e-13:
            break
        scale = 1 / np.maximum(np.linalg.norm(J, axis=0), 0.005)
        B = J * scale
        H = B @ B.T
        diag = np.trace(H) / len(H)
        if it == 0:
            damp = 0.0001
        for _ in range(10):
            delta = scale * (B.T @ cho_solve(cho_factor(H + np.eye(len(H)) * diag * damp), R - target))
            u = p - delta.reshape(p.shape) * min(1, 0.5 / max(0.5, np.max(abs(delta))))
            u[:, 0] = np.clip(u[:, 0], 0.003, np.pi - 0.003)
            T, _ = moment(u, rows, A, degree, False, tw)
            if np.linalg.norm(T - target) < err:
                p, R = (u, T)
                R, J = moment(p, rows, A, degree, True, tw)
                damp = max(1e-15, damp * 0.3)
                break
            damp *= 5
        else:
            break
        if it % 20 == 0:
            print('iter', degree, it, len(p), np.linalg.norm(R), flush=True)
            np.save(checkpoint, p)
    np.save(checkpoint, p)
    return (p, np.linalg.norm(R))

def main():
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument('--source', type=Path, required=True)
    c.add_argument('--degree', type=int, required=True)
    c.add_argument('--count', type=int, required=True)
    c.add_argument('--seed', type=int, required=True)
    c.add_argument('--seconds', type=int, required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--equal', action='store_true')
    c.add_argument('--free', action='store_true')
    c.add_argument('--checkpoint', type=Path)
    c.add_argument('--batch', type=int, default=1)
    c.add_argument('--spread-near', type=float, default=0.0)
    z = c.parse_args()
    d = z.degree
    tw = not z.equal
    central = not z.free
    r = load_rule(z.source)
    X = np.array(r['nodes'])
    rng = np.random.default_rng(z.seed)
    if central:
        dd, ii = cKDTree(X).query(-X)
        assert dd.max() < 1e-08
        X = X[np.arange(len(X)) < ii]
    y = Rotation.random(random_state=rng).apply(X)
    n = z.count // (2 if central else 1)
    if n < len(X) and (not z.checkpoint):
        c.error('target count must not be smaller than warm source')
    if n == 0 or (central and z.count % 2):
        c.error('antipodal count must be positive and even')
    if z.checkpoint:
        p = np.load(z.checkpoint)
    else:
        while len(X) < n:
            ds = cKDTree(np.r_[X, -X] if central else X).query(y)[0]
            ix = np.argmax(ds)
            X = np.r_[X, y[ix:ix + 1]]
        p = polar(X)
    if z.spread_near:
        X = xyz(p)
        dd = cKDTree(np.r_[X, -X] if central else X).query(X, k=2)[0][:, 1]
        mask = dd < z.spread_near
        p[mask, 1:] += rng.normal(0, z.spread_near, (int(mask.sum()), 2))
    end = time.monotonic() + z.seconds
    z.out.mkdir(exist_ok=True, parents=True)
    family = 'theoretical_weights' if tw else 'equal_weights'
    tag = 'TW' if tw else 'EQW'

    def save(p, e):
        X = xyz(p)
        if central:
            X = np.r_[X, -X]
        rad = np.linalg.norm(X, axis=1)
        w = np.sqrt((1 - rad) * (rad - 0.5)) if tw else np.ones(len(X))
        w *= a.VOL['shell'] / w.sum()
        raw = a.moment_residual('shell', d, X, w)
        sep = cKDTree(X).query(X, k=2)[0][:, 1].min()
        margin = a.margin('shell', X)
        dev = a.theoretical_weight_deviation('shell', X, w) if tw else 0.0
        print('candidate', d, len(X), e, raw, sep, margin, dev, flush=True)
        if e > 1e-10 or raw > 1e-13 or sep < 1e-05 or (margin <= 1e-07):
            return False
        rid = f'CA-H3-{d:02d}-{len(X)}-PI-{tag}'
        cmd = 'python code/shell_harmonic_tw.py ' + shlex.join(['--source', str(z.source), '--degree', str(d), '--count', str(z.count), '--seed', str(z.seed), '--seconds', str(z.seconds), '--batch', str(z.batch), '--out', 'results'] + (['--equal'] if z.equal else []) + (['--free'] if z.free else []) + (['--checkpoint', str(z.checkpoint)] if z.checkpoint else []) + (['--spread-near', str(z.spread_near)] if z.spread_near else []))
        rec = dict(id=rid, domain='shell', family=family, dimension=3, degree=d, points=len(X), quality='PI', origin='found', status='proposed', author='ChatGPT (AI-assisted)', method='Stable normalized spherical harmonic and radial orthogonal basis, warm shell fixed-density Newton search; ' + r['method'], reproduce=dict(script='code/shell_harmonic_tw.py', seed=r['reproduce'].get('seed') if r['reproduce'].get('seed') is not None else z.seed, command=r['reproduce']['command'] + ' && ' + cmd), nodes=X.tolist(), weights=w.tolist())
        write_rule(z.out / (rid + '.json'), rec)
        return True
    p, e = fit(p, d, min(120, end - time.monotonic()), tw, central, z.out / 'checkpoint.npy')
    if not save(p, e):
        return
    batch = max(1, z.batch)
    while time.monotonic() < end:
        X = xyz(p)
        dd = cKDTree(np.r_[X, -X] if central else X).query(X, k=2)[0][:, 1]
        found = False
        order = np.argsort(dd)
        for i in range(6):
            if time.monotonic() >= end:
                break
            f, err = fit(np.delete(p, order[i * batch:(i + 1) * batch], 0), d, min(15, end - time.monotonic()), tw, central, z.out / 'attempt.npy')
            if save(f, err):
                p = f
                found = True
                break
        if not found:
            if batch == 1:
                break
            batch = max(1, batch // 2)
if __name__ == '__main__':
    main()
