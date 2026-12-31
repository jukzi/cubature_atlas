"""Interior orbit reduction on a cylinder with fixed end-disk and mantle supports."""

import argparse
import itertools
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from cylinder_tw_orthogonal import eval_basis
from round_volume_warm import modes
import build_atlas as atlas
from atlas_symmetry import rule_symmetry_key
from boundary_check import is_boundary_collocated
from rule_io import load_rule, write_rule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--degree", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--seconds", default=60, type=float)
    parser.add_argument("--out", required=True, type=Path)
    opt = parser.parse_args()
    src = load_rule(opt.source)
    X = np.asarray(src["nodes"])
    W = np.asarray(src["weights"])
    groups = {}
    for p, w in zip(X, W):
        positive = np.abs(p)
        groups.setdefault(tuple(np.round(positive, 11)), []).append((positive, w))
    rows = []
    for group in groups.values():
        p = np.mean([x for x, _ in group], axis=0)
        p[p < 1e-12] = 0
        r = np.linalg.norm(p[:2])
        t = math.atan2(p[1], p[0])
        b = abs(r - 1) < 1e-10 or abs(p[2] - 1) < 1e-10
        assert 2 ** np.count_nonzero(p) == len(group), (p, len(group))
        rows.append([r, t, p[2], sum(w for _, w in group) / atlas.VOL["cylinder"],
                     len(group), b])
    P = np.asarray(rows)
    mode = modes(opt.degree, "none")
    mode = mode[(mode[:, 0] % 2 == 0) & (mode[:, 2] % 2 == 0) & (mode[:, 4] == 0)]
    target = np.zeros(len(mode))
    target[0] = 1
    deadline = time.monotonic() + opt.seconds
    opt.out.mkdir(exist_ok=True, parents=True)

    def fit(S, stop):
        S = S.copy()
        idx = np.flatnonzero(S[:, 5] == 0)
        R, T, Z, M = S[:, :4].T
        ir = idx[R[idx] > 1e-12]
        it = idx[(T[idx] > 1e-12) & (T[idx] < np.pi / 2 - 1e-12)]
        iz = idx[Z[idx] > 1e-12]
        nr, nt, nz = map(len, (ir, it, iz))
        ns = nr + nt + nz
        q = np.r_[R[ir], T[it], Z[iz], M]
        lo = np.r_[np.full(ns, 1e-6), np.full(len(S), 1e-11)]
        hi = np.r_[np.full(nr, 1-1e-6), np.full(nt, np.pi/2-1e-6),
                   np.full(nz, 1-1e-6), np.ones(len(S))]

        def decode(q):
            r, t, z = R.copy(), T.copy(), Z.copy()
            r[ir], t[it], z[iz] = q[:nr], q[nr:nr+nt], q[nr+nt:ns]
            return r, t, z, q[ns:]

        def ev(q, jac=False):
            r, t, z, m = decode(q)
            c, s = np.cos(t), np.sin(t)
            v, g = eval_basis(np.c_[r*c, r*s, z], mode, opt.degree)
            error = v @ m - target
            if jac:
                return error, np.hstack((
                    (g[:, ir, 0]*c[ir]+g[:, ir, 1]*s[ir])*m[ir],
                    (-g[:, it, 0]*s[it]+g[:, it, 1]*c[it])*r[it]*m[it],
                    g[:, iz, 2]*m[iz], v))
            return error

        q = np.clip(q, lo+1e-12, hi-1e-12)
        e = ev(q)
        lam = 1e-4
        for _ in range(350):
            if np.linalg.norm(e) < 3e-13 or time.monotonic() > stop:
                break
            e, jac = ev(q, True)
            h = jac @ jac.T
            scale = max(np.mean(np.diag(h)), 1e-12)
            diag = np.diag_indices_from(h)
            for _ in range(12):
                hh = h.copy()
                hh[diag] += lam * scale
                try:
                    step = jac.T @ cho_solve(cho_factor(hh, check_finite=False), e,
                                             check_finite=False)
                except np.linalg.LinAlgError:
                    lam *= 5
                    continue
                q1 = np.clip(q-step, lo+1e-12, hi-1e-12)
                e1 = ev(q1)
                if np.linalg.norm(e1) < np.linalg.norm(e):
                    q, e = q1, e1
                    lam = max(lam*.3, 1e-13)
                    break
                lam *= 5
            else:
                break
        # Switch from normal equations to a direct least-squares correction
        # only when close to a root. This is a solver refinement; acceptance
        # and the independent atlas checks below are unchanged.
        if np.linalg.norm(e) < 1e-6:
            for _ in range(12):
                e, jac = ev(q, True)
                delta = np.linalg.lstsq(jac, e, rcond=1e-14)[0]
                q1 = np.clip(q-delta, lo+1e-12, hi-1e-12)
                e1 = ev(q1)
                if np.linalg.norm(e1) >= np.linalg.norm(e):
                    break
                q, e = q1, e1
        error = np.linalg.norm(e)
        print("fit", int(S[:, 4].sum()), error, flush=True)
        if error > 1e-11:
            return None
        S[:, :4] = np.asarray(decode(q)).T
        return S

    def save(S):
        xx = []
        ww = []
        for r, t, z, m, k, b in S:
            x, y = r*np.cos(t), r*np.sin(t)
            v = np.array([x,y,z])
            v[np.abs(v) < 1e-12] = 0
            points = sorted(set(tuple(v * sign) for sign in itertools.product((-1,1), repeat=3)))
            if len(points) != k:
                return False
            xx.extend(points)
            ww.extend([m*atlas.VOL["cylinder"]/k]*len(points))
        X, W = np.asarray(xx), np.asarray(ww)
        n = len(X)
        rid = f"CA-Y3-{opt.degree:02d}-{n}-PI-SBP"
        repro = src["reproduce"]
        rec = dict(id=rid, domain="cylinder", dimension=3, degree=opt.degree,
                   points=n, quality="PI", family="boundary_collocated", status="proposed",
                   origin="found", author="ChatGPT (AI-assisted)",
                   method="D2h interior orbit deletion with fixed positive facet supports and orthonormal cylinder moment refit. "+src["method"],
                   reproduce=dict(script="code/cylinder_boundary_reduce.py",
                                  seed=repro.get("seed") if repro.get("seed") is not None else opt.seed,
                                  command=repro["command"]+" && python code/cylinder_boundary_reduce.py "+shlex.join(sys.argv[1:])),
                   nodes=X.tolist(), weights=W.tolist())
        res = atlas.moment_residual("cylinder", opt.degree, X, W)
        sep = pdist(X).min()
        if res > atlas.RES_TOL or W.min() <= 0 or sep < 1e-5:
            return False
        if not is_boundary_collocated("cylinder", X, W, opt.degree, rule_symmetry_key(rec)):
            return False
        write_rule(opt.out/(rid+".json"), rec)
        print("ACCEPT", rid, res, W.min(), sep, flush=True)
        return True

    while time.monotonic() < deadline:
        idx = np.flatnonzero(P[:, 5] == 0)
        order = idx[np.argsort(P[idx, 3]/P[idx, 4])]
        success = False
        for i in order[:10]:
            Q = np.delete(P, i, axis=0)
            Q[:, 3] /= Q[:, 3].sum()
            new = fit(Q, min(deadline, time.monotonic()+12))
            if new is not None and save(new):
                P = new
                success = True
                break
        if not success:
            break

if __name__ == "__main__":
    main()
