#!/usr/bin/env python3
"""Rules whose weights are the theoretical weights of their nodes (family theoretical_weights, tag TW).

The weights are not unknowns: for nodes x_1..x_N they are w_i = W rho(x_i) / sum_j rho(x_j), with W the
volume and rho the density of nodes spread evenly in angle coordinates (the same as theoWeight on the page):
    interval, square, cube: rho = prod sqrt(1 - x_k^2)        (x = cos(theta))
    triangle, tetrahedron:  rho = sqrt(prod lambda_i)          (lambda_i = u_i^2, u on the unit sphere)
Only the nodes are unknown; the moment equations are solved with Levenberg-Marquardt in angle coordinates.

Interval: symmetric nodes +-cos(theta_j); N = degree (even degree) or degree - 1 (odd degree) nodes are
enough and, in the tests, the least possible number; one deterministic start (equal angles).
Triangle: C3 symmetric orbits, start = nested rings of code/triangle_ring_start.py scaled to N nodes.

Usage:
    python code/theoretical_weights.py --domain interval --degrees 1-31 --out rules/literature/1d/theoretical_weights_2026/interval
    python code/theoretical_weights.py --domain triangle --degrees 2-14 --out rules/atlas/asym/theoretical_weights/triangle
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from tensor_moment_kernels import tensor_rows,tensor_rows_fast,tensor_axis,tensor_axis_fast,density_tensor_jac,density_tensor_fast
from atlas_kernels import legendre as legendre_tables
from numpy.polynomial import legendre as L
from numpy.polynomial.legendre import leggauss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
TOL = 1e-13
# the orthonormalised basis of the tetrahedron has entries up to 1e8, so its residual stalls at 1e-11 from rounding;
# the interval proof and the build check the stored rule themselves
TETRA_TOL = 1e-10
# from degree 10 the LM stalls at 1e-9 in that basis although the polish in the accurate basis reaches 1e-15
TETRA_GATE = 1e-7


def theo_weights(rho, volume):
    return volume * rho / rho.sum()


# ---- interval -----------------------------------------------------------------------------------
def interval_nodes(theta_half, n):
    t = np.asarray(theta_half, float)
    ang = np.concatenate([t, np.pi - t, [np.pi / 2] if n % 2 else []])
    return np.sort(ang)


def interval_resid(th, n, degree):
    ang = interval_nodes(th, n)
    x = np.cos(ang)
    w = theo_weights(np.sin(ang), 2.0)
    out = []
    for k in range(2, degree + 1, 2):
        c = np.zeros(k + 1)
        c[k] = 1.0
        out.append(w @ L.legval(x, c))
    return np.array(out)


def lm(fun, p, it=200, tol=1e-15):
    f = fun(p)
    lam = 1e-3
    for _ in range(it):
        if len(f) == 0 or np.abs(f).max() < tol:
            break
        J = np.empty((len(f), len(p)))
        for j in range(len(p)):
            e = np.zeros(len(p))
            e[j] = 1e-7
            J[:, j] = (fun(p + e) - fun(p - e)) / 2e-7
        A = J.T @ J
        g = J.T @ f
        ok = False
        for _ in range(40):
            s = np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-14 * np.eye(len(p))), -g)
            fn = fun(p + s)
            if fn @ fn < f @ f:
                p, f, lam, ok = p + s, fn, max(lam / 4, 1e-14), True
                break
            lam *= 4
        if not ok:
            break
    return p, f


def interval_rule(degree):
    """(n, nodes, weights) with the fewest nodes for the degree (symmetric, theoretical weights) or None."""
    for n in range(1, 3 * degree + 3):
        m = n // 2
        if m == 0 and degree > 1:
            continue
        for start in ((np.arange(n) + 0.5) * np.pi / n, np.arange(1, n + 1) * np.pi / (n + 1)):
            th0 = np.sort(start)[:m]
            th, f = lm(lambda p: interval_resid(p, n, degree), th0)
            ang = interval_nodes(th, n)
            if (len(f) == 0 or np.abs(f).max() < TOL) and np.all(np.diff(ang) > 1e-6) and ang[0] > 0:
                return n, np.cos(ang), theo_weights(np.sin(ang), 2.0)
    return None


# ---- triangle -----------------------------------------------------------------------------------
_cache = {}


def _basis(degree):
    """Orthonormal C3-invariant polynomial basis (columns of T) with the integrals of its members."""
    if degree in _cache:
        return _cache[degree]
    x, wq = leggauss(degree + 3)
    x, wq = (x + 1) / 2, wq / 2
    U, V = np.meshgrid(x, x, indexing="ij")
    WU, WV = np.meshgrid(wq, wq, indexing="ij")
    l1, l2 = U.ravel(), ((1 - U) * V).ravel()
    W = (WU * WV * (1 - U)).ravel()
    W = W / W.sum()
    P = np.stack([l1, l2, 1 - l1 - l2], 1)

    def cols(P):
        T1 = np.cos(np.outer(np.arccos(np.clip(2 * P[:, 0] - 1, -1, 1)), np.arange(degree + 1)))
        T2 = np.cos(np.outer(np.arccos(np.clip(2 * P[:, 1] - 1, -1, 1)), np.arange(degree + 1)))
        if tensor_rows_fast is not None:
            idx=[(i,j) for i in range(degree+1) for j in range(degree+1-i)]
            return tensor_rows(np.array([T1.T,T2.T]),idx).T
        return np.stack([T1[:, i] * T2[:, j] for i in range(degree + 1) for j in range(degree + 1 - i)], 1)

    def symcols(P):
        return sum(cols(np.roll(P, s, axis=1)) for s in range(3)) / 3

    A = np.sqrt(W)[:, None] * symcols(P)
    Uu, S, Vt = np.linalg.svd(A, full_matrices=False)
    k = int((S > 1e-11 * S[0]).sum())
    out = (symcols, Vt[:k].T / S[:k], np.sqrt(W) @ Uu[:, :k], k)
    _cache[degree] = out
    return out


def triangle_points(par, centroid):
    a, b = par[:, 0], par[:, 1]
    u = np.stack([np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)], 1)
    lam = u * u
    pts = np.concatenate([np.roll(lam, s, axis=1) for s in range(3)], 0)
    return np.vstack([pts, [1 / 3] * 3]) if centroid else pts


def triangle_resid(p, degree, centroid):
    symcols, T, tgt, _ = _basis(degree)
    pts = triangle_points(p.reshape(-1, 2), centroid)
    w = theo_weights(np.sqrt(pts.prod(1)), 1.0)
    return w @ (symcols(pts) @ T) - tgt


def triangle_start(n_target):
    import cubature_generic as cg
    import triangle_ring_start as trs
    de = 1
    while cg.counting_value("simplex", 2, de) < n_target:
        de += 1
    z = cg.counting_value("simplex", 2, de)
    _, n, centroid, _, _, reps = trs.build_start(de, extra=n_target - z)
    a = np.arccos(np.clip(reps[:, 0], -1, 1))
    b = np.arctan2(reps[:, 2], reps[:, 1])
    return n, centroid, np.stack([a, b], 1).ravel()


def triangle_rule(degree, n_from, n_to):
    if degree == 1:
        return 1, np.array([[1 / 3, 1 / 3]]), np.array([0.5])
    for nt in range(n_from, n_to + 1):
        n, centroid, p0 = triangle_start(nt)
        p, f = lm(lambda p: triangle_resid(p, degree, centroid), p0, it=120, tol=1e-13)
        if np.abs(f).max() < TOL:
            pts = triangle_points(p.reshape(-1, 2), centroid)
            D = np.linalg.norm(pts[:, None] - pts[None], axis=2) + np.eye(len(pts))
            if D.min() > 1e-4:
                return len(pts), pts[:, 1:], theo_weights(np.sqrt(pts.prod(1)), 0.5)
    return None


import itertools


# ---- square and cube (angle coordinates x = cos theta)
def box_basis_idx(dim,d):
    return [k for k in itertools.product(range(d+1),repeat=dim) if sum(k)<=d and any(k)]
def box_leg_tables(x,d):
    # x: (N,dim) -> P[a][k] values and derivs, orthonormal scaling
    values, derivatives = legendre_tables(x.T, d, measure=2)
    return values.swapaxes(0, 1), derivatives.swapaxes(0, 1)
def box_resid_jac(th,dim,d,idx,jac=True):
    N=len(th)//dim; th=th.reshape(N,dim)
    x=np.cos(th); g=np.prod(np.sin(th),1); S=g.sum(); W=2.0**dim
    P,D=box_leg_tables(x,d)
    K=len(idx)
    if tensor_rows_fast is not None:
        Phi=tensor_rows(P,idx)
    else:
        Phi=np.ones((K,N))
        for a in range(dim):
            Phi*=P[a,[k[a] for k in idx]]
    r=W*(Phi@g)/S   # constant basis excluded; targets zero
    if not jac: return r
    A=Phi@g  # (K,)
    if density_tensor_fast is not None:
        J=density_tensor_jac(P,D,idx,Phi,g,g[:,None]*np.cos(th)/np.sin(th),-np.sin(th),A,S,W)
        return r,J.reshape(K,N*dim)
    J=np.zeros((K,N,dim))
    for a in range(dim):
        if tensor_axis_fast is not None:
            dPhi=tensor_axis(P,D,idx,a)*(-np.sin(th[:,a]))
        else:
            dPhi=np.ones((K,N))
            for b in range(dim):
                dPhi*= (D[b,[k[b] for k in idx]]*(-np.sin(th[:,b]))) if b==a else P[b,[k[b] for k in idx]]
        dg=g*np.cos(th[:,a])/np.sin(th[:,a])
        J[:,:,a]=W*((dPhi*g+Phi*dg)/S - np.outer(A,dg)/S**2)
    return r,J.reshape(K,N*dim)
def box_lm(th,dim,d,it=80,tol=1e-13):
    idx=box_basis_idx(dim,d); lam=1e-2
    r,J=box_resid_jac(th,dim,d,idx)
    for _ in range(it):
        if np.abs(r).max()<tol: break
        A=J.T@J;g=J.T@r;ok=False
        for _ in range(25):
            try: s=np.linalg.solve(A+lam*(np.diag(np.diag(A))+1e-14*np.eye(len(th))),-g)
            except np.linalg.LinAlgError: lam*=4;continue
            tn=np.clip(th+s,1e-4,np.pi-1e-4);rn=box_resid_jac(tn,dim,d,idx,False)
            if rn@rn<r@r: th=tn;r,J=box_resid_jac(th,dim,d,idx);lam=max(lam/4,1e-14);ok=True;break
            lam*=4
        if not ok:break
    return th,r
def box_start(N, dim):
    m=int(np.ceil(N**(1/dim)-1e-12))
    g=(np.arange(m)+.5)*np.pi/m
    pts=np.array(list(itertools.product(g,repeat=dim)))
    rho=np.prod(np.sin(pts),1)
    drop=len(pts)-N
    order=np.argsort(rho,kind='stable')
    keep=np.sort(order[drop:])
    return pts[keep]
def box_rule(dim, d, nmax=None):
    K=len(box_basis_idx(dim,d)); N0=int(np.ceil(K/dim))
    for N in range(N0,(nmax or N0*4)):
        th,r=box_lm(box_start(N, dim).ravel(), dim, d)
        if np.abs(r).max()<1e-13:
            th=th.reshape(N,dim);x=np.cos(th);g=np.prod(np.sin(th),1);w=2.0**dim*g/g.sum()
            D=np.linalg.norm(x[:,None]-x[None],axis=2)+np.eye(N)
            if D.min()>1e-5: return N,x,w
    return None


# ---- tetrahedron (sphere angles of u on S^3, lambda = u^2)
_tc = {}
_texps = {}
_traw = {}
def tetra_setup(d):
    if d in _tc: return _tc[d]
    m=d+3;x,w=leggauss(m);x=(x+1)/2;w=w/2
    U,V,Q=np.meshgrid(x,x,x,indexing='ij');WU,WV,WQ=np.meshgrid(w,w,w,indexing='ij')
    l1=U.ravel();l2=((1-U)*V).ravel();l3=((1-U)*(1-V)*Q).ravel()
    W=(WU*WV*WQ*(1-U)**2*(1-V)).ravel();W/=W.sum()
    P=np.stack([l1,l2,l3,1-l1-l2-l3],1)
    exps=[e for e in itertools.product(range(d+1),repeat=3) if sum(e)<=d]
    _texps[d]=exps
    def cols(P):
        T=[np.cos(np.outer(np.arccos(np.clip(2*P[:,a]-1,-1,1)),np.arange(d+1))) for a in range(3)]
        if tensor_rows_fast is not None:
            return tensor_rows(np.asarray(T).transpose(0,2,1),exps).T
        return np.stack([T[0][:,i]*T[1][:,j]*T[2][:,k] for i,j,k in exps],1)
    A=np.sqrt(W)[:,None]*cols(P)
    Uu,S,Vt=np.linalg.svd(A,full_matrices=False)
    k=int((S>1e-11*S[0]).sum())
    _tc[d]=(cols,Vt[:k].T/S[:k],np.sqrt(W)@Uu[:,:k],k)
    _traw[d]=W@cols(P)
    return _tc[d]
def tetra_pts(p):
    p=p.reshape(-1,3);a,b,c=p[:,0],p[:,1],p[:,2]
    u=np.stack([np.cos(a),np.sin(a)*np.cos(b),np.sin(a)*np.sin(b)*np.cos(c),np.sin(a)*np.sin(b)*np.sin(c)],1)
    return u*u
def tetra_resid(p, d, raw=False):
    cols,T,tgt,k=tetra_setup(d);P=tetra_pts(p);g=np.sqrt(P.prod(1));w=g/g.sum()
    if raw:
        return w @ cols(P) - _traw[d]
    return w @(cols(P)@T)-tgt
def tetra_resid_jac(p, d, raw=False):
    """Residual and its analytic Jacobian with respect to the sphere angles of all nodes."""
    cols, T, tgt, k = tetra_setup(d)
    exps = _texps[d]
    if raw:
        T, tgt = np.eye(len(exps)), _traw[d]
    q = p.reshape(-1, 3)
    n = len(q)
    a, b, c = q[:, 0], q[:, 1], q[:, 2]
    u = np.stack([np.cos(a), np.sin(a) * np.cos(b), np.sin(a) * np.sin(b) * np.cos(c), np.sin(a) * np.sin(b) * np.sin(c)], 1)
    du = np.zeros((n, 4, 3))
    du[:, 0, 0] = -np.sin(a)
    du[:, 1, 0] = np.cos(a) * np.cos(b)
    du[:, 1, 1] = -np.sin(a) * np.sin(b)
    du[:, 2, 0] = np.cos(a) * np.sin(b) * np.cos(c)
    du[:, 2, 1] = np.sin(a) * np.cos(b) * np.cos(c)
    du[:, 2, 2] = -np.sin(a) * np.sin(b) * np.sin(c)
    du[:, 3, 0] = np.cos(a) * np.sin(b) * np.sin(c)
    du[:, 3, 1] = np.sin(a) * np.cos(b) * np.sin(c)
    du[:, 3, 2] = np.sin(a) * np.sin(b) * np.cos(c)
    lam = u * u
    dlam = 2 * u[:, :, None] * du                       # (n, 4, 3)
    g = np.abs(u.prod(1))
    dg = g[:, None] * (du / u[:, :, None]).sum(1)       # (n, 3)
    S = g.sum()
    # Chebyshev values and derivatives in t_a = 2 lambda_a - 1, a = 0..2
    Tv = np.empty((3, d + 1, n))
    Td = np.empty((3, d + 1, n))
    for ax in range(3):
        t = 2 * lam[:, ax] - 1
        Tv[ax, 0] = 1
        Tv[ax, 1:] = 0
        Uv = np.empty((d + 1, n))
        Uv[0] = 1
        if d >= 1:
            Tv[ax, 1] = t
            Uv[1] = 2 * t
        for m in range(2, d + 1):
            Tv[ax, m] = 2 * t * Tv[ax, m - 1] - Tv[ax, m - 2]
            Uv[m] = 2 * t * Uv[m - 1] - Uv[m - 2]
        Td[ax, 0] = 0
        for m in range(1, d + 1):
            Td[ax, m] = 2 * m * Uv[m - 1]
    ei = np.array(exps)
    Phi_raw = tensor_rows(Tv,ei) if tensor_rows_fast is not None else Tv[0][ei[:, 0]] * Tv[1][ei[:, 1]] * Tv[2][ei[:, 2]]          # (E, n)
    Phi = T.T @ Phi_raw                                                     # (k, n)
    A = Phi @ g
    r = (Phi @ g) / S - tgt
    J = np.empty((Phi.shape[0], n, 3))
    dPhi_dlam = []
    for ax in range(3):
        if tensor_axis_fast is not None:
            raw=tensor_axis(Tv,Td,ei,ax)
        else:
            others = [x for x in range(3) if x != ax]
            raw = Td[ax][ei[:, ax]] * Tv[others[0]][ei[:, others[0]]] * Tv[others[1]][ei[:, others[1]]]
        dPhi_dlam.append(T.T @ raw)                                         # (k, n)
    for pp in range(3):
        dPhi = sum(dPhi_dlam[ax] * dlam[:, ax, pp] for ax in range(3))
        J[:, :, pp] = (dPhi * g + Phi * dg[:, pp]) / S - np.outer(A, dg[:, pp]) / S ** 2
    return r, J.reshape(Phi.shape[0], 3 * n)


def tetra_lm(p, d, it=80, tol=TETRA_TOL):
    f, J = tetra_resid_jac(p, d)
    lam = 1e-2
    for _ in range(it):
        if np.abs(f).max() < tol:
            break
        A = J.T @ J
        g = J.T @ f
        ok = False
        for _ in range(25):
            s = np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-14 * np.eye(len(p))), -g)
            pn = p + s
            fn = tetra_resid(pn, d)
            if fn @ fn < f @ f:
                p = pn
                f, J = tetra_resid_jac(p, d)
                lam = max(lam / 4, 1e-14)
                ok = True
                break
            lam *= 4
        if not ok:
            break
    return p, f


def tetra_polish(p, d, steps=12):
    """Gauss-Newton steps on the moment residual in the accurate orthonormal basis of code/cubature_atlas.py
    (complex-step derivatives; the basis of tetra_setup loses digits to rounding, the build and the proof measure
    like this one). Returns the new angles and the residual."""
    import cubature_atlas as ca
    B = ca.Basis("tetra", d, check_ortho=False)

    def rule(q):
        u = np.stack([np.cos(q[:, 0]), np.sin(q[:, 0]) * np.cos(q[:, 1]),
                      np.sin(q[:, 0]) * np.sin(q[:, 1]) * np.cos(q[:, 2]), np.sin(q[:, 0]) * np.sin(q[:, 1]) * np.sin(q[:, 2])], 1)
        g = u.prod(1) * np.sign(u.real.prod(1))
        lam = u * u
        return lam[:, 1:], g / g.sum() / 6

    def res(pp):
        X, w = rule(pp.reshape(-1, 3))
        return ca.residual(B, X, w)

    f = res(p)
    for _ in range(steps):
        if np.abs(f).max() < 1e-14:
            break
        J = np.empty((len(f), len(p)))
        for j in range(len(p)):
            pc = p.astype(complex)
            pc[j] += 1e-30j
            J[:, j] = res(pc).imag / 1e-30
        s = np.linalg.lstsq(J, -f, rcond=1e-13)[0]
        fn = res(p + s)
        if np.abs(fn).max() >= np.abs(f).max():
            break
        p, f = p + s, fn
    return p, f


def tetra_start(N, extra=0):
    """Barycentric lattice with the smallest m that has at least N interior points (m + extra for a finer one);
    the points closest to the boundary are removed until N are left."""
    m = 4
    while True:
        L = [c for c in itertools.product(range(1, m), repeat=4) if sum(c) == m]
        if len(L) >= N:
            break
        m += 1
    if extra:
        m += extra
        L = [c for c in itertools.product(range(1, m), repeat=4) if sum(c) == m]
    P = np.array(L, float) / m
    g = P.prod(1)
    order = np.argsort(g, kind="stable")
    P = P[np.sort(order[len(L) - N:])]
    u = np.sqrt(P)
    a = np.arccos(np.clip(u[:, 0], -1, 1))
    b = np.arctan2(np.hypot(u[:, 2], u[:, 3]), u[:, 1])
    c = np.arctan2(u[:, 3], u[:, 2])
    return np.stack([a, b, c], 1).ravel()


def tetra_rule(d, nmax=None):
    k=tetra_setup(d)[3]-1;N0=int(np.ceil(k/3))
    for N in range(N0,nmax or 4*N0):
        for extra in (0, 1, 2):
            p, f = tetra_lm(tetra_start(N, extra), d)
            if np.abs(f).max() < TETRA_GATE:
                break
        if np.abs(f).max() < TETRA_GATE:
            p, fraw = tetra_polish(p, d)
            if np.abs(fraw).max() > 1e-13:
                continue
            P=tetra_pts(p);D=np.linalg.norm(P[:,None]-P[None],axis=2)+np.eye(N)
            if D.min() > 1e-5:
                g = np.sqrt(P.prod(1))
                return N, P[:, 1:], g / g.sum() / 6
    return None


# ---- pyramid (0 <= z <= 1, |x|, |y| <= 1 - z) ---------------------------------------------------
# Theoretical weight (Joerg's choice): rho = sqrt(product of the five facet distances)
#   = sqrt(z ((1 - z)^2 - x^2) ((1 - z)^2 - y^2)), as sqrt(prod lambda) on the simplices and prod sqrt(1 - x^2) on the boxes.
# Unknowns are the angles a, b, c of x = (1 - z) cos a, y = (1 - z) cos b, z = (1 - cos c) / 2 (a start with evenly spread angles).
_pc = {}


def pyramid_setup(d):
    if d in _pc:
        return _pc[d]
    xg, wg = leggauss(d + 3)
    xs, ws = xg, wg                       # xi, eta in [-1, 1]
    ts, wt = (xg + 1) / 2, wg / 2        # t = 1 - z in [0, 1], weight t^2
    XI, ET, TT = np.meshgrid(xs, xs, ts, indexing="ij")
    W = (ws[:, None, None] * ws[None, :, None] * wt[None, None, :] * TT ** 2)
    x, y, z = (XI * (1 - 0) * TT).ravel(), (ET * TT).ravel(), (1 - TT).ravel()
    W = W.ravel() / W.sum()
    exps = [e for e in itertools.product(range(d + 1), repeat=3) if sum(e) <= d]

    def cols(X):
        T = [np.cos(np.outer(np.arccos(np.clip(t, -1, 1)), np.arange(d + 1))) for t in (X[:, 0], X[:, 1], 2 * X[:, 2] - 1)]
        if tensor_rows_fast is not None:
            return tensor_rows(np.asarray(T).transpose(0,2,1),exps).T
        return np.stack([T[0][:, i] * T[1][:, j] * T[2][:, k] for i, j, k in exps], 1)

    A = np.sqrt(W)[:, None] * cols(np.stack([x, y, z], 1))
    Uu, S, Vt = np.linalg.svd(A, full_matrices=False)
    k = int((S > 1e-11 * S[0]).sum())
    _pc[d] = (cols, Vt[:k].T / S[:k], np.sqrt(W) @ Uu[:, :k], k)
    return _pc[d]


def pyramid_pts(p):
    q = p.reshape(-1, 3)
    z = (1 - np.cos(q[:, 2])) / 2
    t = 1 - z
    x, y = t * np.cos(q[:, 0]), t * np.cos(q[:, 1])
    g = np.sqrt(np.maximum(z * (t * t - x * x) * (t * t - y * y), 0.0))
    return np.stack([x, y, z], 1), g


def pyramid_resid(p, d):
    cols, T, tgt, _ = pyramid_setup(d)
    X, g = pyramid_pts(p)
    return (g / g.sum()) @ (cols(X) @ T) - tgt


def pyramid_start(N):
    m = int(np.ceil(N ** (1 / 3) - 1e-12))
    gr = (np.arange(m) + 0.5) * np.pi / m
    pts = np.array(list(itertools.product(gr, repeat=3)))
    g = np.abs(np.sin(pts).prod(1))
    keep = np.sort(np.argsort(g, kind="stable")[len(pts) - N:])
    return pts[keep].ravel()


def pyramid_rule(d, nmax=None):
    k = pyramid_setup(d)[3] - 1
    n0 = int(np.ceil(k / 3))
    for N in range(n0, nmax or 4 * n0):
        p, f = lm(lambda q: pyramid_resid(q, d), pyramid_start(N), it=80, tol=1e-12)
        if np.abs(f).max() < 1e-12:
            X, g = pyramid_pts(p)
            D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(N)
            if D.min() > 1e-5 and np.all(X[:, 2] > 0) and np.all(X[:, 2] < 1):
                return N, X, g / g.sum() * (4 / 3)
    return None



# ---- files --------------------------------------------------------------------------------------
def write_rule(out, domain, degree, X, w, method, command):
    from rule_io import dumps_rule
    code = {"interval": "C1", "triangle": "T2", "square": "C2", "cube": "C3", "tetra": "T3", "pyramid": "P3"}[domain]
    rid = "CA-%s-%02d-%d-PI-TW" % (code, degree, len(w))
    rule = {"id": rid, "family": "theoretical_weights", "domain": domain, "dimension": X.shape[1], "degree": degree,
            "points": len(w), "quality": "PI", "origin": "found", "method": method,
            "reproduce": {"script": "code/theoretical_weights.py", "seed": None, "command": command},
            "status": "unproven", "nodes": [list(map(float, r)) for r in X], "weights": [float(v) for v in w]}
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, rid + ".json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps_rule(rule))
    return path


def parse_range(s):
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["interval", "square", "triangle", "cube", "tetra", "pyramid"], required=True)
    ap.add_argument("--degrees", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    found = {}
    for d in parse_range(a.degrees):
        if a.domain == "interval":
            r = interval_rule(d)
        elif a.domain in ("square", "cube"):
            r = box_rule(2 if a.domain == "square" else 3, d)
            if r is not None:
                r = (r[0], r[1], r[2])
        elif a.domain == "triangle":
            import cubature_generic as cg
            z = cg.counting_value("simplex", 2, d)
            r = triangle_rule(d, z, 4 * z)
        elif a.domain == "pyramid":
            r = pyramid_rule(d)
        else:
            r = tetra_rule(d)
        print(a.domain, d, None if r is None else r[0], flush=True)
        if r is not None:
            found[d] = r
    methods = {
        "pyramid": "Weights w_i = (4/3) rho_i / sum_j rho_j, rho = sqrt(z ((1-z)^2-x^2) ((1-z)^2-y^2)) = sqrt of the product of the five facet distances (not unknowns), only the nodes solved with Levenberg-Marquardt in the angles x = (1-z) cos a, y = (1-z) cos b, z = (1 - cos c)/2; start: angle lattice with the nodes closest to the boundary removed",
        "interval": "Symmetric nodes, weights w_i = 2 sqrt(1-x_i^2) / sum_j sqrt(1-x_j^2) (not unknowns), only the nodes solved with Levenberg-Marquardt in the angle theta = arccos x from equal-angle starts",
        "square": "Weights w_i = 4 rho_i / sum_j rho_j, rho = sqrt((1-x^2)(1-y^2)) (not unknowns), only the nodes solved with Levenberg-Marquardt in the angles x = cos theta; start: angle lattice (i+1/2) pi/m with the corner nodes removed",
        "cube": "Weights w_i = 8 rho_i / sum_j rho_j, rho = sqrt((1-x^2)(1-y^2)(1-z^2)) (not unknowns), only the nodes solved with Levenberg-Marquardt in the angles x = cos theta; start: angle lattice (i+1/2) pi/m with the corner nodes removed",
        "triangle": "C3 symmetric, weights w_i = (1/2) sqrt(l1 l2 l3)_i / sum_j sqrt(l1 l2 l3)_j (not unknowns), only the nodes solved with Levenberg-Marquardt in the sphere angles (lambda = u^2) from the ring start of code/triangle_ring_start.py",
        "tetra": "Weights w_i = (1/6) sqrt(l1 l2 l3 l4)_i / sum_j sqrt(l1 l2 l3 l4)_j (not unknowns), only the nodes solved with Levenberg-Marquardt in the sphere angles (lambda = u^2); start: barycentric lattice with the nodes closest to the boundary removed",
    }
    for d, (n, X, w) in sorted(found.items()):
        if any(n2 <= n for d2, (n2, _, _) in found.items() if d2 > d):
            print("degree %d (%d nodes) is covered by a higher degree with at most as many nodes, not stored" % (d, n))
            continue
        cmd = "python code/theoretical_weights.py --domain %s --degrees %d --out %s" % (a.domain, d, a.out)
        print(write_rule(a.out, a.domain, d, np.asarray(X).reshape(len(w), -1), w, methods[a.domain], cmd), flush=True)


if __name__ == "__main__":
    main()
