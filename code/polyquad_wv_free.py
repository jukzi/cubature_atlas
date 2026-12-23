#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Adaptation of PyFR/Polyquad (Copyright 2014, 2025 Freddie Witherden;
# pinned upstream 17da45536a1d4c33e61801a901a40685a41c3a6c).
# Adaptation by ChatGPT, 2026. No warranty. See polyquad_wv_free.COPYING.
"""Unrestricted orthogonal-basis variable projection with compiled damped LM.

Every node has independent Cartesian coordinates. No orbit or symmetry is
enforced. Uses the full total-degree orthogonal basis in the reference
coordinates and positive-weight/boundary residuals.
"""

import argparse
import json
import sys
import time
from functools import lru_cache

import numpy as np
from numba import njit

SHAPES = {
    "tri": (0, 2, 2.0),
    "quad": (1, 2, 4.0),
    "tet": (2, 3, 4 / 3),
    "hex": (3, 3, 8.0),
    "pyr": (4, 3, 8 / 3),
}


@lru_cache(maxsize=32)
def full_plan(shape, q):
    code, dim, _ = SHAPES[shape]
    if dim == 2:
        ind = np.array(
            [(i, j, 0) for i in range(q + 1) for j in range(q - i + 1)], dtype=np.int64
        )
    else:
        ind = np.array(
            [
                (i, j, k)
                for i in range(q + 1)
                for j in range(q - i + 1)
                for k in range(q - i - j + 1)
            ],
            dtype=np.int64,
        )
    i, j, k = ind.T
    if code == 0:
        norm = 0.5 * np.sqrt((2 * i + 1) * (2 * i + 2 * j + 2))
    elif code == 1:
        norm = np.sqrt((i + 0.5) * (j + 0.5))
    elif code == 2:
        norm = np.sqrt((2 * (k + j + i) + 3) * (i + j + 1) * (4 * i + 2)) * 2 ** (-1.5)
    elif code == 3:
        norm = np.sqrt((i + 0.5) * (j + 0.5) * (k + 0.5))
    else:
        norm = np.sqrt(0.5 * (2 * (k + j + i) + 3) * (i + 0.5) * (j + 0.5))
    ja = np.full(2 * q + 3, -1, dtype=np.int64)
    jb = ja.copy()
    if code in (0, 2):
        np.maximum.at(ja, 2 * i + 1, j)
    if code in (2, 4):
        np.maximum.at(jb, 2 * (i + j + 1), k)
    coef = np.zeros((len(ja), q + 1, 3))
    for a in range(len(ja)):
        for n in range(2, max(ja[a], jb[a]) + 1):
            u = a + 2 * n
            v = n * (a + n)
            coef[a, n] = (
                u * (u - 1) / (2 * v),
                -(u - 1) * a * a / (2 * v * (u - 2)),
                u * (a + n - 1) * (n - 1) / (v * (u - 2)),
            )
    return code, ind, norm, ja, jb, coef


@lru_cache(maxsize=16)
def free_layout(dim, n):
    offs = np.zeros((n, dim))
    mats = np.zeros((n, dim, 3))
    for j in range(dim):
        mats[:, j, j] = 1.0
    return (
        offs,
        mats,
        np.ones(n, dtype=np.int64),
        np.ones(n, dtype=np.int64),
        np.full(n, dim, dtype=np.int64),
        np.arange(n, dtype=np.int64) * dim,
    )


def free_matrix(shape, q, points, grad=True):
    code, ind, norm, ja, jb, coef = full_plan(shape, q)
    x = np.ascontiguousarray(points, dtype=np.float64)
    n, dim = x.shape
    return _orbit_kernel(
        code, q, x.ravel(), *free_layout(dim, n), ind, norm, ja, jb, coef, grad
    )


@njit(cache=True)
def _hleg(u, t, L, Lu, Lt, grad, leg_a, leg_b):
    L[0] = 1.0
    if grad:
        Lu[0] = 0.0
        Lt[0] = 0.0
    if len(L) > 1:
        L[1] = u
        if grad:
            Lu[1] = 1.0
            Lt[1] = 0.0
    ts = t * t
    for n in range(2, len(L)):
        a = leg_a[n]
        b = leg_b[n]
        L[n] = a * u * L[n - 1] - b * ts * L[n - 2]
        if grad:
            Lu[n] = a * (L[n - 1] + u * Lu[n - 1]) - b * ts * Lu[n - 2]
            Lt[n] = a * u * Lt[n - 1] - b * (2 * t * L[n - 2] + ts * Lt[n - 2])


@njit(cache=True)
def _hjac(u, t, limits, coef, J, Ju, Jt, grad):
    ts = t * t
    for a in range(len(limits)):
        if limits[a] < 0:
            continue
        J[a, 0] = 1.0
        if grad:
            Ju[a, 0] = 0.0
            Jt[a, 0] = 0.0
        if limits[a] > 0:
            J[a, 1] = ((a + 2) * u + a * t) / 2.0
            if grad:
                Ju[a, 1] = (a + 2) / 2.0
                Jt[a, 1] = a / 2.0
        for n in range(2, limits[a] + 1):
            A, B, C = coef[a, n]
            v = A * u - B * t
            J[a, n] = v * J[a, n - 1] - C * ts * J[a, n - 2]
            if grad:
                Ju[a, n] = A * J[a, n - 1] + v * Ju[a, n - 1] - C * ts * Ju[a, n - 2]
                Jt[a, n] = (
                    -B * J[a, n - 1]
                    + v * Jt[a, n - 1]
                    - C * (2 * t * J[a, n - 2] + ts * Jt[a, n - 2])
                )


@njit(cache=True)
def _orbit_kernel(
    code, q, x, offs, mats, mults, groups, nargs, starts, ind, norm, ja, jb, coef, grad
):
    m = len(ind)
    nw = len(groups)
    A = np.zeros((nw, m))
    G = np.zeros((len(x), m)) if grad else np.empty((0, m))
    qi = np.max(ind[:, 0]) + 1
    qj = np.max(ind[:, 1]) + 1
    qk = np.max(ind[:, 2]) + 1
    leg_a = np.empty(q + 1)
    leg_b = np.empty(q + 1)
    for n in range(2, q + 1):
        leg_a[n] = (2 * n - 1) / n
        leg_b[n] = (n - 1) / n
    L1 = np.empty(qi)
    L1u = np.empty(qi)
    L1t = np.empty(qi)
    L2 = np.empty(qj)
    L2u = np.empty(qj)
    L2t = np.empty(qj)
    L3 = np.empty(qk)
    L3u = np.empty(qk)
    L3t = np.empty(qk)
    J1 = np.empty((len(ja), q + 1))
    J1u = np.empty_like(J1)
    J1t = np.empty_like(J1)
    J2 = np.empty((len(jb), q + 1))
    J2u = np.empty_like(J2)
    J2t = np.empty_like(J2)
    point = 0
    for orb in range(nw):
        na = nargs[orb]
        start = starts[orb]
        for _ in range(groups[orb]):
            p, r = offs[point, 0], offs[point, 1]
            z = offs[point, 2] if offs.shape[1] > 2 else 0.0
            for arg in range(na):
                val = x[start + arg]
                p += mats[point, 0, arg] * val
                r += mats[point, 1, arg] * val
                if offs.shape[1] > 2:
                    z += mats[point, 2, arg] * val
            if code == 0 or code == 5:
                t = (1 - r) * 0.5
                u = 1 + p - t
                _hleg(u, t, L1, L1u, L1t, grad, leg_a, leg_b)
                _hjac(r, 1.0, ja, coef, J1, J1u, J1t, grad)
                if code == 5:
                    _hleg(z, 1.0, L3, L3u, L3t, grad, leg_a, leg_b)
            elif code == 1 or code == 3:
                _hleg(p, 1.0, L1, L1u, L1t, grad, leg_a, leg_b)
                _hleg(r, 1.0, L2, L2u, L2t, grad, leg_a, leg_b)
                if code == 3:
                    _hleg(z, 1.0, L3, L3u, L3t, grad, leg_a, leg_b)
            elif code == 2:
                s = -(r + z) * 0.5
                u = 1 + p - s
                t = (1 - z) * 0.5
                v = 1 + r - t
                _hleg(u, s, L1, L1u, L1t, grad, leg_a, leg_b)
                _hjac(v, t, ja, coef, J1, J1u, J1t, grad)
                _hjac(z, 1.0, jb, coef, J2, J2u, J2t, grad)
            else:
                t = (1 - z) * 0.5
                _hleg(p, t, L1, L1u, L1t, grad, leg_a, leg_b)
                _hleg(r, t, L2, L2u, L2t, grad, leg_a, leg_b)
                _hjac(z, 1.0, jb, coef, J2, J2u, J2t, grad)
            for row in range(m):
                i, j, k = ind[row]
                gx, gy, gz = 0.0, 0.0, 0.0
                if code == 0 or code == 5:
                    alpha = 2 * i + 1
                    l = L1[i]
                    f = J1[alpha, j]
                    value = l * f
                    if grad:
                        gx = L1u[i] * f
                        gy = 0.5 * (L1u[i] - L1t[i]) * f + l * J1u[alpha, j]
                    if code == 5:
                        if grad:
                            gz = value * L3u[k]
                            gx *= L3[k]
                            gy *= L3[k]
                        value *= L3[k]
                elif code == 1 or code == 3:
                    l = L1[i]
                    f = L2[j]
                    value = l * f
                    if grad:
                        gx = L1u[i] * f
                        gy = l * L2u[j]
                    if code == 3:
                        if grad:
                            gz = value * L3u[k]
                            gx *= L3[k]
                            gy *= L3[k]
                        value *= L3[k]
                elif code == 2:
                    alpha = 2 * i + 1
                    beta = 2 * (i + j + 1)
                    l = L1[i]
                    f = J1[alpha, j]
                    g = J2[beta, k]
                    value = l * f * g
                    if grad:
                        gx = L1u[i] * f * g
                        common = 0.5 * (L1u[i] - L1t[i]) * f * g
                        gy = common + l * J1u[alpha, j] * g
                        gz = (
                            common
                            + 0.5 * l * (J1u[alpha, j] - J1t[alpha, j]) * g
                            + l * f * J2u[beta, k]
                        )
                else:
                    beta = 2 * (i + j + 1)
                    l = L1[i]
                    f = L2[j]
                    g = J2[beta, k]
                    value = l * f * g
                    if grad:
                        gx = L1u[i] * f * g
                        gy = l * L2u[j] * g
                        gz = -0.5 * (L1t[i] * f + l * L2t[j]) * g + l * f * J2u[beta, k]
                A[orb, row] += mults[point] * norm[row] * value
                if grad:
                    for arg in range(na):
                        deriv = gx * mats[point, 0, arg] + gy * mats[point, 1, arg]
                        if offs.shape[1] > 2:
                            deriv += gz * mats[point, 2, arg]
                        G[start + arg, row] += mults[point] * norm[row] * deriv
            point += 1
    return A.T, G.T


@njit(cache=True)
def _upper_vec(R, b):
    x = b.copy()
    for i in range(len(x) - 1, -1, -1):
        for j in range(i + 1, len(x)):
            x[i] -= R[i, j] * x[j]
        x[i] /= R[i, i]
    return x


@njit(cache=True)
def _lower_trans_vec(R, b):
    x = b.copy()
    for i in range(len(x)):
        for j in range(i):
            x[i] -= R[j, i] * x[j]
        x[i] /= R[i, i]
    return x


@njit(cache=True)
def _lower_trans_matrix(R, E):
    V = E.copy()
    for i in range(R.shape[0]):
        for j in range(i):
            for k in range(E.shape[1]):
                V[i, k] -= R[j, i] * V[j, k]
        for k in range(E.shape[1]):
            V[i, k] /= R[i, i]
    return V


@njit(cache=True)
def _clip(v, lo, hi):
    return min(max(v, lo), hi)


@njit(cache=True)
def _clamp_free(code, dim, a, b, c, margin):
    if code == 1 or code == 3:
        a = _clip(a, -1 + margin, 1 - margin)
        b = _clip(b, -1 + margin, 1 - margin)
        if dim == 3:
            c = _clip(c, -1 + margin, 1 - margin)
    elif code == 0 or code == 2:
        # Simplex reference coordinates are 2 lambda_i - 1.
        u = _clip((a + 1) * 0.5, margin, 1 - dim * margin)
        v = _clip((b + 1) * 0.5, margin, 1 - u - (dim - 1) * margin)
        a = 2 * u - 1
        b = 2 * v - 1
        if dim == 3:
            t = _clip((c + 1) * 0.5, margin, 1 - u - v - margin)
            c = 2 * t - 1
    else:
        c = _clip(c, -1 + margin, 1 - 4 * margin)
        t = (1 - c) * 0.5 - margin
        a = _clip(a, -t, t)
        b = _clip(b, -t, t)
    return a, b, c


@njit(cache=True)
def _node_violation(code, dim, a, b, c, margin):
    u, v, w = _clamp_free(code, dim, a, b, c, margin)
    return (a - u) ** 2 + (b - v) ** 2 + ((c - w) ** 2 if dim == 3 else 0.0)


@njit(cache=True)
def _penalty_free(code, dim, x, margin):
    n = len(x) // dim
    local = np.empty(n)
    g = np.zeros(len(x))
    total = 0.0
    for i in range(n):
        pos = i * dim
        a = x[pos]
        b = x[pos + 1]
        c = x[pos + 2] if dim == 3 else 0.0
        v = _node_violation(code, dim, a, b, c, margin)
        local[i] = v
        total += v
    penalty = np.sqrt(total)
    eps = np.sqrt(np.finfo(np.float64).eps)
    for i in range(n):
        pos = i * dim
        a = x[pos]
        b = x[pos + 1]
        c = x[pos + 2] if dim == 3 else 0.0
        for j in range(dim):
            h = eps * max(1.0, abs(x[pos + j]))
            new = _node_violation(
                code,
                dim,
                a + h if j == 0 else a,
                b + h if j == 1 else b,
                c + h if j == 2 else c,
                margin,
            )
            norm = np.sqrt(max(0.0, total - local[i] + new))
            denom = (norm + penalty) * h
            if denom != 0:
                g[pos + j] = (new - local[i]) / denom
    return penalty, g


@njit(cache=True)
def _penalty_vector(code, dim, x, margin):
    # Independent Cartesian hinge residuals have the same squared boundary
    # cost as the scalar norm, but retain local Gauss-Newton curvature.
    k = len(x)
    n = k // dim
    res = np.empty(k)
    G = np.zeros((k, k))
    eps = np.sqrt(np.finfo(np.float64).eps)
    for i in range(n):
        pos = i * dim
        a = x[pos]
        b = x[pos + 1]
        c = x[pos + 2] if dim == 3 else 0.0
        u, v, w = _clamp_free(code, dim, a, b, c, margin)
        res[pos] = a - u
        res[pos + 1] = b - v
        if dim == 3:
            res[pos + 2] = c - w
        for j in range(dim):
            h = eps * max(1.0, abs(x[pos + j]))
            aa = a + h if j == 0 else a
            bb = b + h if j == 1 else b
            cc = c + h if j == 2 else c
            uu, vv, ww = _clamp_free(code, dim, aa, bb, cc, margin)
            G[pos, pos + j] = (aa - uu - res[pos]) / h
            G[pos + 1, pos + j] = (bb - vv - res[pos + 1]) / h
            if dim == 3:
                G[pos + 2, pos + j] = (cc - ww - res[pos + 2]) / h
    return res, G


@njit(cache=True)
def _free_state(
    code,
    q,
    dim,
    x,
    offs,
    mats,
    mults,
    groups,
    nargs,
    starts,
    ind,
    norm,
    ja,
    jb,
    coef,
    b,
    margin,
    floor,
    vector_penalty,
):
    A, G = _orbit_kernel(
        code,
        q,
        x,
        offs,
        mats,
        mults,
        groups,
        nargs,
        starts,
        ind,
        norm,
        ja,
        jb,
        coef,
        True,
    )
    m, n = A.shape
    k = len(x)
    emptyQ = np.empty((m, n))
    emptyR = np.empty((n, n))
    emptyw = np.empty(n)
    rows = m + n + k if vector_penalty else m + 2
    emptyr = np.empty(rows)
    emptygp = np.empty((k, k)) if vector_penalty else np.empty((1, k))
    if m < n or not np.isfinite(A).all() or not np.isfinite(G).all():
        return False, A, G, emptyQ, emptyR, emptyw, emptyr, emptygp
    A = np.asfortranarray(A)
    G = np.asfortranarray(G)
    Q, R = np.linalg.qr(A)
    Q = np.asfortranarray(Q)
    R = np.ascontiguousarray(R)
    diag = np.abs(np.diag(R))
    if np.max(diag) == 0 or np.min(diag) < 1e-12 * np.max(diag):
        return False, A, G, Q, R, emptyw, emptyr, emptygp
    w = _upper_vec(R, Q.T @ b)
    if not np.isfinite(w).all() or np.linalg.norm(w) > 1e8:
        return False, A, G, Q, R, w, emptyr, emptygp
    r = np.empty(rows)
    r[:m] = A @ w - b
    if vector_penalty:
        r[m : m + n] = np.minimum(w - floor, 0.0)
        boundary, gp = _penalty_vector(code, dim, x, margin)
        r[m + n :] = boundary
    else:
        r[m] = np.minimum(w - floor, 0.0).sum()
        penalty, g = _penalty_free(code, dim, x, margin)
        r[-1] = penalty
        gp = g.reshape(1, k)
    return np.isfinite(r).all(), A, G, Q, R, w, r, gp


@njit(cache=True)
def _free_jac(A, G, Q, R, w, r, gp, rmap, floor, vector_penalty):
    m, n = A.shape
    k = G.shape[1]
    D = np.ascontiguousarray(G) * w[rmap].reshape(1, -1)
    E = np.zeros((n, k))
    t = r[:m] @ G
    for j in range(k):
        E[rmap[j], j] = t[j]
    V = _lower_trans_matrix(R, E)
    C = Q.T @ D + V
    if vector_penalty:
        J = np.zeros((m + n + k, k))
        J[:m, :] = D - Q @ C
        if np.any(w < floor):
            dw = np.linalg.solve(R, -C)
            for i in range(n):
                if w[i] < floor:
                    J[m + i, :] = dw[i, :]
        J[m + n :, :] = gp
    else:
        J = np.empty((m + 2, k))
        J[:m, :] = D - Q @ C
        mask = (w < floor).astype(np.float64)
        z = _lower_trans_vec(R, mask)
        J[m, :] = -z @ C
        J[-1, :] = gp[0, :]
    return J


@njit(cache=True)
def _free_lm(
    code,
    q,
    dim,
    x,
    offs,
    mats,
    mults,
    groups,
    nargs,
    starts,
    ind,
    norm,
    ja,
    jb,
    coef,
    b,
    rmap,
    margin,
    floor,
    budget,
    target,
    initial_damping,
    vector_penalty,
):
    y = x.copy()
    ndof = len(y)
    ok, A, G, Q, R, w, r, gp = _free_state(
        code,
        q,
        dim,
        y,
        offs,
        mats,
        mults,
        groups,
        nargs,
        starts,
        ind,
        norm,
        ja,
        jb,
        coef,
        b,
        margin,
        floor,
        vector_penalty,
    )
    count = 1
    if not ok:
        return y, count, -3, np.inf
    cost = 0.5 * (r @ r)
    mu = initial_damping if np.sqrt(2 * cost) > 0.1 else min(initial_damping, 1e-6)
    nu = 2.0
    eps = np.sqrt(np.finfo(np.float64).eps)
    step_eps = 1e-13
    status = 0
    update = True
    H = np.empty((ndof, ndof))
    g = np.empty(ndof)
    scale = np.ones(ndof)
    for it in range(max(1, budget - 1)):
        if np.sqrt(2 * cost) <= target:
            status = 1
            break
        if update:
            J = _free_jac(A, G, Q, R, w, r, gp, rmap, floor, vector_penalty)
            if not np.isfinite(J).all():
                return y, count, -3, np.sqrt(2 * cost)
            for j in range(ndof):
                scale[j] = max(np.sqrt(np.sum(J[:, j] ** 2)), 1e-10)
            J = J / scale.reshape(1, -1)
            g = J.T @ r
            H = J.T @ J
            if np.max(np.abs(g)) <= 1e-12 * np.sqrt(2 * cost):
                status = 4
                break
            update = False
        M = H.copy()
        for j in range(ndof):
            M[j, j] += mu
        s = np.linalg.solve(M, -g)
        delta = s / scale
        if not np.isfinite(delta).all():
            return y, count, -3, np.sqrt(2 * cost)
        if np.linalg.norm(delta) <= step_eps * (np.linalg.norm(y) + step_eps):
            status = 2
            break
        trial = y + delta
        ok2, A2, G2, Q2, R2, w2, r2, gp2 = _free_state(
            code,
            q,
            dim,
            trial,
            offs,
            mats,
            mults,
            groups,
            nargs,
            starts,
            ind,
            norm,
            ja,
            jb,
            coef,
            b,
            margin,
            floor,
            vector_penalty,
        )
        count += 1
        newcost = 0.5 * (r2 @ r2) if ok2 else np.inf
        pred = -(g @ s) - 0.5 * (s @ (H @ s))
        actual = cost - newcost
        rho = actual / pred if pred > 0 else -1.0
        if ok2 and actual > 0 and rho > 0:
            previous = cost
            y = trial
            A = A2
            G = G2
            Q = Q2
            R = R2
            w = w2
            r = r2
            gp = gp2
            cost = newcost
            mu = max(1e-15, mu * max(1 / 3, 1 - (2 * min(rho, 2.0) - 1) ** 3))
            nu = 2.0
            update = True
            if actual <= eps * previous and pred <= eps * previous:
                status = 3
                break
        else:
            mu *= nu
            nu = min(nu * 2, 1e16)
            if mu > 1e18:
                status = 2
                break
    return y, count, status, np.sqrt(2 * cost)


def minimise(
    shape,
    q,
    points,
    budget=500,
    target=1e-12,
    margin=1e-10,
    weight_floor=1e-12,
    damping=1e-3,
    vector_penalty=False,
):
    code, ind, norm, ja, jb, coef = full_plan(shape, q)
    x = np.ascontiguousarray(points, dtype=np.float64)
    n, dim = x.shape
    b = np.zeros(len(ind))
    b[0] = np.sqrt(SHAPES[shape][2])
    rmap = np.repeat(np.arange(n), dim)
    y, count, status, res = _free_lm(
        code,
        q,
        dim,
        x.ravel(),
        *free_layout(dim, n),
        ind,
        norm,
        ja,
        jb,
        coef,
        b,
        rmap,
        margin,
        weight_floor * SHAPES[shape][2] / n,
        budget,
        target,
        damping,
        vector_penalty,
    )
    return y.reshape(n, dim), count, status, res


def weights(shape, q, points):
    A, _ = free_matrix(shape, q, points, False)
    b = np.zeros(A.shape[0])
    b[0] = np.sqrt(SHAPES[shape][2])
    Q, R = np.linalg.qr(A)
    w = np.linalg.solve(R, Q.T @ b)
    return w, np.linalg.norm(A @ w - b)


def weight_blocks(shape, q, x, rows):
    """Yield every full-frame orthonormal moment row in deterministic slices."""
    import math

    if rows < 1:
        raise ValueError("row-block must be positive")
    code, ind, norm, ja, jb, coef = full_plan(shape, q)
    x = np.ascontiguousarray(x, dtype=np.float64)
    n, dim = x.shape
    layout = free_layout(dim, n)
    for k in range(0, len(ind), rows):
        e = min(k + rows, len(ind))
        A, _ = _orbit_kernel(
            code, q, x.ravel(), *layout, ind[k:e], norm[k:e], ja, jb, coef, False
        )
        b = np.zeros((e - k, 1))
        if k == 0:
            b[0, 0] = math.sqrt(SHAPES[shape][2])
        yield A, b


def weights_tsqr(shape, q, x, rows=2048, verbose=False):
    """Recompute unrestricted weights with row-blocked Householder QR.

    Stack the next basis block under the previous triangular R and apply the
    implicit Q transpose to the stacked RHS with LAPACK. No dense full-frame Q
    or normal equations are formed. Re-evaluate the residual over *all* rows
    at the end; the chosen row count is deterministic replay metadata.
    """
    import math
    from scipy.linalg import solve_triangular
    from scipy.linalg.lapack import dgeqrf, dormqr

    x = np.asarray(x)
    n = len(x)
    R = c = None
    for i, (A, b) in enumerate(weight_blocks(shape, q, x, rows)):
        t = time.monotonic()
        m = len(b)
        if R is None:
            M = np.asfortranarray(A)
            v = np.asfortranarray(b)
        else:
            k = R.shape[0]
            M = np.empty((k + m, n), order="F")
            M[:k], M[k:] = R, A
            v = np.empty((k + m, 1), order="F")
            v[:k], v[k:] = c, b
            del R, c
        del A, b
        f, tau, work, info = dgeqrf(M, lwork=-1, overwrite_a=1)
        if info:
            raise ValueError(("dgeqrf query", info))
        f, tau, work, info = dgeqrf(M, lwork=int(work[0]), overwrite_a=1)
        if info:
            raise ValueError(("dgeqrf", info))
        # Wide early blocks have fewer reflectors than columns.
        z, work, info = dormqr(
            b"L", b"T", f[:, : len(tau)], tau, v, lwork=-1, overwrite_c=1
        )
        if info:
            raise ValueError(("dormqr query", info))
        z, work, info = dormqr(
            b"L", b"T", f[:, : len(tau)], tau, v, lwork=int(work[0]), overwrite_c=1
        )
        if info:
            raise ValueError(("dormqr", info))
        k = min(f.shape)
        R = np.triu(f[:k, :])
        c = z[:k].copy(order="F")
        del M, f, v, z
        if verbose:
            print(
                "TSQR block", i, "seconds", round(time.monotonic() - t, 3), flush=True
            )
    if R is None or R.shape != (n, n):
        raise ValueError("Underdetermined weight system")
    # Match the existing dense LM relative diagonal rank criterion.
    diag = np.abs(np.diag(R))
    if (
        not np.isfinite(diag).all()
        or np.max(diag) == 0
        or np.min(diag) < 1e-12 * np.max(diag)
    ):
        raise ValueError("Rank-deficient TSQR weight system")
    w = solve_triangular(R, c[:, 0], check_finite=False)
    err = 0.0
    for A, b in weight_blocks(shape, q, x, rows):
        r = A @ w - b[:, 0]
        err += r @ r
    return w, math.sqrt(err)


def exact_orbits(x):
    """Partition a finite, unique node set under its exact signed permutations."""
    import itertools

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] not in (2, 3) or not len(x):
        raise ValueError("Nonempty square/cube coordinates required")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite nodes")
    n, dim = x.shape
    # Finite float tuple equality is exact, treating signed zeros as equal.
    lookup = {tuple(row): j for j, row in enumerate(x)}
    if len(lookup) != n:
        raise ValueError("Duplicate nodes")
    parent = np.arange(n)

    def find(j):
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j

    found = []
    for perm in itertools.permutations(range(dim)):
        for sig in itertools.product((-1.0, 1.0), repeat=dim):
            inds = [lookup.get(tuple(row), -1) for row in x[:, perm] * sig]
            if min(inds) < 0 or len(set(inds)) != n:
                continue
            found.append((perm, sig))
            for i, j in enumerate(inds):
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    roots = np.array([find(i) for i in range(n)])
    _, ids = np.unique(roots, return_inverse=True)
    return ids, found


def weights_exact_orbit(shape, q, x, rows=512):
    """Optional full-frame QR with equal weights on exact cube node orbits."""
    import math
    from scipy.sparse import csr_matrix
    from scipy.linalg import solve_triangular, svdvals
    from scipy.linalg.lapack import dgeqrf, dormqr

    if shape != "hex":
        raise ValueError("Exact orbit replay applies only to cube")
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Shape/dimension mismatch")
    orbit, ops = exact_orbits(x)
    g, n = int(orbit.max()) + 1, len(x)
    if len(ops) <= 1 or g >= n:
        raise ValueError("No nontrivial exact cube node action; use dense or TSQR")
    _, ix, _, _, _, _ = full_plan(shape, q)
    if n > len(ix):
        raise ValueError("More weights than moment equations")
    S = csr_matrix((np.ones(n), (orbit, np.arange(n))), shape=(g, n))
    M = np.empty((len(ix), g), order="F")
    v = np.zeros((len(ix), 1), order="F")
    i = 0
    for A, b in weight_blocks(shape, q, x, rows):
        e = i + len(b)
        M[i:e] = (S @ A.T).T
        v[i:e] = b
        if not np.isfinite(M[i:e]).all() or not np.isfinite(b).all():
            raise ValueError("Nonfinite orbit quotient")
        i = e
    if i != len(ix):
        raise ValueError("Incomplete full-frame orbit quotient")
    del A, b
    f, tau, work, info = dgeqrf(M, lwork=-1, overwrite_a=1)
    if info:
        raise ValueError(("dgeqrf query", info))
    f, tau, work, info = dgeqrf(M, lwork=int(work[0]), overwrite_a=1)
    if info:
        raise ValueError(("dgeqrf", info))
    z, work, info = dormqr(b"L", b"T", f, tau, v, lwork=-1, overwrite_c=1)
    if info:
        raise ValueError(("dormqr query", info))
    z, work, info = dormqr(b"L", b"T", f, tau, v, lwork=int(work[0]), overwrite_c=1)
    if info:
        raise ValueError(("dormqr", info))
    R = np.triu(f[:g])
    if R.shape != (g, g) or not np.isfinite(R).all() or not np.isfinite(z).all():
        raise ValueError("Invalid orbit quotient factor")
    # Singular values of the small triangular factor are those of M.
    # Reject numerical rank loss even if the unpivoted diagonals look safe.
    singular = svdvals(R)
    if (
        not np.isfinite(singular).all()
        or singular[0] <= 0
        or singular[-1] < 1e-12 * singular[0]
    ):
        raise ValueError("Rank-deficient orbit quotient")
    c = solve_triangular(R, z[:g, 0], check_finite=False)
    w = c[orbit]
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite orbit weights")
    err = 0.0
    del M, f, v, z
    for A, b in weight_blocks(shape, q, x, rows):
        r = A @ w - b[:, 0]
        err += r @ r
    if not np.isfinite(err):
        raise ValueError("Nonfinite full-frame residual")
    return w, math.sqrt(err)


def estimate_orbit_mib(degree, points, groups, rows):
    import math
    moments = math.comb(degree + 3, 3)
    # Include workspace for rank check on the small triangular factor.
    return (
        8 * (3 * moments * groups + 4 * min(rows, moments) * points
             + 8 * groups * groups + 8 * (moments + points)) / 2**20
    )


def estimate_tsqr_mib(shape, degree, points, rows):
    """Conservative numerical replay peak: triangular R, stacked factor, block and copies."""
    import math

    n = points
    m = math.comb(degree + SHAPES[shape][1], SHAPES[shape][1])
    r = min(rows, m)
    return 8 * (4 * n * n + 3 * r * n + 8 * n + 8 * r) / 2**20


def estimate_mib(shape, degree, points, vector_penalty=False):
    """Conservative workspace estimate for full Jacobian and normal model."""
    import math

    dim = SHAPES[shape][1]
    m = math.comb(degree + dim, dim)
    n = points
    k = n * dim
    return (
        8
        * (
            6 * m * n
            + 7 * m * k
            + 4 * k * k
            + 3 * n * n
            + (4 * k * k + 2 * n * k if vector_penalty else 0)
        )
        / 2**20
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=SHAPES, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--budget", type=int, default=800)
    parser.add_argument("--target", type=float, default=1e-12)
    parser.add_argument("--margin", type=float, default=1e-9)
    parser.add_argument("--weight-floor", type=float, default=1e-11)
    parser.add_argument("--damping", type=float, default=1e-3)
    parser.add_argument("--max-matrix-mib", type=float, default=1536)
    parser.add_argument(
        "--penalty",
        choices=("scalar", "vector"),
        default="scalar",
        help="Vector uses separate weight and coordinate hinges; scalar is original WV model",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Recompute weights without moving input points",
    )
    parser.add_argument(
        "--weight-solver",
        choices=("dense", "tsqr", "orbit"),
        default="dense",
        help="TSQR uses memory-bounded full-frame replay; orbit requires an exact nontrivial cube signed-permutation group",
    )
    parser.add_argument(
        "--row-block",
        type=int,
        default=2048,
        help="Positive number of basis rows per TSQR replay block; smaller blocks trade time for memory",
    )
    parser.add_argument("--out", help="Write JSON Lines; default stdout")
    args = parser.parse_args()
    if (
        args.degree < 1
        or args.budget < 1
        or not 0 < args.target
        or not 0 <= args.margin < 0.1
        or not 0 <= args.weight_floor
        or not 0 < args.damping
        or not 0 < args.max_matrix_mib
        or args.row_block < 1
        or (args.weight_solver != "dense" and not args.replay)
        or (args.weight_solver == "orbit" and args.shape != "hex")
    ):
        parser.error("Invalid solver options")
    if not np.isfinite(
        [args.target, args.margin, args.weight_floor, args.damping, args.max_matrix_mib]
    ).all():
        parser.error("Solver options must be finite")
    import math

    dim = SHAPES[args.shape][1]
    stream = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    try:
        for index, line in enumerate(sys.stdin):
            if not line.strip():
                continue
            record = json.loads(line)
            points = np.asarray(record["points"], dtype=float)
            result = {
                "index": index,
                "seed": record.get("seed"),
                "rank": record.get("rank"),
            }
            try:
                if (
                    points.ndim != 2
                    or points.shape[1] != dim
                    or not len(points)
                    or not np.isfinite(points).all()
                ):
                    raise ValueError("Invalid input point matrix")
                if len(points) > math.comb(args.degree + dim, dim):
                    raise ValueError("More weights than moment equations")
                if args.weight_solver == "orbit":
                    partition = exact_orbits(points)
                    groups = int(partition[0].max()) + 1
                    if len(partition[1]) <= 1 or groups >= len(points):
                        raise ValueError(
                            "No nontrivial exact cube symmetry; use TSQR or dense"
                        )
                estimate = (
                    estimate_orbit_mib(
                        args.degree, len(points), groups, args.row_block
                    )
                    if args.weight_solver == "orbit"
                    else estimate_tsqr_mib(
                        args.shape, args.degree, len(points), args.row_block
                    )
                    if args.weight_solver == "tsqr"
                    else estimate_mib(
                        args.shape, args.degree, len(points), args.penalty == "vector"
                    )
                )
                if estimate > args.max_matrix_mib:
                    raise ValueError("Estimated workspace exceeds --max-matrix-mib")
                started = time.perf_counter()
                if args.replay:
                    y = points
                    count = 0
                    status = 1
                else:
                    y, count, status, _ = minimise(
                        args.shape,
                        args.degree,
                        points,
                        args.budget,
                        args.target,
                        args.margin,
                        args.weight_floor,
                        args.damping,
                        args.penalty == "vector",
                    )
                # Canonicalize new searches, but retain explicit replay order.
                # Node ordering can affect rigorous verifier pivot conditioning.
                if not args.replay:
                    y = y[np.lexsort(y.T[::-1])]
                if args.weight_solver == "orbit":
                    w, residual = weights_exact_orbit(
                        args.shape, args.degree, y, args.row_block
                    )
                elif args.weight_solver == "tsqr":
                    w, residual = weights_tsqr(
                        args.shape, args.degree, y, args.row_block
                    )
                else:
                    w, residual = weights(args.shape, args.degree, y)
                if (
                    not np.isfinite(y).all()
                    or not np.isfinite(w).all()
                    or not np.isfinite(residual)
                ):
                    raise ValueError("Nonfinite numerical result")
                result.update(
                    points=y.tolist(),
                    weights=w.tolist(),
                    residual=float(residual),
                    evaluations=int(count),
                    status=int(status),
                    penalty=args.penalty,
                    weight_solver=args.weight_solver,
                    row_block=args.row_block,
                    max_matrix_mib=args.max_matrix_mib,
                    seconds=time.perf_counter() - started,
                )
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
                result.update(status=-3, error=str(e))
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
    finally:
        if stream is not sys.stdout:
            stream.close()


if __name__ == "__main__":
    main()
