#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Python adaptation of PyFR/Polyquad (Copyright 2014, 2025 Freddie Witherden;
# pinned upstream 17da45536a1d4c33e61801a901a40685a41c3a6c).
# Adaptation by ChatGPT, 2026. No warranty. See polyquad_wv_python.COPYING.
"""Witherden–Vincent symmetric quadrature in NumPy/SciPy.

Uses the upstream orbit parameterization, symmetry-reduced orthonormal basis,
variable projection (QR), LM with optional analytic Jacobian, positivity and clamp penalty.
Serial double-precision implementation. RNG and LM backend differ from C++.
"""

import argparse
import itertools
import math
import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import linalg, optimize, special
from scipy.linalg import LinAlgError
from scipy.linalg.lapack import dgeqrf, dormqr, dtrtrs

try:
    from numba import njit
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        # The unaccelerated NumPy/SciPy mode remains usable without Numba.
        return lambda func: func

else:
    HAS_NUMBA = True


# Orbit sizes and argument counts in the upstream compact-file order.
SHAPES = {
    "tri": ((1, 3, 6), (0, 1, 2), 2.0, 2),
    "quad": ((1, 4, 4, 8), (0, 1, 1, 2), 4.0, 2),
    "tet": ((1, 4, 6, 12, 24), (0, 1, 1, 2, 3), 4 / 3, 3),
    "hex": ((1, 6, 8, 12, 24, 24, 48), (0, 1, 1, 1, 2, 2, 3), 8.0, 3),
    "pyr": ((1, 4, 4, 8), (1, 2, 2, 3), 8 / 3, 3),
    "pri": ((1, 2, 3, 6, 6, 12), (0, 1, 1, 2, 2, 3), 4.0, 3),
}


@lru_cache(None)
def _perms(labels):
    return sorted(set(itertools.permutations(labels)))


@lru_cache(None)
def _signed(labels):
    return sorted(
        {
            tuple(s * v for s, v in zip(signs, p))
            for p in _perms(labels)
            for signs in itertools.product((-1, 1), repeat=len(labels))
        }
    )


# Compute affine templates from symbolic labels, not numerical uniqueness:
# a degenerate input must retain nominal multiplicity as in Polyquad.
@lru_cache(None)
def template(shape, kind):
    sizes, narg, _, ndim = SHAPES[shape]
    n = narg[kind]

    def bary(x, k, tet=False):
        if tet:
            vals = [
                (1 / 4,) * 4,
                (x[0], x[0], x[0], 1 - 3 * x[0]),
                (x[0], x[0], 0.5 - x[0], 0.5 - x[0]),
                (x[0], x[0], x[1], 1 - 2 * x[0] - x[1]),
                (x[0], x[1], x[2], 1 - x[0] - x[1] - x[2]),
            ][k]
            patterns = [
                (0, 0, 0, 0),
                (0, 0, 0, 3),
                (0, 0, 2, 2),
                (0, 0, 2, 3),
                (0, 1, 2, 3),
            ][k]
        else:
            vals = [
                (1 / 3,) * 3,
                (x[0], x[0], 1 - 2 * x[0]),
                (x[0], x[1], 1 - x[0] - x[1]),
            ][k]
            patterns = [(0, 0, 0), (0, 0, 2), (0, 1, 2)][k]
        b = np.array([[vals[i] for i in p] for p in _perms(patterns)])
        return 2 * b[:, 1:] - 1

    def box(x, k, dim):
        labels = (
            [(0, 0), (1, 0), (1, 1), (1, 2)]
            if dim == 2
            else [
                (0, 0, 0),
                (1, 0, 0),
                (1, 1, 1),
                (1, 1, 0),
                (1, 2, 0),
                (1, 1, 2),
                (1, 2, 3),
            ]
        )[k]
        vals = np.r_[0.0, x]
        patterns = np.array(_signed(labels), dtype=int)
        return np.sign(patterns) * vals[np.abs(patterns)]

    def expand(v):
        # Pad to avoid indexing irrelevant branches of tuple expressions.
        x = np.r_[v, np.zeros(3)]
        if shape == "tri":
            return bary(x, kind)
        if shape == "tet":
            return bary(x, kind, True)
        if shape in ("quad", "hex"):
            return box(x, kind, ndim)
        if shape == "pyr":
            if kind == 0:
                return np.array([[0.0, 0.0, x[0]]])
            a = box(x, kind, 2)
            return np.column_stack((a, np.full(len(a), x[n - 1])))
        # Prism: triangle orbit crossed with z-reflection.
        tk = (0, 0, 1, 1, 2, 2)[kind]
        a = bary(x, tk)
        z = x[n - 1] if kind in (1, 3, 5) else 0.0
        return (
            np.concatenate(
                [np.column_stack((a, np.full(len(a), si * z))) for si in (-1, 1)]
            )
            if kind in (1, 3, 5)
            else np.column_stack((a, np.zeros(len(a))))
        )

    off = expand(np.zeros(n))
    mat = (
        np.stack([expand(np.eye(n)[j]) - off for j in range(n)], axis=-1)
        if n
        else np.empty((*off.shape, 0))
    )
    assert off.shape == (sizes[kind], ndim), (shape, kind, off.shape)
    return off, mat


@lru_cache(None)
def _indices(shape, q):
    if shape == "quad":
        return np.array(
            [(i, j) for i in range(0, q + 1, 2) for j in range(i, q - i + 1, 2)]
        )
    if shape == "tri":
        return np.array(
            [(i, j) for i in range(0, q + 1, 2) for j in range(i, q - i + 1)]
        )
    if shape == "hex":
        return np.array(
            [
                (i, j, k)
                for i in range(0, q + 1, 2)
                for j in range(i, q - i + 1, 2)
                for k in range(j, q - i - j + 1, 2)
            ]
        )
    if shape == "tet":
        return np.array(
            [
                (i, j, k)
                for i in range(0, q + 1, 2)
                for j in range(i, q - i + 1)
                for k in range(j, q - i - j + 1)
            ]
        )
    if shape == "pyr":
        return np.array(
            [
                (i, j, k)
                for i in range(0, q + 1, 2)
                for j in range(i, q - i + 1, 2)
                for k in range(q - i - j + 1)
            ]
        )
    return np.array(
        [
            (i, j, k)
            for i in range(0, q + 1, 2)
            for j in range(i, q - i + 1)
            for k in range(0, q - i - j + 1, 2)
        ]
    )


def _ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num), where=den != 0)


@lru_cache(None)
def _jac_plan(degrees, alphas):
    pairs = np.column_stack((degrees, alphas))
    unique, inv = np.unique(pairs, axis=0, return_inverse=True)
    return unique[:, 0, None], unique[:, 1, None], inv


def _jac(degrees, alphas, x):
    n, a, inv = _jac_plan(tuple(degrees), tuple(alphas))
    return special.eval_jacobi(n, a, 0, x[None, :])[inv]


@lru_cache(None)
def _jac_coefficients(alphas, maxdeg):
    unique, inv = np.unique(alphas, return_inverse=True)
    a = unique.astype(float)[:, None]
    coef = []
    for k in range(2, maxdeg + 1):
        u = a + 2 * k
        v = k * (a + k)
        coef.append(
            (
                u * (u - 1) / (2 * v),
                -(u - 1) * a * a / (2 * v * (u - 2)),
                u * (a + k - 1) * (k - 1) / (v * (u - 2)),
            )
        )
    return unique, inv, coef


def _jac_recurrence(degrees, alphas, x):
    """Batched recurrence for all needed alpha values and all nodes."""
    maxdeg = int(max(degrees))
    unique, inv, coef = _jac_coefficients(tuple(alphas), maxdeg)
    arr = np.empty((maxdeg + 1, len(unique), len(x)))
    arr[0] = 1
    if maxdeg:
        arr[1] = ((unique[:, None] + 2) * x[None, :] + unique[:, None]) / 2
    for k, (A, B, C) in enumerate(coef, start=2):
        arr[k] = (A * x[None, :] - B) * arr[k - 1] - C * arr[k - 2]
    return arr[degrees, inv]


def _leg(q, x, inds):
    # SciPy's ufunc avoids Python recurrence overhead on small arrays. For
    # large arrays, a shared O(q*n) recurrence is cheaper than independent
    # polynomial evaluations for each degree.
    if q <= 10 or q * len(x) <= 1500:
        unique, inv = np.unique(inds, return_inverse=True)
        return special.eval_legendre(unique[:, None], x[None, :])[inv]
    return np.polynomial.legendre.legvander(x, q).T[inds]


def basis(shape, q, points, recurrence=False):
    """Upstream orthonormal basis, row order/normalization preserved."""
    jac = _jac_recurrence if recurrence else _jac
    ind = _indices(shape, q)
    i = ind[:, 0]
    j = ind[:, 1]
    p = points[:, 0]
    r = points[:, 1]
    if shape == "quad":
        return np.sqrt((i + 0.5) * (j + 0.5))[:, None] * _leg(q, p, i) * _leg(q, r, j)
    if shape == "hex":
        k = ind[:, 2]
        z = points[:, 2]
        return (
            np.sqrt((i + 0.5) * (j + 0.5) * (k + 0.5))[:, None]
            * _leg(q, p, i)
            * _leg(q, r, j)
            * _leg(q, z, k)
        )
    if shape in ("tri", "pri"):
        a = np.where(r != 1, _ratio(2 * (1 + p), 1 - r) - 1, 0)
        xy = _leg(q, a, i) * jac(j, 2 * i + 1, r) * ((1 - r) / 2)[None, :] ** i[:, None]
        if shape == "tri":
            return (0.5 * np.sqrt((2 * i + 1) * (2 * i + 2 * j + 2)))[:, None] * xy
        k = ind[:, 2]
        return (
            (0.5 * np.sqrt((2 * i + 1) * (2 * k + 1) * (i + j + 1)))[:, None]
            * xy
            * _leg(q, points[:, 2], k)
        )
    k = ind[:, 2]
    z = points[:, 2]
    if shape == "tet":
        a = np.where(r != -z, _ratio(-2 * (1 + p), r + z) - 1, 0)
        b = np.where(z != 1, _ratio(2 * (1 + r), 1 - z) - 1, 0)
        return (
            (np.sqrt((2 * (k + j + i) + 3) * (i + j + 1) * (4 * i + 2)) * 2 ** (-1.5))[
                :, None
            ]
            * _leg(q, a, i)
            * jac(j, 2 * i + 1, b)
            * jac(k, 2 * (i + j + 1), z)
            * ((1 - b) / 2)[None, :] ** i[:, None]
            * ((1 - z) / 2)[None, :] ** (i + j)[:, None]
        )
    a = _ratio(2 * p, 1 - z)
    b = _ratio(2 * r, 1 - z)
    return (
        np.sqrt(0.5 * (2 * (k + j + i) + 3) * (i + 0.5) * (j + 0.5))[:, None]
        * _leg(q, a, i)
        * _leg(q, b, j)
        * jac(k, 2 * (i + j + 1), z)
        * ((1 - z) / 2)[None, :] ** (i + j)[:, None]
    )


@dataclass
class Result:
    args: np.ndarray
    weights: np.ndarray
    residual: float
    nfev: int
    status: int


class Domain:
    fast_jac = False
    fast_basis = False
    jit = False
    analytic = False
    eager_gradient = True
    raw_qr = True
    direct_minpack = True
    native_lm = False
    native_target = 1e-12

    def basis(self, pts):
        if self.jit:
            return basis_jit(self.shape, self.q, pts, _indices(self.shape, self.q))
        return basis(self.shape, self.q, pts, self.fast_basis)

    def __init__(self, shape, q, counts, positive=False):
        self.shape = shape
        self.q = int(q)
        self.counts = tuple(map(int, counts))
        self.pos = positive
        self.sizes, self.narg, self.volume, self.dim = SHAPES[shape]
        assert len(self.counts) == len(self.sizes) and min(self.counts) >= 0
        self.ndof = sum(c * a for c, a in zip(self.counts, self.narg))
        self.npts = sum(c * s for c, s in zip(self.counts, self.sizes))
        self.orbit_sizes = np.repeat(self.sizes, self.counts)
        self.start = np.r_[0, np.cumsum(self.orbit_sizes)[:-1]]
        self.nw = len(self.orbit_sizes)
        self.orbit_kinds = np.repeat(np.arange(len(self.counts)), self.counts)
        self.orbit_nargs = np.repeat(self.narg, self.counts)
        self.orbit_argstarts = np.r_[0, np.cumsum(self.orbit_nargs)[:-1]]
        self.arg_orbits = np.repeat(np.arange(self.nw), self.orbit_nargs)
        self.b = np.zeros(len(_indices(shape, q)))
        self.b[0] = np.sqrt(self.volume)
        self.blocks = []
        aoff = 0
        for k, (c, na) in enumerate(zip(self.counts, self.narg)):
            if c:
                off, mat = template(shape, k)
                self.blocks.append(
                    (
                        k,
                        c,
                        na,
                        slice(aoff, aoff + c * na),
                        off,
                        mat.reshape(-1, na) if na else None,
                    )
                )
            aoff += c * na

    def expand(self, x):
        out = []
        for k, c, na, sl, off, mat in self.blocks:
            if na:
                out.append(
                    (x[sl].reshape(c, na) @ mat.T + off.ravel()).reshape(-1, self.dim)
                )
            else:
                out.append(np.tile(off, (c, 1)))
        return np.concatenate(out, axis=0)

    def weights(self, x, return_qr=False):
        if self.analytic:
            A, _ = orbit_matrix(self.shape, self.q, self.counts, x, False)
            return self.solve_weights(A, return_qr)
        pts = self.expand(x)
        if self.jit:
            A = basis_jit(self.shape, self.q, pts, groups=self.orbit_sizes)
        else:
            A = np.add.reduceat(self.basis(pts), self.start, axis=1)
        return self.solve_weights(A, return_qr)

    def solve_weights(self, A, return_qr=False):
        qr = None
        if not np.all(np.isfinite(A)):
            result = (np.zeros(self.nw), np.full(len(self.b), 1e9), A)
            return (*result, None) if return_qr else result
        try:
            if A.shape[0] < A.shape[1]:
                raise linalg.LinAlgError("wide")
            if self.analytic and self.raw_qr:
                w, qr = factor_solve(A, self.b)
            else:
                Q, R = linalg.qr(A, mode="economic", check_finite=False)
                w = linalg.solve_triangular(R, Q.T @ self.b, check_finite=False)
                qr = (Q, R)
            if not np.all(np.isfinite(w)) or np.linalg.norm(w) > 1e8:
                raise linalg.LinAlgError("rank")
        except (linalg.LinAlgError, ValueError):
            qr = None
            w = linalg.lstsq(A, self.b, lapack_driver="gelsy", check_finite=False)[0]
        result = (w, A @ w - self.b, A)
        return (*result, qr) if return_qr else result

    def clamp_block(self, x, k, na):
        a = np.array(x, copy=True)
        s = self.shape
        if s in ("quad", "hex"):
            np.clip(a, 0, 1, out=a)
        elif s == "tri":
            a[..., 0] = np.clip(a[..., 0], 0, 0.5 if k == 1 else 1)
            if k == 2:
                a[..., 1] = np.clip(a[..., 1], 0, 1 - a[..., 0])
        elif s == "tet":
            a[..., 0] = np.clip(
                a[..., 0], 0, 1 / 3 if k == 1 else 0.5 if k in (2, 3) else 1
            )
            if k == 3:
                a[..., 1] = np.clip(a[..., 1], 0, 1 - 2 * a[..., 0])
            if k == 4:
                a[..., 1] = np.clip(a[..., 1], 0, 1 - a[..., 0])
                a[..., 2] = np.clip(a[..., 2], 0, 1 - a[..., 0] - a[..., 1])
        elif s == "pyr":
            a[..., -1] = np.clip(a[..., -1], -1, 1)
            if na > 1:
                a[..., :-1] = np.clip(a[..., :-1], 0, (1 - a[..., -1, None]) / 2)
        else:
            if k == 1:
                a[..., 0] = np.clip(a[..., 0], 0, 1)
            elif k in (2, 3):
                a[..., 0] = np.clip(a[..., 0], 0, 0.5)
                if k == 3:
                    a[..., 1] = np.clip(a[..., 1], 0, 1)
            elif k in (4, 5):
                a[..., 0] = np.clip(a[..., 0], 0, 1)
                a[..., 1] = np.clip(a[..., 1], 0, 1 - a[..., 0])
                if k == 5:
                    a[..., 2] = np.clip(a[..., 2], 0, 1)
        return a

    def clamp(self, x):
        y = np.array(x, copy=True)
        for k, c, na, sl, off, mat in self.blocks:
            if na:
                a = y[..., sl].reshape((*y.shape[:-1], c, na))
                a[:] = self.clamp_block(a, k, na)
        return y

    def canonical(self, x):
        y = self.clamp(x)
        for k, c, na, sl, *_ in self.blocks:
            if not na:
                continue
            a = y[sl].reshape(c, na)
            s = self.shape
            if (
                (s == "tri" and k == 2)
                or (s == "tet" and k == 4)
                or (s == "pri" and k in (4, 5))
            ):
                n = 3 if s == "tet" else 2
                b = a[:, :n]
                a[:, :n] = np.sort(np.column_stack((b, 1 - b.sum(1))), axis=1)[:, :n]
            elif s == "tet" and k == 2:
                a[:, 0] = np.minimum(a[:, 0], 0.5 - a[:, 0])
            elif s == "tet" and k == 3:
                a[:, 1] = np.minimum(a[:, 1], 1 - 2 * a[:, 0] - a[:, 1])
            elif (
                (s == "quad" and k == 3)
                or (s == "hex" and k == 4)
                or (s == "pyr" and k == 3)
            ):
                a[:, :2] = np.sort(a[:, :2], axis=1)
            elif s == "hex" and k == 6:
                a[:] = np.sort(a, axis=1)
            a[:] = a[np.lexsort(a.T[::-1])]
        return y

    def seed(self, rng):
        def hist(a, b, w, n):
            return (rng.choice(len(w), n, p=np.array(w) / sum(w)) + rng.random(n)) * (
                b - a
            ) / len(w) + a

        h1 = [240, 143, 119, 82, 117, 81, 58, 122, 143, 236]
        h2a = [929, 505, 148, 148, 192, 43, 39, 29, 3, 1]
        h2b = [123, 218, 258, 202, 265, 339, 197, 203, 222, 10]

        def box(shape):
            return np.sqrt(1 - rng.random(shape) ** 2)

        x = np.zeros(self.ndof)
        for k, c, na, sl, *_ in self.blocks:
            if not na:
                continue
            a = x[sl].reshape(c, na)
            s = self.shape
            if s in ("quad", "hex"):
                a[:] = box(a.shape)
            elif s == "tri":
                if k == 1:
                    a[:, 0] = hist(0, 0.5, h1, c)
                else:
                    a[:, 0] = hist(0, 1 / 3, h2a, c)
                    a[:, 1] = hist(0, 0.5, h2b, c)
            elif s == "tet":
                a[:] = rng.random(a.shape) * (1 / 3 if k in (1, 3) else 0.25)
            elif s == "pyr":
                a[:, -1] = 1 - 2 * box(c)
                if na > 1:
                    a[:, :-1] = ((1 - a[:, -1, None]) / 2) * box((c, na - 1))
            else:
                if k == 1:
                    a[:, 0] = box(c)
                elif k in (2, 3):
                    a[:, 0] = hist(0, 0.5, h1, c)
                    if k == 3:
                        a[:, 1] = box(c)
                else:
                    a[:, 0] = hist(0, 1 / 3, h2a, c)
                    a[:, 1] = hist(0, 0.5, h2b, c)
                    if k == 5:
                        a[:, 2] = box(c)
        return x

    def minimise(self, x, maxfev=10000):
        native_count = 0
        if (
            self.native_lm
            and self.ndof
            and len(self.b) + 1 + int(self.pos) >= self.ndof
        ):
            try:
                y, native_count, status, _ = minimise_native(
                    self, x, maxfev, self.native_target
                )
                if status >= 0:
                    y = self.canonical(y)
                    w, r, _ = self.weights(y)
                    norm = np.linalg.norm(
                        np.r_[r, np.minimum(w, 0).sum()] if self.pos else r
                    )
                    if np.isfinite(norm):
                        return Result(y, w, float(norm), native_count, status)
                # Fall back to the existing robust solver if the native QR
                # is rank-deficient or the damped model cannot be evaluated.
                if np.isfinite(y).all():
                    x = y
            except (ValueError, linalg.LinAlgError, FloatingPointError):
                pass
        if self.fast_jac and self.ndof:
            try:
                res = self.minimise_projected(x, maxfev)
                res.nfev += native_count
                return res
            except (ValueError, linalg.LinAlgError, FloatingPointError):
                pass
        count = 0

        def f(y):
            nonlocal count
            count += 1
            w, r, _ = self.weights(y)
            pen = [np.minimum(w, 0).sum()] if self.pos else []
            return np.r_[r, pen, np.linalg.norm(y - self.clamp(y))]

        # Same forward-difference residual and LM model as the upstream program.
        # SciPy's AMINPACK has different stopping criteria and iteration bookkeeping.
        if self.ndof and len(self.b) + 1 + int(self.pos) >= self.ndof:
            try:
                sol = optimize.least_squares(
                    f,
                    x,
                    method="lm",
                    jac="2-point",
                    ftol=np.sqrt(np.finfo(float).eps),
                    xtol=np.sqrt(np.finfo(float).eps),
                    gtol=np.sqrt(np.finfo(float).eps),
                    max_nfev=max(1, maxfev // (self.ndof + 1)),
                )
                x = sol.x
                status = sol.status
            except (ValueError, linalg.LinAlgError, FloatingPointError):
                status = -1
        else:
            status = 0
        x = self.canonical(x)
        w, r, _ = self.weights(x)
        norm = np.linalg.norm(np.r_[r, np.minimum(w, 0).sum()] if self.pos else r)
        return Result(x, w, float(norm), count, status)

    def clamp_gradient(self, y, h, penalty):
        """Forward-difference of the norm of the constraint violation."""
        gp = np.zeros(self.ndof)
        # Each clamp acts on a single orbit. Evaluate perturbed blocks
        # together; avoid repeatedly clamping the entire domain.
        cy = self.clamp(y)
        base = (y - cy) ** 2
        for k, c, na, sl, off, mat in self.blocks:
            if not na:
                continue
            vals = y[sl].reshape(c, na)
            step = h[sl].reshape(c, na)
            pert = vals[:, None, :] + step[:, :, None] * np.eye(na)
            # Reuse the identical clamp via a domain-specific block helper.
            clamped = self.clamp_block(pert, k, na)
            old = base[sl].reshape(c, na).sum(axis=1)
            new = ((pert - clamped) ** 2).sum(axis=2)
            norm = np.sqrt(np.maximum(0, (penalty**2 - old[:, None]) + new))
            # Rationalized difference of norms avoids cancellation.
            denom = (norm + penalty) * step
            gp[sl] = np.divide(
                new - old[:, None], denom, out=np.zeros_like(new), where=denom != 0
            ).ravel()
        return gp

    def minimise_projected(self, x, maxfev=10000):
        """Optional accelerated Jacobian of the variable-projection residual.

        Only the affected orbit's basis column is differentiated; batch these
        evaluations and use LAPACK triangular solves for the derivative of the
        QR least-squares weights. The objective and final checks are unchanged.
        """
        cache = {}
        count = 0

        def state(y):
            nonlocal count
            if "x" not in cache or not np.array_equal(cache["x"], y):
                G = None
                if self.analytic and self.eager_gradient:
                    A, G = orbit_matrix(self.shape, self.q, self.counts, y, True)
                    w, r, A, qr = self.solve_weights(A, True)
                else:
                    w, r, A, qr = self.weights(y, return_qr=True)
                count += 1
                gp = None
                if self.analytic and np.all(np.isfinite(y)):
                    penalty, gp = penalty_gradient(self.shape, self.counts, y)
                else:
                    penalty = np.linalg.norm(y - self.clamp(y))
                res = np.r_[r, [np.minimum(w, 0).sum()] if self.pos else [], penalty]
                cache.clear()
                cache.update(x=y.copy(), w=w, r=r, A=A, res=res, qr=qr, G=G, gp=gp)
            return cache

        def fun(y):
            return state(y)["res"]

        def jac(y):
            st = state(y)
            w, r, A = st["w"], st["r"], st["A"]
            m, n = A.shape
            qr = st["qr"]
            R = qr[-1] if qr is not None else None
            projected = R is not None and np.min(np.abs(np.diag(R))) >= 1e-12 * np.max(
                np.abs(np.diag(R))
            )
            if not projected and not self.jit:
                raise linalg.LinAlgError("rank-deficient or wide projection")
            if not np.all(np.isfinite(A)):
                raise linalg.LinAlgError("nonfinite projection")
            if self.analytic:
                h = np.sqrt(np.finfo(float).eps) * np.maximum(1, np.abs(y))
                if projected:
                    R = qr[-1]
                    G = st["G"]
                    if G is None:
                        _, G = orbit_matrix(self.shape, self.q, self.counts, y, True)
                    D = G * w[self.arg_orbits][None, :]
                    E = np.zeros((n, self.ndof))
                    E[self.arg_orbits, np.arange(self.ndof)] = r @ G
                    if self.raw_qr:
                        v = triangular(R, E, 1)
                        dw = triangular(R, -(qt_apply(qr, D) + v))
                    else:
                        Q, R = qr
                        v = linalg.solve_triangular(
                            R.T, E, lower=True, check_finite=False
                        )
                        dw = linalg.solve_triangular(
                            R, -(Q.T @ D + v), check_finite=False
                        )
                    J = D + A @ dw
                    if self.pos:
                        J = np.vstack((J, dw[w < 0].sum(axis=0)))
                else:
                    # Rank-changing systems need true forward differences,
                    # evaluated using the same homogeneous objective.
                    J = np.empty((m + int(self.pos), self.ndof))
                    tmp = A.copy(order="F")
                    for orb in range(self.nw):
                        kind = self.orbit_kinds[orb]
                        start = self.orbit_argstarts[orb]
                        na = self.orbit_nargs[orb]
                        if not na:
                            continue
                        one = tuple(int(j == kind) for j in range(len(self.counts)))
                        for arg in range(na):
                            ix = start + arg
                            yy = y[start : start + na].copy()
                            yy[arg] += h[ix]
                            col, _ = orbit_matrix(self.shape, self.q, one, yy, False)
                            tmp[:, orb] = col[:, 0]
                            wp, rp, _ = self.solve_weights(tmp)
                            J[:m, ix] = (rp - r) / h[ix]
                            if self.pos:
                                J[m, ix] = (
                                    np.minimum(wp, 0).sum() - np.minimum(w, 0).sum()
                                ) / h[ix]
                        tmp[:, orb] = A[:, orb]
                return np.vstack(
                    (
                        J,
                        (
                            st["gp"]
                            if st["gp"] is not None
                            else self.clamp_gradient(y, h, st["res"][-1])
                        ),
                    )
                )
            if projected:
                Q, R = qr
            else:
                # The projected derivative is unreliable at a rank change.
                # Re-solve each perturbed least-squares system, reusing every
                # unchanged orbit column. This is the full forward difference
                # without re-expanding or reevaluating all other nodes.
                J = np.empty((m + int(self.pos), self.ndof))
                tmp = A.copy(order="F")
            h = np.sqrt(np.finfo(float).eps) * np.maximum(1, np.abs(y))
            D = np.empty((m, self.ndof))
            E = np.zeros((n, self.ndof))
            woff = 0
            for k, c, na, sl, off, mat in self.blocks:
                if na:
                    values = y[sl].reshape(c, na)
                    pert = (
                        values[:, None, :]
                        + h[sl].reshape(c, na)[:, :, None] * np.eye(na)[None, :, :]
                    )
                    pts = (pert.reshape(c * na, na) @ mat.T + off.ravel()).reshape(
                        -1, self.dim
                    )
                    if self.jit:
                        ap = basis_jit(
                            self.shape,
                            self.q,
                            pts,
                            groups=np.full(c * na, self.sizes[k]),
                        ).reshape(m, c, na)
                    else:
                        ap = (
                            self.basis(pts).reshape(m, c, na, self.sizes[k]).sum(axis=3)
                        )
                    if projected:
                        der = (ap - A[:, woff : woff + c, None]) / h[sl].reshape(
                            1, c, na
                        )
                        D[:, sl] = (der * w[None, woff : woff + c, None]).reshape(
                            m, c * na
                        )
                        e = np.einsum("m,mca->ca", r, der)
                        ii = np.repeat(np.arange(woff, woff + c), na)
                        jj = np.arange(sl.start, sl.stop)
                        E[ii, jj] = e.ravel()
                    else:
                        for ii in range(c):
                            col = woff + ii
                            for jj in range(na):
                                ix = sl.start + ii * na + jj
                                tmp[:, col] = ap[:, ii, jj]
                                wp, rp, _ = self.solve_weights(tmp)
                                J[:m, ix] = (rp - r) / h[ix]
                                if self.pos:
                                    J[m, ix] = (
                                        np.minimum(wp, 0).sum() - np.minimum(w, 0).sum()
                                    ) / h[ix]
                            tmp[:, col] = A[:, col]
                woff += c
            if projected:
                v = linalg.solve_triangular(R.T, E, lower=True, check_finite=False)
                dw = linalg.solve_triangular(R, -(Q.T @ D + v), check_finite=False)
                J = D + A @ dw
                if self.pos:
                    J = np.vstack((J, dw[w < 0].sum(axis=0)))
            # Boundary penalty is a scalar norm; forward differences preserve the upstream nonsmooth model.
            gp = self.clamp_gradient(y, h, st["res"][-1])
            return np.vstack((J, gp))

        if len(self.b) + 1 + int(self.pos) < self.ndof:
            raise ValueError("underdetermined LM residual")
        eps = np.sqrt(np.finfo(float).eps)
        budget = max(1, maxfev // (self.ndof + 1))
        if self.analytic and self.direct_minpack:
            # Public legacy interface to the same MINPACK LM entry point;
            # avoids least_squares' generic Jacobian wrappers.
            solution, _, _, _, status = optimize.leastsq(
                fun,
                x,
                Dfun=jac,
                full_output=True,
                ftol=eps,
                xtol=eps,
                gtol=eps,
                maxfev=budget,
                factor=100,
                diag=None,
            )
        else:
            sol = optimize.least_squares(
                fun,
                x,
                jac=jac,
                method="lm",
                ftol=eps,
                xtol=eps,
                gtol=eps,
                max_nfev=budget,
            )
            solution, status = sol.x, sol.status
        y = self.canonical(solution)
        w, r, _ = self.weights(y)
        norm = np.linalg.norm(np.r_[r, np.minimum(w, 0).sum()] if self.pos else r)
        return Result(y, w, float(norm), count, status)

    def points_weights(self, x):
        w, _, _ = self.weights(x)
        return np.column_stack((self.expand(x), np.repeat(w, self.orbit_sizes)))


def decomps(shape, n, limits=None):
    sizes = SHAPES[shape][0]
    limits = list(limits) if limits is not None else [n] * len(sizes)
    limits = [n if v <= 0 else v for v in limits]
    if len(limits) != len(sizes):
        raise ValueError("Orbit limit length does not match shape")
    if shape != "pyr":
        limits[0] = min(limits[0], 1)
    # Upstream visits largest orbit multiplicities first (stable on ties).
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    cur = [0] * len(sizes)

    def rec(k, left):
        i = order[k]
        if k == len(order) - 1:
            if left % sizes[i] == 0 and left // sizes[i] <= limits[i]:
                cur[i] = left // sizes[i]
                yield tuple(cur)
        else:
            for v in range(min(left // sizes[i], limits[i]), -1, -1):
                cur[i] = v
                yield from rec(k + 1, left - v * sizes[i])

    yield from rec(0, n)


def read_records(shape, stream):
    s = " ".join(l.split("#", 1)[0] for l in stream).split()
    k = 0
    m = len(SHAPES[shape][0])
    narg = SHAPES[shape][1]
    while k < len(s):
        c = tuple(int(x) for x in s[k : k + m])
        k += m
        n = sum(a * b for a, b in zip(c, narg))
        x = np.array([float(v) for v in s[k : k + n]])
        k += n
        if len(c) != m or len(x) != n:
            raise ValueError("Malformed orbit record")
        yield c, x


def print_record(q, d, x, prec=17, header=True):
    if header:
        print(f"# Rule degree: {q} ({d.npts} pts)")
    print(" ".join(map(str, d.counts)))
    for a in x:
        print(format(a, f".{prec}g"))
    print(flush=True)


def find(a, rng):
    dec = list(decomps(a.shape, a.npts, a.limits))
    if not dec:
        return
    if a.two_phase:
        scored = []
        for c in dec:
            d = Domain(a.shape, a.qdeg, c, a.positive)
            best = min(
                d.minimise(d.seed(rng), a.maxfev).residual for _ in range(a.nprelim)
            )
            scored.append((best, c))
        dec = [c for _, c in sorted(scored)[: max(5, len(dec) // 10)]]
    for c in dec:
        d = Domain(a.shape, a.qdeg, c, a.positive)
        deadline = time.monotonic() + a.walltime / len(dec)
        seen = []
        while True:
            r = d.minimise(d.seed(rng), a.maxfev)
            if r.residual < a.tol and not any(
                np.linalg.norm(r.args - y) < a.tol for y in seen
            ):
                seen.append(r.args)
                print_record(a.qdeg, d, r.args, a.output_prec)
            if time.monotonic() >= deadline or len(seen) >= 1000:
                break


def iterate(a, rng):
    """Upstream serial adaptive selection, reductions and shrinking upper bound."""
    deadline = time.monotonic() + a.walltime
    upper = a.ub
    stats = {}

    def refresh():
        nonlocal stats
        sizes = SHAPES[a.shape][0]
        stats = {
            c: v
            for c, v in stats.items()
            if sum(x * y for x, y in zip(c, sizes)) < upper
        }
        for n in range(upper - 1, a.lb, -1):
            for c in decomps(a.shape, n, a.limits):
                if c not in stats and not any(
                    all(x >= y for x, y in zip(prev, c)) for prev in stats
                ):
                    stats[c] = [0, 1e8]
            if time.monotonic() > deadline:
                break

    refresh()

    def attempt(d, x, seen):
        nonlocal upper
        r = d.minimise(x, a.maxfev)
        success = r.residual < a.tol
        old = upper
        if success and d.npts < upper:
            upper = d.npts
            print_record(a.qdeg, d, r.args, a.output_prec)
            refresh()
        if r.residual < 1e-4:
            for rd, rx in reductions(d, r.args):
                if rd.npts <= a.lb or len(seen) >= 2500 or time.monotonic() > deadline:
                    continue
                if any(
                    c == rd.counts and np.linalg.norm(rx - y) < 0.05 for c, y in seen
                ):
                    continue
                seen.append((rd.counts, rx))
                attempt(rd, rx, seen)
        return success or upper < old, r.residual

    while stats and time.monotonic() < deadline:
        top = sorted(stats, key=lambda c: max(stats[c][1], 1e-6) * stats[c][0])[:5]
        c = top[0] if rng.integers(3) == 0 else top[rng.integers(len(top))]
        d = Domain(a.shape, a.qdeg, c, a.positive)
        ntries = 3
        j = 0
        while j < ntries and c in stats and time.monotonic() < deadline:
            success, res = attempt(d, d.seed(rng), [])
            if success:
                break
            rec = stats[c]
            if res < rec[1]:
                if 1.5 * res < rec[1] < 1e8:
                    ntries += 3
                rec[1] = res
            else:
                rec[0] += 1
            j += 1


def collapse(s, i, a, tol):
    # Translated from the upstream shape-specific collapse_arg functions.
    a = np.r_[a, np.zeros(3)]
    x, y, z = a[:3]
    small = lambda v: abs(v) < tol
    if s == "tri":
        if i == 1 and small(x - 1 / 3):
            return 0, []
        if i == 2:
            if small(x - 1 / 3) and small(y - 1 / 3):
                return 0, []
            if small(x - y):
                return 1, [x]
            if small(y - (1 - x - y)):
                return 1, [y]
    elif s == "quad":
        if i in (1, 2) and x < tol or i == 3 and y < tol:
            return 0, []
        if i == 3 and x < tol:
            return 1, [y]
        if i == 3 and small(y - x):
            return 2, [y]
    elif s == "tet":
        if i in (1, 2) and small(x - 0.25):
            return 0, []
        if i == 3:
            if small(x - 0.25) and small(y - 0.25):
                return 0, []
            if small(x - y):
                return 1, [x]
            if small(y - (0.5 - x)):
                return 2, [x]
        if i == 4:
            w = 1 - x - y - z
            if small(w - 0.25):
                return 0, []
            if small(x - z):
                return 1, [x]
            if small(y - w):
                return 1, [y]
            if small(x - y) and small(z - w):
                return 2, [x]
            if small(x - y):
                return 3, [x, z]
            if small(y - z):
                return 3, [y, x]
            if small(z - w):
                return 3, [z, x]
    elif s == "hex":
        if i in (1, 2, 3) and x < tol or i == 4 and y < tol:
            return 0, []
        if i == 4 and x < tol:
            return 1, [y]
        if i == 4 and small(y - x):
            return 3, [y]
        if i == 5:
            if x < tol and y < tol:
                return 0, []
            if x < tol:
                return 1, [x]
            if small(x - y):
                return 2, [y]
            if y < tol:
                return 3, [x]
        if i == 6:
            if z < tol:
                return 0, []
            if y < tol:
                return 1, [z]
            if small(x - z):
                return 2, [z]
            if x < tol and small(y - z):
                return 3, [z]
            if x < tol:
                return 4, [y, z]
            if small(x - y):
                return 5, [y, z]
            if small(y - z):
                return 5, [z, x]
    elif s == "pyr":
        if i in (1, 2) and x < tol:
            return 0, [y]
        if i == 3:
            if y < tol:
                return 0, [z]
            if x < tol:
                return 1, [y, z]
            if small(x - y):
                return 2, [y, z]
    else:
        if i == 1 and small(x) or i == 2 and small(x - 1 / 3):
            return 0, []
        if i == 3:
            if small(x - 1 / 3) and small(y):
                return 0, []
            if small(x - 1 / 3):
                return 1, [y]
            if small(y):
                return 2, [x]
        if i == 4:
            if small(x - 1 / 3) and small(y - 1 / 3):
                return 0, []
            # Upstream attempts type 1 here; it has one argument and the same count logic.
            if small(x - y):
                return 1, [x]
            if small(y - (1 - x - y)):
                return 1, [y]
        if i == 5:
            if small(x - 1 / 3) and small(y - 1 / 3) and small(z):
                return 0, []
            if small(x - 1 / 3) and small(y - 1 / 3):
                return 1, [z]
            if small(x - y) and small(z):
                return 2, [x]
            if small(y - (1 - x - y)) and small(z):
                return 2, [y]
            if small(x - y):
                return 3, [x, z]
            if small(y - (1 - x - y)):
                return 3, [y, z]
            if small(z):
                return 4, [x, y]
    return None


def reductions(d, x, tol=0.05):
    groups = []
    off = 0
    for c, na in zip(d.counts, d.narg):
        groups.append(x[off : off + c * na].reshape(c, na))
        off += c * na
    w, _, A = d.weights(x)
    idx = int(np.argmin(np.sum(A * A, axis=0) * d.orbit_sizes * np.abs(w)))

    def remove(i, j, replace=None):
        g = [np.array(a) for a in groups]
        g[i] = np.delete(g[i], j, axis=0)
        if replace is not None:
            k, args = replace
            if k != 0 or d.shape == "pyr" or len(g[0]) == 0:
                g[k] = np.concatenate((g[k], np.array(args).reshape(1, -1)), axis=0)
        c = [len(a) for a in g]
        if not sum(c):
            return None
        dd = Domain(d.shape, d.q, c, d.pos)
        return dd, dd.canonical(np.concatenate([a.ravel() for a in g]))

    off = 0
    r = []
    for i, g in enumerate(groups):
        if off <= idx < off + len(g):
            r.append(remove(i, idx - off))
        for j in range(len(g)):
            for k in range(j + 1, len(g)):
                if np.linalg.norm(g[j] - g[k]) < tol:
                    r.append(remove(i, k))
            z = collapse(d.shape, i, g[j], tol)
            if z is not None:
                r.append(remove(i, j, z))
        off += len(g)
    return sorted((a for a in r if a is not None), key=lambda z: z[0].npts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["find", "iterate", "eval", "expand"])
    p.add_argument("-s", "--shape", choices=SHAPES, required=True)
    p.add_argument("-q", "--qdeg", type=int, required=True)
    p.add_argument("-p", "--positive", action="store_true")
    p.add_argument("-r", "--refine", action="store_true")
    p.add_argument("-n", "--npts", type=int)
    p.add_argument("-l", "--lb", type=int, default=0)
    p.add_argument("-u", "--ub", type=int)
    p.add_argument("-L", "--limits", type=lambda x: list(map(int, x.split())))
    p.add_argument("-m", "--maxfev", type=int, default=10000)
    p.add_argument("-w", "--walltime", type=float, default=300)
    p.add_argument("-t", "--tol", type=float, default=1e-12)
    p.add_argument("-P", "--output-prec", type=int, default=17)
    p.add_argument("-f", "--nprelim", type=int, default=8)
    p.add_argument("-b", "--two-phase", action="store_true")
    p.add_argument("-x", "--header", action="store_true")
    p.add_argument(
        "--seed", type=int, default=int(os.environ.get("POLYQUAD_SEED", "12345"))
    )
    p.add_argument(
        "--fast-jac",
        action="store_true",
        help="Use accelerated variable-projection Jacobian instead of full finite differences",
    )
    p.add_argument(
        "--fast-basis",
        action="store_true",
        help="Use vectorised shared Jacobi recurrence",
    )
    p.add_argument(
        "--jit",
        action="store_true",
        help="Use optional Numba-compiled basis kernel (implies --fast-basis)",
    )
    p.add_argument(
        "--optimized",
        action="store_true",
        help="Enable folded homogeneous Numba basis, analytic orbit Jacobian and native damped LM",
    )
    p.add_argument(
        "--analytic",
        action="store_true",
        help="Use analytic orbit Jacobian with MINPACK",
    )
    p.add_argument(
        "--native-lm",
        action="store_true",
        help="Enable compiled damped LM (alias for --optimized)",
    )
    p.add_argument(
        "--minpack",
        action="store_true",
        help="Keep MINPACK with the optimized basis/Jacobian instead of compiled LM",
    )
    a = p.parse_args()
    Domain.fast_jac = a.fast_jac or a.optimized or a.analytic or a.native_lm
    Domain.fast_basis = a.fast_basis or a.optimized or a.analytic or a.native_lm
    Domain.jit = a.jit or a.optimized or a.analytic or a.native_lm
    Domain.analytic = a.analytic or a.optimized or a.native_lm
    Domain.native_lm = (a.optimized or a.native_lm) and not a.minpack
    Domain.native_target = (
        min(1e-12, max(np.finfo(float).tiny, a.tol * 0.1))
        if a.action in ("find", "iterate")
        else min(1e-12, max(np.finfo(float).tiny, a.tol))
    )
    rng = np.random.default_rng(a.seed)
    if a.qdeg < 0 or a.maxfev <= 0 or a.walltime < 0:
        p.error("Invalid degree or budget")
    if Domain.jit:
        if not HAS_NUMBA:
            p.error("Optional JIT requires Numba; install it or omit optimized flags")
        if Domain.analytic:
            warmup_analytic()
            penalty_gradient("tri", (0, 1, 0), np.array([0.2]))
        else:
            warmup_basis()
        # Expansion and non-refining evaluation never enter the nonlinear LM.
        if Domain.native_lm and (a.action in ("find", "iterate") or a.refine):
            warmup_native()
    if a.action == "find":
        if not a.npts:
            p.error("find requires -n")
        find(a, rng)
    elif a.action == "iterate":
        if a.ub is None or a.ub <= a.lb:
            p.error("iterate requires -u > -l")
        iterate(a, rng)
    else:
        for c, x in read_records(a.shape, sys.stdin):
            # Upstream eval configures positive=false even with -p: preserve this behavior.
            d = Domain(a.shape, a.qdeg, c, False)
            if a.action == "expand":
                if a.header:
                    print(f"# Rule degree: {a.qdeg} ({d.npts} pts)")
                np.savetxt(sys.stdout, d.points_weights(x), fmt=f"%.{a.output_prec}g")
            else:
                w, r, _ = d.weights(x)
                print(
                    f"# Rule degree: {a.qdeg}\n# Residual norm: {np.linalg.norm(r):.9g}"
                )
                if a.refine:
                    rr = d.minimise(x, a.maxfev)
                    x = rr.args
                    print(f"# Refined residual norm: {rr.residual:.9g}")
                print_record(a.qdeg, d, x, a.output_prec, False)


# CPU polynomial recurrence (optional Numba)

SHAPE_IDS = {s: i for i, s in enumerate(("tri", "quad", "tet", "hex", "pyr", "pri"))}


@lru_cache(None)
def _plan(shape, q):
    # Import locally to avoid circular module imports.
    ind = _indices(shape, q)
    i, j = ind[:, 0], ind[:, 1]
    k = ind[:, 2] if ind.shape[1] == 3 else np.zeros(len(i), dtype=np.int64)
    code = SHAPE_IDS[shape]
    if code == 0:
        norm = 0.5 * np.sqrt((2 * i + 1) * (2 * i + 2 * j + 2))
    elif code == 1:
        norm = np.sqrt((i + 0.5) * (j + 0.5))
    elif code == 2:
        norm = np.sqrt((2 * (k + j + i) + 3) * (i + j + 1) * (4 * i + 2)) * 2 ** (-1.5)
    elif code == 3:
        norm = np.sqrt((i + 0.5) * (j + 0.5) * (k + 0.5))
    elif code == 4:
        norm = np.sqrt(0.5 * (2 * (k + j + i) + 3) * (i + 0.5) * (j + 0.5))
    else:
        norm = 0.5 * np.sqrt((2 * i + 1) * (2 * k + 1) * (i + j + 1))
    # Only needed (alpha, degree) pairs. For each alpha compute through max n.
    ja = np.full(2 * q + 3, -1, dtype=np.int64)
    jb = ja.copy()
    if code in (0, 2, 5):
        np.maximum.at(ja, 2 * i + 1, j)
    if code in (2, 4):
        np.maximum.at(jb, 2 * (i + j + 1), k)
    coeff = np.zeros((len(ja), q + 1, 3))
    for a in range(len(ja)):
        for n in range(2, max(ja[a], jb[a]) + 1):
            u = a + 2 * n
            v = n * (a + n)
            coeff[a, n] = (
                u * (u - 1) / (2 * v),
                -(u - 1) * a * a / (2 * v * (u - 2)),
                u * (a + n - 1) * (n - 1) / (v * (u - 2)),
            )
    return code, np.column_stack((i, j, k)), norm, ja, jb, coeff


@njit(cache=True)
def _legendre(x, out):
    out[0] = 1.0
    if len(out) > 1:
        out[1] = x
    for n in range(2, len(out)):
        out[n] = ((2 * n - 1) * x * out[n - 1] - (n - 1) * out[n - 2]) / n


@njit(cache=True)
def _jacobi(x, limits, coef, out):
    for a in range(len(limits)):
        if limits[a] < 0:
            continue
        out[a, 0] = 1.0
        if limits[a] > 0:
            out[a, 1] = ((a + 2) * x + a) / 2.0
        for n in range(2, limits[a] + 1):
            A, B, C = coef[a, n]
            out[a, n] = (A * x - B) * out[a, n - 1] - C * out[a, n - 2]


@njit(cache=True)
def _powers(x, p):
    p[0] = 1.0
    for n in range(1, len(p)):
        p[n] = p[n - 1] * x


@njit(cache=True)
def _kernel(code, q, pts, ind, norm, ja, jb, coef, groups):
    out = np.zeros((len(groups), len(ind)))
    L1 = np.empty(q + 1)
    L2 = np.empty(q + 1)
    L3 = np.empty(q + 1)
    J1 = np.empty((len(ja), q + 1))
    J2 = np.empty((len(jb), q + 1))
    pow1 = np.empty(q + 1)
    pow2 = np.empty(q + 1)
    group = 0
    remaining = groups[0] if len(groups) else 0
    for t in range(len(pts)):
        p, r = pts[t, 0], pts[t, 1]
        z = pts[t, 2] if pts.shape[1] > 2 else 0.0
        if code == 0 or code == 5:
            a = 2 * (1 + p) / (1 - r) - 1 if r != 1 else 0.0
            _legendre(a, L1)
            _jacobi(r, ja, coef, J1)
            _powers((1 - r) / 2, pow1)
            if code == 5:
                _legendre(z, L3)
        elif code == 1 or code == 3:
            _legendre(p, L1)
            _legendre(r, L2)
            if code == 3:
                _legendre(z, L3)
        elif code == 2:
            a = -2 * (1 + p) / (r + z) - 1 if r != -z else 0.0
            b = 2 * (1 + r) / (1 - z) - 1 if z != 1 else 0.0
            _legendre(a, L1)
            _jacobi(b, ja, coef, J1)
            _jacobi(z, jb, coef, J2)
            _powers((1 - b) / 2, pow1)
            _powers((1 - z) / 2, pow2)
        else:
            a = 2 * p / (1 - z) if z != 1 else 0.0
            b = 2 * r / (1 - z) if z != 1 else 0.0
            _legendre(a, L1)
            _legendre(b, L2)
            _jacobi(z, jb, coef, J2)
            _powers((1 - z) / 2, pow2)
        for row in range(len(ind)):
            i, j, k = ind[row]
            if code == 0 or code == 5:
                v = L1[i] * J1[2 * i + 1, j] * pow1[i]
                if code == 5:
                    v *= L3[k]
            elif code == 1 or code == 3:
                v = L1[i] * L2[j]
                if code == 3:
                    v *= L3[k]
            elif code == 2:
                v = (
                    L1[i]
                    * J1[2 * i + 1, j]
                    * J2[2 * (i + j + 1), k]
                    * pow1[i]
                    * pow2[i + j]
                )
            else:
                v = L1[i] * L2[j] * J2[2 * (i + j + 1), k] * pow2[i + j]
            out[group, row] += norm[row] * v
        remaining -= 1
        if remaining == 0:
            group += 1
            if group < len(groups):
                remaining = groups[group]
    return out.T


def basis_jit(shape, q, points, indices=None, groups=None):
    if not np.all(np.isfinite(points)):
        B = basis(shape, q, points, True)
        return (
            B
            if groups is None
            else np.add.reduceat(B, np.r_[0, np.cumsum(groups)[:-1]], axis=1)
        )
    code, ind, norm, ja, jb, coef = _plan(shape, q)
    groups = (
        np.ones(len(points), dtype=np.int64)
        if groups is None
        else np.asarray(groups, dtype=np.int64)
    )
    return _kernel(
        code, q, np.ascontiguousarray(points), ind, norm, ja, jb, coef, groups
    )


def warmup_basis():
    # One signature compiles all six shapes; excluded from steady-state timing.
    basis_jit("tri", 2, np.zeros((3, 2)))


# Homogeneous recurrence, exact orbit derivatives and boundary penalty


@lru_cache(maxsize=128)
def layout(shape, counts):
    sizes, narg, vol, dim = SHAPES[shape]
    offs = []
    mats = []
    groups = []
    nargs = []
    starts = []
    mults = []
    start = 0
    # In these axes every symmetry-reduced basis function is even.
    even = {"quad": (0, 1), "hex": (0, 1, 2), "pyr": (0, 1), "pri": (2,)}.get(shape, ())
    for kind, c in enumerate(counts):
        if not c:
            continue
        off, mat = template(shape, kind)
        n = narg[kind]
        mat3 = np.zeros((len(off), dim, 3))
        mat3[:, :, :n] = mat
        off = off.copy()
        # All simplex basis indices i are even. Interchanging the
        # omitted barycentric coordinate and the first explicit coordinate
        # flips only the homogeneous Legendre argument u. Their compositions
        # and all orbit derivatives are identical. Use symbolic affine
        # templates (not generally coincident numerical positions).
        simplex_dim = 3 if shape == "tet" else 2 if shape in ("tri", "pri") else 0
        if simplex_dim:
            for point in range(len(off)):
                o2 = -sum(off[point, :simplex_dim]) - (simplex_dim - 1)
                m2 = -mat3[point, :simplex_dim].sum(axis=0)
                if tuple(np.r_[o2, m2]) < tuple(np.r_[off[point, 0], mat3[point, 0]]):
                    off[point, 0] = o2
                    mat3[point, 0] = m2
        # Canonicalize signed affine templates, not numerically coincident
        # nodes: the polynomial composition and all parameter derivatives
        # are identical for reflections in an even coordinate.
        for point in range(len(off)):
            for axis in even:
                coeff = np.r_[off[point, axis], mat3[point, axis]]
                nz = np.flatnonzero(coeff)
                if len(nz) and coeff[nz[0]] < 0:
                    off[point, axis] *= -1
                    mat3[point, axis] *= -1
        key = np.column_stack((off, mat3.reshape(len(off), -1)))
        _, keep, multiplicity = np.unique(
            key, axis=0, return_index=True, return_counts=True
        )
        for _ in range(c):
            offs.append(off[keep])
            mats.append(mat3[keep])
            mults.append(multiplicity)
            groups.append(len(keep))
            nargs.append(n)
            starts.append(start)
            start += n
    return (
        np.concatenate(offs),
        np.concatenate(mats),
        np.concatenate(mults),
        np.array(groups, dtype=np.int64),
        np.array(nargs, dtype=np.int64),
        np.array(starts, dtype=np.int64),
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


def orbit_matrix(shape, q, counts, x, grad=False):
    code, ind, norm, ja, jb, coef = _plan(shape, q)
    return _orbit_kernel(
        code,
        q,
        np.asarray(x, dtype=float),
        *layout(shape, tuple(counts)),
        ind,
        norm,
        ja,
        jb,
        coef,
        grad,
    )


def warmup_analytic():
    orbit_matrix("tri", 2, (0, 1, 0), np.array([0.2]), True)


@lru_cache(maxsize=128)
def penalty_layout(shape, counts):
    code = SHAPE_IDS[shape]
    _, arg, _, _ = SHAPES[shape]
    kinds = np.repeat(np.arange(len(counts)), counts)
    nargs = np.repeat(arg, counts)
    starts = np.r_[0, np.cumsum(nargs)[:-1]]
    return code, kinds, nargs, starts


@njit(cache=True)
def _clip(x, lo, hi):
    return min(max(x, lo), hi)


@njit(cache=True)
def _clamp_orbit(code, k, na, a, b, c):
    if code == 1 or code == 3:
        a = _clip(a, 0.0, 1.0)
        b = _clip(b, 0.0, 1.0)
        c = _clip(c, 0.0, 1.0)
    elif code == 0:
        a = _clip(a, 0.0, 0.5 if k == 1 else 1.0)
        if k == 2:
            b = _clip(b, 0.0, 1 - a)
    elif code == 2:
        a = _clip(a, 0.0, 1 / 3 if k == 1 else 0.5 if k == 2 or k == 3 else 1.0)
        if k == 3:
            b = _clip(b, 0.0, 1 - 2 * a)
        if k == 4:
            b = _clip(b, 0.0, 1 - a)
            c = _clip(c, 0.0, 1 - a - b)
    elif code == 4:
        if na == 1:
            a = _clip(a, -1.0, 1.0)
        elif na == 2:
            b = _clip(b, -1.0, 1.0)
            a = _clip(a, 0.0, (1 - b) * 0.5)
        else:
            c = _clip(c, -1.0, 1.0)
            a = _clip(a, 0.0, (1 - c) * 0.5)
            b = _clip(b, 0.0, (1 - c) * 0.5)
    else:
        if k == 1:
            a = _clip(a, 0.0, 1.0)
        elif k == 2 or k == 3:
            a = _clip(a, 0.0, 0.5)
            if k == 3:
                b = _clip(b, 0.0, 1.0)
        elif k == 4 or k == 5:
            a = _clip(a, 0.0, 1.0)
            b = _clip(b, 0.0, 1 - a)
            if k == 5:
                c = _clip(c, 0.0, 1.0)
    return (a, b, c)


@njit(cache=True)
def _local_pen(code, k, na, a, b, c):
    u, v, w = _clamp_orbit(code, k, na, a, b, c)
    return (
        (a - u) ** 2
        + ((b - v) ** 2 if na >= 2 else 0.0)
        + ((c - w) ** 2 if na >= 3 else 0.0)
    )


@njit(cache=True)
def _penalty(code, kinds, nargs, starts, x):
    g = np.zeros(len(x))
    local = np.zeros(len(kinds))
    total = 0.0
    for i in range(len(kinds)):
        na = nargs[i]
        if na == 0:
            continue
        pos = starts[i]
        a = x[pos]
        b = x[pos + 1] if na > 1 else 0.0
        c = x[pos + 2] if na > 2 else 0.0
        v = _local_pen(code, kinds[i], na, a, b, c)
        local[i] = v
        total += v
    penalty = np.sqrt(total)
    eps = np.sqrt(np.finfo(np.float64).eps)
    for i in range(len(kinds)):
        na = nargs[i]
        if na == 0:
            continue
        pos = starts[i]
        k = kinds[i]
        a = x[pos]
        b = x[pos + 1] if na > 1 else 0.0
        c = x[pos + 2] if na > 2 else 0.0
        for j in range(na):
            h = eps * max(1.0, abs(x[pos + j]))
            new = _local_pen(
                code,
                k,
                na,
                a + h if j == 0 else a,
                b + h if j == 1 else b,
                c + h if j == 2 else c,
            )
            norm = np.sqrt(max(0.0, total - local[i] + new))
            denom = (norm + penalty) * h
            if denom != 0:
                g[pos + j] = (new - local[i]) / denom
    return penalty, g


def penalty_gradient(shape, counts, x):
    return _penalty(*penalty_layout(shape, tuple(counts)), np.asarray(x, dtype=float))


# LAPACK QR and triangular solutions


def _check(info):
    if info:
        raise LinAlgError(f"LAPACK info={info}")


# Query workspace using the actual buffers. Avoid duplicate m-by-n
# allocations at large degrees; LAPACK workspace queries do not factor data.
_QWORK = {}
_ORMWORK = {}


def _remember(cache, key, work):
    if len(cache) >= 256:
        cache.pop(next(iter(cache)))
    cache[key] = int(work[0])
    return cache[key]


def _qwork(A):
    key = A.shape
    if key in _QWORK:
        return _QWORK[key]
    _, _, w, info = dgeqrf(A, lwork=-1, overwrite_a=1)
    _check(info)
    return _remember(_QWORK, key, w)


def _ormwork(F, tau, C):
    key = (*F.shape, C.shape[1])
    if key in _ORMWORK:
        return _ORMWORK[key]
    _, w, info = dormqr(b"L", b"T", F, tau, C, lwork=-1, overwrite_c=1)
    _check(info)
    return _remember(_ORMWORK, key, w)


def qt_apply(factor, C):
    F, tau, R = factor
    m, n = F.shape
    c = np.array(C, order="F", copy=True)
    if c.ndim == 1:
        c = c[:, None]
    z, _, info = dormqr(b"L", b"T", F, tau, c, lwork=_ormwork(F, tau, c), overwrite_c=1)
    _check(info)
    return z[:n, :]


def triangular(R, b, trans=0):
    rhs = np.array(b, order="F", copy=True)
    if rhs.ndim == 1:
        rhs = rhs[:, None]
    x, info = dtrtrs(R, rhs, lower=0, trans=trans, unitdiag=0, overwrite_b=1)
    _check(info)
    return x[:, 0] if b.ndim == 1 else x


def factor_solve(A, b):
    m, n = A.shape
    if m < n:
        raise LinAlgError("wide")
    F = np.array(A, order="F", copy=True)
    F, tau, _, info = dgeqrf(F, lwork=_qwork(F), overwrite_a=1)
    _check(info)
    R = np.array(F[:n, :], order="F", copy=True)
    factor = (F, tau, R)
    w = triangular(R, qt_apply(factor, b)[:, 0])
    return w, factor


# Compiled damped Gauss–Newton/Levenberg–Marquardt solver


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
def _state(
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
    pkinds,
    pnargs,
    pstarts,
    b,
    rmap,
    positive,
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
    emptyr = np.empty(m + 1 + int(positive))
    if m < n or not np.isfinite(A).all() or not np.isfinite(G).all():
        return False, A, G, emptyQ, emptyR, emptyw, emptyr, np.empty(k)
    A = np.asfortranarray(A)
    G = np.asfortranarray(G)
    Q, R = np.linalg.qr(A)
    Q = np.asfortranarray(Q)
    R = np.ascontiguousarray(R)
    diag = np.abs(np.diag(R))
    if np.min(diag) < 1e-12 * np.max(diag) or np.max(diag) == 0:
        return False, A, G, Q, R, emptyw, emptyr, np.empty(k)
    w = _upper_vec(R, Q.T @ b)
    if not np.isfinite(w).all() or np.linalg.norm(w) > 1e8:
        return False, A, G, Q, R, w, emptyr, np.empty(k)
    r = np.empty(m + 1 + int(positive))
    r[:m] = A @ w - b
    if positive:
        r[m] = np.minimum(w, 0.0).sum()
    penalty, gp = _penalty(code, pkinds, pnargs, pstarts, x)
    r[-1] = penalty
    return np.isfinite(r).all(), A, G, Q, R, w, r, gp


@njit(cache=True)
def _jac_model(A, G, Q, R, w, r, gp, rmap, positive):
    m, n = A.shape
    k = G.shape[1]
    D = np.ascontiguousarray(G) * w[rmap].reshape(1, -1)
    E = np.zeros((n, k))
    t = r[:m] @ G
    for j in range(k):
        E[rmap[j], j] = t[j]
    V = _lower_trans_matrix(R, E)
    C = Q.T @ D + V
    # J = D + A w' = D - Q (QᵀD + R^{-T}E). No matrix
    # of weight derivatives is needed. The positivity derivative needs
    # only one transposed triangular solve with the negative-weight mask.
    model = np.empty((len(r), k))
    model[:m, :] = D - Q @ C
    if positive:
        mask = (w < 0.0).astype(np.float64)
        z = _lower_trans_vec(R, mask)
        model[m, :] = -z @ C
    model[-1, :] = gp
    return model


@njit(cache=True)
def _lm(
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
    pkinds,
    pnargs,
    pstarts,
    b,
    rmap,
    positive,
    budget,
    target,
    initial_damping,
):
    y = x.copy()
    ndof = len(y)
    ok, A, G, Q, R, w, r, gp = _state(
        code,
        q,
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
        pkinds,
        pnargs,
        pstarts,
        b,
        rmap,
        positive,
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
            J = _jac_model(A, G, Q, R, w, r, gp, rmap, positive)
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
        ok2, A2, G2, Q2, R2, w2, r2, gp2 = _state(
            code,
            q,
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
            pkinds,
            pnargs,
            pstarts,
            b,
            rmap,
            positive,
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


def minimise_native(domain, x, maxfev=10000, target=1e-12, initial_damping=1e-3):
    code, ind, norm, ja, jb, coef = _plan(domain.shape, domain.q)
    _, pkinds, pnargs, pstarts = penalty_layout(domain.shape, domain.counts)
    # Use the same minimization budget convention as v4.
    budget = max(1, maxfev // (domain.ndof + 1))
    return _lm(
        code,
        domain.q,
        np.asarray(x, dtype=float),
        *layout(domain.shape, domain.counts),
        ind,
        norm,
        ja,
        jb,
        coef,
        pkinds,
        pnargs,
        pstarts,
        domain.b,
        domain.arg_orbits,
        domain.pos,
        budget,
        target,
        initial_damping,
    )


def warmup_native():
    """Compile both the analytic objective and native LM once, before a search."""
    d = Domain("tri", 2, (0, 1, 0), True)
    minimise_native(d, np.array([0.2]), 100)


if __name__ == "__main__":
    main()
