"""Construct and search for boundary-collocated positive-interior (PI) cubature rules.

These rules have full domain symmetry, strictly positive weights, all nodes inside the
closed domain, and prescribed boundary nodes that coincide with an exact facet quadrature
rule (Gauss-Lobatto on intervals, edges, and tensor-product boxes; diagonal-E SBP
facet-collocated rules on triangles, tetrahedra, squares, and cubes).

Usage:
    python code/sbp_collocated.py interval --degree 5 --out results
    python code/sbp_collocated.py square --degree 7 --facet lgl --out results
    python code/sbp_collocated.py cube --degree 5 --facet lgl --out results
    python code/sbp_collocated.py triangle --degree 5 --facet sbp-lgl --out results
    python code/sbp_collocated.py tetra --degree 3 --facet sbp-lgl --out results
"""
import argparse
import tempfile
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

# Keep BLAS/OpenMP single-threaded for deterministic, reproducible solves.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

import numpy as np
from atlas_kernels import compiled, legendre as legendre_tables
from scipy.optimize import nnls
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.linalg import qr as scipy_qr, solve_triangular

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from rule_io import dumps_rule, load_rule
from prepare_pr_rules import is_proven_and_ready
import boundary_check

FAMILY_ID = "boundary_collocated"
FAMILY_TAG = "SBP"
AUTHOR_NAME = "Antigravity (AI-assisted)"
SCRIPT_REL = "code/sbp_collocated.py"

DOMAIN_SYM = {
    "interval": "C1",
    "triangle": "T2",
    "square": "C2",
    "tetra": "T3",
    "cube": "C3",
}
DOMAIN_DIM = {
    "interval": 1,
    "triangle": 2,
    "square": 2,
    "tetra": 3,
    "cube": 3,
}
DOMAIN_VOL = {
    "interval": 2.0,
    "triangle": 0.5,
    "square": 4.0,
    "tetra": 1.0 / 6.0,
    "cube": 8.0,
}

RES_ACCEPT = 1e-13
MIN_WEIGHT = 1e-12
MIN_PAIR_DIST = 1e-6


# ---------------------------------------------------------------- 1D Gauss and Lobatto rules

def gauss_legendre_1d(m):
    """Return m-point Gauss-Legendre nodes and weights on [-1, 1], exactly symmetrized."""
    if m < 1:
        raise ValueError("m must be at least 1")
    x, w = np.polynomial.legendre.leggauss(m)
    x = 0.5 * (x - x[::-1])
    w = 0.5 * (w + w[::-1])
    if m % 2 == 1:
        x[m // 2] = 0.0
    return x, w


def _legendre_val_d1_d2(n, x):
    """Evaluate P_n(x), P_n'(x), and P_n''(x) on [-1, 1]."""
    p0 = np.ones_like(x)
    p1 = x.copy()
    if n == 0:
        z = np.zeros_like(x)
        return p0, z, z
    if n == 1:
        return p1, np.ones_like(x), np.zeros_like(x)
    for k in range(1, n):
        p2 = ((2 * k + 1) * x * p1 - k * p0) / (k + 1)
        p0 = p1
        p1 = p2
    denom = x * x - 1.0
    dp = n * (x * p1 - p0) / denom
    d2p = (2.0 * x * dp - n * (n + 1) * p1) / (1.0 - x * x)
    return p1, dp, d2p


def gauss_lobatto_1d(m):
    """Return m-point Gauss-Lobatto nodes and weights on [-1, 1] (exact for degree 2m - 3)."""
    if m < 2:
        raise ValueError("Gauss-Lobatto requires m >= 2")
    if m == 2:
        return np.array([-1.0, 1.0]), np.array([1.0, 1.0])
    if m == 3:
        return np.array([-1.0, 0.0, 1.0]), np.array([1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0])
    k = m - 2
    idx = np.arange(1, k, dtype=float)
    off = np.sqrt(idx * (idx + 2.0) / ((2.0 * idx + 1.0) * (2.0 * idx + 3.0)))
    jac = np.diag(off, 1) + np.diag(off, -1)
    interior, _ = np.linalg.eigh(jac)
    for _ in range(6):
        _, dp, d2p = _legendre_val_d1_d2(m - 1, interior)
        step = dp / d2p
        interior = interior - step
        if float(np.max(np.abs(step))) < 1e-16:
            break
    interior = 0.5 * (interior - interior[::-1])
    if k % 2 == 1:
        interior[k // 2] = 0.0
    x = np.concatenate(([-1.0], interior, [1.0]))
    p_end, _, _ = _legendre_val_d1_d2(m - 1, interior)
    w_end = 2.0 / (m * (m - 1))
    w_int = 2.0 / (m * (m - 1) * p_end * p_end)
    w_int = 0.5 * (w_int + w_int[::-1])
    w = np.concatenate(([w_end], w_int, [w_end]))
    return x, w


# ---------------------------------------------------------------- monomial verification

def monomial_residual(domain, degree, nodes, weights):
    """Maximum absolute monomial moment error divided by domain volume."""
    d = DOMAIN_DIM[domain]
    exps = [t for t in itertools.product(range(degree + 1), repeat=d) if sum(t) <= degree]
    powers = [np.vstack([nodes[:, c] ** k for k in range(degree + 1)]) for c in range(d)]
    worst = 0.0
    for t in exps:
        if domain in ("interval", "square", "cube"):
            exact = 1.0
            for a in t:
                exact *= 0.0 if a % 2 else 2.0 / (a + 1)
        else:
            num = 1
            for a in t:
                num *= math.factorial(a)
            exact = num / math.factorial(d + sum(t))
        vals = powers[0][t[0]]
        for c in range(1, d):
            vals = vals * powers[c][t[c]]
        err = abs(float(vals @ weights) - exact)
        if err > worst:
            worst = err
    return worst / DOMAIN_VOL[domain]


def boundary_margin(domain, nodes):
    """Distance of nodes to the domain boundary (negative = outside)."""
    if domain in ("interval", "square", "cube"):
        return float((1.0 - np.abs(nodes)).min())
    bary = np.column_stack([nodes, 1.0 - nodes.sum(axis=1)])
    return float(bary.min())


def _minimum_distance(nodes):
    """Compare squared distances and stop accumulating once the best is exceeded."""
    best = np.inf
    for i in range(len(nodes)):
        for j in range(i):
            distance = 0.0
            for c in range(nodes.shape[1]):
                delta = nodes[i, c] - nodes[j, c]
                distance += delta * delta
                if distance >= best:
                    break
            if distance < best:
                best = distance
                if best == 0.0:
                    return 0.0
    return math.sqrt(best)


_distance_fast = compiled(_minimum_distance)


def min_pair_distance(nodes):
    """Minimum Euclidean distance between distinct nodes."""
    n = len(nodes)
    if n >= 256 and _distance_fast is not None and nodes.dtype == np.float64:
        return _distance_fast(nodes)
    if n < 2:
        return float("inf")
    best = float("inf")
    for i in range(n - 1):
        diffs = nodes[i + 1:] - nodes[i]
        dists = np.linalg.norm(diffs, axis=1)
        cur = float(dists.min())
        if cur < best:
            best = cur
    return best


def _clean_simplex_row(row):
    """Format a simplex coordinate row so boundary sums equal 1 exactly."""
    vals = [0.0 if abs(v) < 1e-15 else float(v) for v in row]
    s = sum(vals)
    if abs(1.0 - s) < 1e-14:
        max_i = max(range(len(vals)), key=lambda i: vals[i])
        other = sum(vals[i] for i in range(len(vals)) if i != max_i)
        vals[max_i] = 1.0 - other
    return vals


def _clean_box_row(row):
    """Format a box coordinate row so boundary coordinates equal exact +/-1 or 0."""
    vals = []
    for v in row:
        fv = float(v)
        if abs(fv) < 1e-15:
            vals.append(0.0)
        elif abs(abs(fv) - 1.0) < 1e-14:
            vals.append(1.0 if fv > 0.0 else -1.0)
        else:
            vals.append(fv)
    return vals


# ---------------------------------------------------------------- invariant orthonormal bases

def _legendre_table(x, nmax):
    """Compute P_k(x) and P_k'(x) for k = 0..nmax on a 1D array x."""
    return legendre_tables(x, nmax)


def _homog_jacobi_with_deriv(alpha, a, s, nmax):
    """Division-free R_m(a, s) = s^m P_m^(alpha, 0)(a / s) and derivatives wrt a, s."""
    r = np.empty((nmax + 1, len(a)), dtype=a.dtype)
    da = np.empty_like(r)
    ds = np.empty_like(r)
    r[0] = 1.0
    da[0] = 0.0
    ds[0] = 0.0
    if nmax:
        r[1] = 0.5 * ((alpha + 2.0) * a + alpha * s)
        da[1] = 0.5 * (alpha + 2.0)
        ds[1] = 0.5 * alpha
    if nmax > 1:
        if _jacobi_fast is not None and a.dtype == s.dtype == np.float64 and a.shape == s.shape:
            _jacobi_fast(alpha, a, s, r, da, ds, np.arange(len(a)))
        else:
            _jacobi_rows(alpha, a, s, r, da, ds, (slice(None),))
    return r, da, ds


def _jacobi_rows(alpha, a, s, r, da, ds, columns):
    """Advance the polynomial and both partial derivatives in the same pass."""
    nmax = len(r) - 1
    for m in range(1, nmax):
        c0 = 2.0 * (m + 1) * (m + alpha + 1) * (2 * m + alpha)
        c1 = (2 * m + alpha + 1) * (2 * m + alpha + 2) * (2 * m + alpha)
        c2 = (2 * m + alpha + 1) * (alpha * alpha)
        c3 = 2.0 * (m + alpha) * m * (2 * m + alpha + 2)
        for i in columns:
            lin = c1 * a[i] + c2 * s[i]
            factor = c3 * (s[i] * s[i])
            r[m + 1, i] = (lin * r[m, i] - factor * r[m - 1, i]) / c0
            da[m + 1, i] = (c1 * r[m, i] + lin * da[m, i] - factor * da[m - 1, i]) / c0
            ds[m + 1, i] = (c2 * r[m, i] + lin * ds[m, i]
                            - 2.0 * c3 * s[i] * r[m - 1, i] - factor * ds[m - 1, i]) / c0


def _box_rows(p, dp, permutations, offsets, scales, vals, grads):
    """Sum symmetric products and their gradients without per-permutation scratch arrays."""
    dim = p.shape[2]
    for row in range(len(scales)):
        for term in range(offsets[row], offsets[row + 1]):
            powers = permutations[term]
            for i in range(vals.shape[1]):
                value = 1.0
                for c in range(dim):
                    value *= p[powers[c], i, c]
                vals[row, i] += scales[row] * value
                if grads is not None:
                    for c in range(dim):
                        partial = dp[powers[c], i, c]
                        for k in range(dim):
                            if k != c:
                                partial *= p[powers[k], i, k]
                        grads[row, i, c] += scales[row] * partial


_jacobi_fast = compiled(_jacobi_rows)
_box_fast = compiled(_box_rows)


class BoxInvariantBasis:
    """Full-symmetry invariant orthonormal Legendre basis on square [-1, 1]^2 or cube [-1, 1]^3."""

    def __init__(self, dim, degree):
        self.dim = dim
        self.degree = degree
        self.indices = []
        for exps in itertools.product(range(0, degree + 1, 2), repeat=dim):
            if sum(exps) <= degree and list(exps) == sorted(exps, reverse=True):
                self.indices.append(exps)
        self.m = len(self.indices)
        self.norms = []
        self.perms = []
        for exps in self.indices:
            unique_perms = sorted(set(itertools.permutations(exps)))
            self.perms.append(unique_perms)
            scale = 1.0
            for a in exps:
                scale *= math.sqrt((2 * a + 1) / 2.0)
            self.norms.append(scale / math.sqrt(len(unique_perms)))
        self.offsets = np.cumsum([0] + [len(group) for group in self.perms])
        self.permutations = np.array(list(itertools.chain.from_iterable(self.perms)))
        self.scales = np.asarray(self.norms)
        self.exact = np.zeros(self.m)
        self.exact[0] = math.sqrt(2.0 ** dim)

    def eval_values(self, pts):
        """Evaluate the invariant basis without forming unused derivatives."""
        p = legendre_tables(pts, self.degree, derivative=False)
        npts = len(pts)
        vals = np.zeros((self.m, npts))
        if _box_fast is not None and pts.dtype == np.float64 and npts * self.m >= 256:
            if pts.shape[1] != self.dim:
                raise ValueError("Unexpected box dimension")
            _box_fast(p, None, self.permutations, self.offsets, self.scales, vals, None)
            return vals
        p_tabs = p.transpose(2, 0, 1)
        for row, (perm_list, scale) in enumerate(zip(self.perms, self.norms)):
            for perm in perm_list:
                value = np.ones(npts)
                for c in range(self.dim):
                    value *= p_tabs[c][perm[c]]
                vals[row] += scale * value
        return vals

    def eval_and_grad(self, pts):
        """Return values (M, P) and coordinate gradients (M, P, dim) at points pts (P, dim)."""
        p, dp = _legendre_table(pts, self.degree)
        npts = len(pts)
        vals = np.zeros((self.m, npts))
        grads = np.zeros((self.m, npts, self.dim))
        if _box_fast is not None and pts.dtype == np.float64 and npts * self.m >= 256:
            if pts.shape[1] != self.dim:
                raise ValueError("Unexpected box dimension")
            _box_fast(p, dp, self.permutations, self.offsets, self.scales, vals, grads)
            return vals, grads
        p_tabs = p.transpose(2, 0, 1)
        dp_tabs = dp.transpose(2, 0, 1)
        for row, (perm_list, scale) in enumerate(zip(self.perms, self.norms)):
            for perm in perm_list:
                prod_v = np.ones(npts)
                for c in range(self.dim):
                    prod_v = prod_v * p_tabs[c][perm[c]]
                vals[row] += scale * prod_v
                for c in range(self.dim):
                    g = dp_tabs[c][perm[c]]
                    for k in range(self.dim):
                        if k != c:
                            g = g * p_tabs[k][perm[k]]
                    grads[row, :, c] += scale * g
        return vals, grads


FAST_BASIS = True


def _raw_degrees_2d(degree):
    return np.array([i + j for i in range(degree + 1) for j in range(degree - i + 1)], dtype=int)


def _triangle_rows(n, p1, p1_a, p1_s, a2, vals, grads, degree_major):
    """Fill the triangular PKD rows with scalar Jacobi recurrences, no row temporaries."""
    npts = len(a2)
    offset = 0
    for i in range(n + 1):
        alpha = 2.0 * i + 1.0
        for t in range(npts):
            prev = 1.0
            dprev = 0.0
            r = 1.0
            da = 0.0
            for j in range(n - i + 1):
                degree = i + j
                row = degree * (degree + 1) // 2 + i if degree_major else offset + j
                c = math.sqrt((2.0 * i + 1.0) * (2.0 * i + 2.0 * j + 2.0))
                pi = p1[i, t]
                vals[row, t] = c * pi * r
                if grads is not None:
                    g0 = c * (-p1_a[i, t] + p1_s[i, t]) * r
                    g1 = c * (p1_a[i, t] + p1_s[i, t]) * r
                    g2 = c * pi * (2.0 * da)
                    if degree_major:
                        grads[0, row, t] = g0
                        grads[1, row, t] = g1
                        grads[2, row, t] = g2
                    else:
                        grads[row, t, 0] = g0
                        grads[row, t, 1] = g1
                        grads[row, t, 2] = g2
                if j == n - i:
                    break
                if j == 0:
                    next_r = 0.5 * ((alpha + 2.0) * a2[t] + alpha)
                    next_da = 0.5 * (alpha + 2.0)
                else:
                    c0 = 2.0 * (j + 1) * (j + alpha + 1) * (2 * j + alpha)
                    c1 = (2 * j + alpha + 1) * (2 * j + alpha + 2) * (2 * j + alpha)
                    c2 = (2 * j + alpha + 1) * (alpha * alpha)
                    c3 = 2.0 * (j + alpha) * j * (2 * j + alpha + 2)
                    lin = c1 * a2[t] + c2
                    next_r = (lin * r - c3 * prev) / c0
                    next_da = (c1 * r + lin * da - c3 * dprev) / c0 if grads is not None else 0.0
                prev, r = r, next_r
                dprev, da = da, next_da
        offset += n - i + 1


_triangle_fast = compiled(_triangle_rows)


def _pkd_raw_fast_2d(degree, bary, degree_major=False, values_only=False):
    """Vectorised version of _simplex_pkd_raw for the triangle: the Jacobi recursion over j runs for all i at once."""
    n = degree
    npts = len(bary)
    l0, l1, l2 = bary[:, 0], bary[:, 1], bary[:, 2]
    a1 = l1 - l0
    s1 = l0 + l1
    a2 = 2.0 * l2 - 1.0
    p1, p1_a, p1_s = _homog_jacobi_with_deriv(0.0, a1, s1, n)
    total = (n + 1) * (n + 2) // 2
    if _triangle_fast is not None and bary.dtype == np.float64 and total * npts >= 256:
        vals = np.empty((total, npts))
        grads = None if values_only else (np.empty((3, total, npts)) if degree_major else np.empty((total, npts, 3)))
        _triangle_fast(n, p1, p1_a, p1_s, a2, vals, grads, degree_major)
        return vals, grads
    ii = np.arange(n + 1)
    alpha = (2.0 * ii + 1.0)[:, None]
    offs = np.concatenate(([0], np.cumsum(n - ii + 1)[:-1]))
    total = int(np.sum(n - ii + 1))
    vals = np.empty((total, npts))
    if values_only:
        grads = None
    else:
        grads = np.empty((3, total, npts)) if degree_major else np.empty((total, npts, 3))
    dstart = np.concatenate(([0], np.cumsum(np.arange(n + 1) + 1)[:-1]))
    cc = np.sqrt((2.0 * ii + 1.0)[:, None] * (2.0 * ii[:, None] + 2.0 * np.arange(n + 1)[None, :] + 2.0))  # (i, j)
    r_prev = None
    r = np.ones((n + 1, npts))
    da = np.zeros((n + 1, npts))
    da_prev = None
    for j in range(n + 1):
        k = n - j + 1
        c = cc[:k, j][:, None]
        pi, pia, pis = p1[:k], p1_a[:k], p1_s[:k]
        if values_only:
            rows = dstart[j:j + k] + np.arange(k) if degree_major else offs[:k] + j
            vals[rows] = c * pi * r[:k]
        elif degree_major:
            rows = dstart[j:j + k] + np.arange(k)
            vals[rows] = c * pi * r[:k]
            grads[0, rows] = c * (-pia + pis) * r[:k]
            grads[1, rows] = c * (pia + pis) * r[:k]
            grads[2, rows] = c * pi * (2.0 * da[:k])
        else:
            rows = offs[:k] + j
            vals[rows] = c * pi * r[:k]
            grads[rows, :, 0] = c * (-pia + pis) * r[:k]
            grads[rows, :, 1] = c * (pia + pis) * r[:k]
            grads[rows, :, 2] = c * pi * (2.0 * da[:k])
        if j == n:
            break
        kk = n - (j + 1) + 1
        al = alpha[:kk]
        if j == 0:
            r_next = 0.5 * ((al + 2.0) * a2[None, :] + al)
            da_next = np.broadcast_to(0.5 * (al + 2.0), (kk, npts)).copy() if not values_only else None
        else:
            m = j
            c0 = 2.0 * (m + 1) * (m + al + 1) * (2 * m + al)
            c1 = (2 * m + al + 1) * (2 * m + al + 2) * (2 * m + al)
            c2 = (2 * m + al + 1) * (al * al)
            c3 = 2.0 * (m + al) * m * (2 * m + al + 2)
            lin = c1 * a2[None, :] + c2
            r_next = (lin * r[:kk] - c3 * r_prev[:kk]) / c0
            da_next = (c1 * r[:kk] + lin * da[:kk] - c3 * da_prev[:kk]) / c0 if not values_only else None
        r_prev, da_prev = r, da
        r, da = r_next, da_next
    return vals, grads


def _tetra_block(i, j, row, first, second, third, vals, grads, degrees, columns):
    """Fill all k for one (i,j) without allocating arrays per basis function."""
    p1, da1, ds1 = first
    p2, da2, ds2 = second
    p3, da3, _ = third
    for k in range(len(p3)):
        scale = math.sqrt((2 * i + 1) * (2 * i + 2 * j + 2) * (2 * i + 2 * j + 2 * k + 3))
        degrees[row + k] = i + j + k
        for t in columns:
            x = p1[i, t]
            y = p2[j, t]
            z = p3[k, t]
            vals[row + k, t] = scale * x * y * z
            if grads is not None:
                shared = x * (-da2[j, t] + ds2[j, t])
                grads[row + k, t, 0] = scale * ((-da1[i, t] + ds1[i, t]) * y + shared) * z
                grads[row + k, t, 1] = scale * ((da1[i, t] + ds1[i, t]) * y + shared) * z
                grads[row + k, t, 2] = scale * (x * (da2[j, t] + ds2[j, t])) * z
                grads[row + k, t, 3] = scale * (x * y) * (2.0 * da3[k, t])


_tetra_fast = compiled(_tetra_block)


def _simplex_pkd_raw(dim, degree, bary, values_only=False):
    """Evaluate division-free orthonormal PKD basis (N_basis, P) and barycentric gradients (N_basis, P, dim+1)."""
    npts = len(bary)
    if dim == 2:
        if FAST_BASIS:
            v, g = _pkd_raw_fast_2d(degree, bary, values_only=values_only)
            return v, g, _raw_degrees_2d(degree)
        l0 = bary[:, 0]
        l1 = bary[:, 1]
        l2 = bary[:, 2]
        a1 = l1 - l0
        s1 = l0 + l1
        a2 = 2.0 * l2 - 1.0
        s2 = np.ones(npts)
        p1, p1_a, p1_s = _homog_jacobi_with_deriv(0.0, a1, s1, degree)
        vals = []
        grads = []
        degs = []
        for i in range(degree + 1):
            p2, p2_a, _ = _homog_jacobi_with_deriv(2 * i + 1.0, a2, s2, degree - i)
            for j in range(degree - i + 1):
                c = math.sqrt((2 * i + 1) * (2 * i + 2 * j + 2))
                v = c * p1[i] * p2[j]
                g = np.zeros((npts, 3))
                g[:, 0] = c * (-p1_a[i] + p1_s[i]) * p2[j]
                g[:, 1] = c * (p1_a[i] + p1_s[i]) * p2[j]
                g[:, 2] = c * p1[i] * (2.0 * p2_a[j])
                vals.append(v)
                grads.append(g)
                degs.append(i + j)
        return np.array(vals), np.array(grads), np.array(degs, dtype=int)
    l0 = bary[:, 0]
    l1 = bary[:, 1]
    l2 = bary[:, 2]
    l3 = bary[:, 3]
    s1 = l0 + l1
    a1 = l1 - l0
    s2 = l0 + l1 + l2
    a2 = l2 - s1
    a3 = 2.0 * l3 - 1.0
    s3 = np.ones(npts)
    first = _homog_jacobi_with_deriv(0.0, a1, s1, degree)
    count = math.comb(degree + 3, 3)
    vals = np.empty((count, npts))
    grads = None if values_only else np.empty((count, npts, 4))
    degs = np.empty(count, dtype=int)
    use_jit = _tetra_fast is not None and bary.dtype == np.float64 and count * npts >= 512
    fill = _tetra_fast if use_jit else _tetra_block
    columns = np.arange(npts) if use_jit else (slice(None),)
    # The third factor depends only on i+j, not on the individual indices.
    # Reuse these O(n^2 * points) tables instead of recalculating them O(n^2) times.
    third_tables = [_homog_jacobi_with_deriv(2 * m + 2.0, a3, s3, degree - m)
                    for m in range(degree + 1)]
    row = 0
    for i in range(degree + 1):
        second = _homog_jacobi_with_deriv(2 * i + 1.0, a2, s2, degree - i)
        for j in range(degree - i + 1):
            fill(i, j, row, first, second, third_tables[i + j], vals, grads, degs, columns)
            row += degree - i - j + 1
    return vals, grads, degs


def _count_simplex_invariants(dim, degree):
    """Exact dimension of S_{dim+1}-invariant polynomials of degree <= n (Burnside)."""
    perms = list(itertools.permutations(range(dim + 1)))
    tot = 0
    for sg in perms:
        seen = [False] * (dim + 1)
        lens = []
        for i in range(dim + 1):
            if not seen[i]:
                j = i
                clen = 0
                while not seen[j]:
                    seen[j] = True
                    j = sg[j]
                    clen += 1
                lens.append(clen)
        ways = [1] + [0] * degree
        for clen in lens:
            for m in range(clen, degree + 1):
                ways[m] += ways[m - clen]
        tot += ways[degree]
    return tot // len(perms)


class SimplexInvariantBasis:
    """S_{dim+1}-invariant orthonormal PKD basis on triangle (dim=2) or tetrahedron (dim=3)."""

    def __init__(self, dim, degree):
        self.dim = dim
        self.degree = degree
        self.vol = 0.5 if dim == 2 else 1.0 / 6.0
        rng = np.random.default_rng(1000 * dim + degree)
        perms = list(itertools.permutations(range(dim + 1)))
        ranks = []
        prev = 0
        for deg in range(degree + 1):
            cur = _count_simplex_invariants(dim, deg)
            ranks.append(cur - prev)
            prev = cur
        self.m = prev
        nprobe = max(60, 4 * max(ranks) + 20)
        bary = rng.dirichlet(np.full(dim + 1, 0.7), size=nprobe)
        vals0, _, degs = _simplex_pkd_raw(dim, degree, bary, values_only=True)
        avg = np.zeros_like(vals0)
        for sg in perms:
            v_p, _, _ = _simplex_pkd_raw(dim, degree, bary[:, list(sg)], values_only=True)
            avg += v_p
        avg /= len(perms)
        # sparse projection: every invariant combines only raw functions of its own degree
        data, cols, indptr = [], [], [0]
        for deg in range(degree + 1):
            r = ranks[deg]
            if r == 0:
                continue
            idx = np.flatnonzero(degs == deg)
            blk = avg[idx, :]
            u, _, _ = np.linalg.svd(blk, full_matrices=False)
            for col in range(r):
                coef = u[:, col]
                if deg == 0 and coef[0] < 0.0:
                    coef = -coef
                data.append(coef)
                cols.append(idx)
                indptr.append(indptr[-1] + len(idx))
        self.proj = csr_matrix((np.concatenate(data), np.concatenate(cols), np.array(indptr)),
                               shape=(len(indptr) - 1, len(degs)))
        # dense blocks per degree (rows of this degree times the raw functions of this degree)
        self.blocks = []
        row = 0
        for deg in range(degree + 1):
            r = ranks[deg]
            if r == 0:
                continue
            idx = np.flatnonzero(degs == deg)
            self.blocks.append((deg, row, row + r, self.proj[row:row + r][:, idx].toarray()))
            row += r
        self.exact = np.zeros(self.m)
        self.exact[0] = math.sqrt(self.vol)

    def _eval_and_grad_blocks(self, bary):
        """Triangle: vectorised raw basis in degree-major layout, dense BLAS products per degree."""
        raw_v, raw_g = _pkd_raw_fast_2d(self.degree, bary, degree_major=True)
        npts = len(bary)
        vals = np.empty((self.m, npts))
        grads = np.empty((self.m, npts, 3))
        for deg, r0, r1, q in self.blocks:
            d0 = deg * (deg + 1) // 2
            vals[r0:r1] = q @ raw_v[d0:d0 + deg + 1]
            for c in range(3):
                grads[r0:r1, :, c] = q @ raw_g[c, d0:d0 + deg + 1]
        return vals, grads

    def eval_values(self, bary):
        """Invariant values (M, P), without unused gradients."""
        if self.dim != 2 or not FAST_BASIS:
            raw_v, _, _ = _simplex_pkd_raw(self.dim, self.degree, bary, values_only=True)
            return self.proj @ raw_v
        raw_v, _ = _pkd_raw_fast_2d(self.degree, bary, degree_major=True, values_only=True)
        vals = np.empty((self.m, len(bary)))
        for deg, r0, r1, q in self.blocks:
            d0 = deg * (deg + 1) // 2
            vals[r0:r1] = q @ raw_v[d0:d0 + deg + 1]
        return vals

    def eval_and_grad(self, bary):
        """Return invariant values (M, P) and barycentric gradients (M, P, dim+1)."""
        if self.dim == 2 and FAST_BASIS:
            return self._eval_and_grad_blocks(bary)
        raw_v, raw_g, _ = _simplex_pkd_raw(self.dim, self.degree, bary)
        vals = self.proj @ raw_v
        npts = len(bary)
        grads = np.zeros((self.m, npts, self.dim + 1))
        for c in range(self.dim + 1):
            grads[:, :, c] = self.proj @ raw_g[:, :, c]
        return vals, grads


# ---------------------------------------------------------------- orbit expansions and parameterizations

def _expand_box_orbit(rep):
    """Expand a single representative in [0, 1]^d under all signed coordinate permutations."""
    d = len(rep)
    pts = {}
    for perm in itertools.permutations(range(d)):
        base = [rep[i] for i in perm]
        for signs in itertools.product((-1.0, 1.0), repeat=d):
            pt = tuple(0.0 if abs(base[c]) < 1e-15 else signs[c] * base[c] for c in range(d))
            key = tuple(round(v, 11) for v in pt)
            if key not in pts:
                pts[key] = pt
    return np.array(list(pts.values()), dtype=float)


def _expand_simplex_orbit(bary_rep):
    """Expand a single barycentric representative under all vertex permutations."""
    pts = {}
    for perm in itertools.permutations(bary_rep):
        pt = tuple(0.0 if abs(v) < 1e-15 else float(v) for v in perm)
        key = tuple(round(v, 11) for v in pt)
        if key not in pts:
            pts[key] = pt
    return np.array(list(pts.values()), dtype=float)


def _sigmoid(u):
    """Numerically stable sigmoid sigma(u) and its derivative sigma'(u)."""
    if u >= 0.0:
        z = math.exp(-u)
        s = 1.0 / (1.0 + z)
    else:
        z = math.exp(u)
        s = z / (1.0 + z)
    return s, s * (1.0 - s)


def _softmax(logits):
    """Softmax probabilities p and Jacobian dp/d(logits) for a 1D numpy array."""
    shifted = logits - np.max(logits)
    ex = np.exp(shifted)
    p = ex / np.sum(ex)
    jac = np.diag(p) - np.outer(p, p)
    return p, jac


def _box_orbit_rep_and_jac(dim, kind, params):
    """Return representative coordinates (dim,), multiplicity, and d(rep)/d(params) (dim, n_p)."""
    if dim == 2:
        if kind == "center":
            return np.array([0.0, 0.0]), 1, np.zeros((2, 0))
        if kind == "axis":
            a, da = _sigmoid(params[0])
            return np.array([a, 0.0]), 4, np.array([[da], [0.0]])
        if kind == "diag":
            a, da = _sigmoid(params[0])
            return np.array([a, a]), 4, np.array([[da], [da]])
        if kind == "gen":
            a, da = _sigmoid(params[0])
            b, db = _sigmoid(params[1])
            return np.array([a, b]), 8, np.array([[da, 0.0], [0.0, db]])
        raise ValueError("unknown square orbit kind: %s" % kind)
    if kind == "center":
        return np.array([0.0, 0.0, 0.0]), 1, np.zeros((3, 0))
    if kind == "axis":
        a, da = _sigmoid(params[0])
        return np.array([a, 0.0, 0.0]), 6, np.array([[da], [0.0], [0.0]])
    if kind == "diag3":
        a, da = _sigmoid(params[0])
        return np.array([a, a, a]), 8, np.array([[da], [da], [da]])
    if kind == "diag2":
        a, da = _sigmoid(params[0])
        return np.array([a, a, 0.0]), 12, np.array([[da], [da], [0.0]])
    if kind == "plane0":
        a, da = _sigmoid(params[0])
        b, db = _sigmoid(params[1])
        return np.array([a, b, 0.0]), 24, np.array([[da, 0.0], [0.0, db], [0.0, 0.0]])
    if kind == "plane2":
        a, da = _sigmoid(params[0])
        b, db = _sigmoid(params[1])
        return np.array([a, a, b]), 24, np.array([[da, 0.0], [da, 0.0], [0.0, db]])
    if kind == "gen":
        a, da = _sigmoid(params[0])
        b, db = _sigmoid(params[1])
        c, dc = _sigmoid(params[2])
        return np.array([a, b, c]), 48, np.array([[da, 0.0, 0.0], [0.0, db, 0.0], [0.0, 0.0, dc]])
    raise ValueError("unknown cube orbit kind: %s" % kind)


def _simplex_orbit_rep_and_jac(dim, kind, params):
    """Return barycentric representative (dim+1,), multiplicity, and d(bary)/d(params) (dim+1, n_p)."""
    if dim == 2:
        if kind == "center":
            return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]), 1, np.zeros((3, 0))
        if kind == "sym3":
            # (a, a, 1 - 2a) via softmax of (0, 0, u)
            p, jac = _softmax(np.array([0.0, 0.0, params[0]]))
            return p, 3, jac[:, 2:3]
        if kind == "gen6":
            p, jac = _softmax(np.array([0.0, params[0], params[1]]))
            return p, 6, jac[:, 1:3]
        raise ValueError("unknown triangle orbit kind: %s" % kind)
    if kind == "center":
        return np.array([0.25, 0.25, 0.25, 0.25]), 1, np.zeros((4, 0))
    if kind == "sym4":
        p, jac = _softmax(np.array([0.0, 0.0, 0.0, params[0]]))
        return p, 4, jac[:, 3:4]
    if kind == "sym6":
        # (a, a, 1/2 - a, 1/2 - a) with a = 0.5 * sigmoid(u)
        s, ds = _sigmoid(params[0])
        a = 0.5 * s
        da = 0.5 * ds
        b = 0.5 - a
        return np.array([a, a, b, b]), 6, np.array([[da], [da], [-da], [-da]])
    if kind == "sym12":
        p, jac = _softmax(np.array([0.0, 0.0, params[0], params[1]]))
        return p, 12, jac[:, 2:4]
    if kind == "gen24":
        p, jac = _softmax(np.array([0.0, params[0], params[1], params[2]]))
        return p, 24, jac[:, 1:4]
    raise ValueError("unknown tetra orbit kind: %s" % kind)


BOX_ORBIT_META = {
    2: {
        "center": (1, 0),
        "axis": (4, 1),
        "diag": (4, 1),
        "gen": (8, 2),
    },
    3: {
        "center": (1, 0),
        "axis": (6, 1),
        "diag3": (8, 1),
        "diag2": (12, 1),
        "plane0": (24, 2),
        "plane2": (24, 2),
        "gen": (48, 3),
    },
}

SIMPLEX_ORBIT_META = {
    2: {
        "center": (1, 0),
        "sym3": (3, 1),
        "gen6": (6, 2),
    },
    3: {
        "center": (1, 0),
        "sym4": (4, 1),
        "sym6": (6, 1),
        "sym12": (12, 2),
        "gen24": (24, 3),
    },
}


# Static coordinate-to-parameter maps for the existing orbit parametrizations.
_BOX_PARAM_MAP = {
    2: {"center": [-1, -1], "axis": [0, -1], "diag": [0, 0], "gen": [0, 1]},
    3: {"center": [-1, -1, -1], "axis": [0, -1, -1], "diag3": [0, 0, 0],
        "diag2": [0, 0, -1], "plane0": [0, 1, -1], "plane2": [0, 0, 1], "gen": [0, 1, 2]},
}
_SIMPLEX_PARAM_MAP = {
    2: {"center": [-1, -1, -1], "sym3": [-1, -1, 0], "gen6": [-1, 0, 1]},
    3: {"center": [-1, -1, -1, -1], "sym4": [-1, -1, -1, 0], "sym6": [-1, -1, -1, -1],
        "sym12": [-1, -1, 0, 1], "gen24": [-1, 0, 1, 2]},
}


def _map_orbits(theta, starts, sizes, coordinates, modes, reps, jacs):
    """Batch the existing sigmoid/softmax maps and their small analytic Jacobians.

    Mode 0 is a box, mode 1 an ordinary simplex softmax, mode 2 the tetrahedral
    pair-pair orbit. No approximation or additional clipping is introduced.
    """
    ncoords = reps.shape[1]
    for i in range(len(starts)):
        start = starts[i]
        if modes[i] == 0:
            for c in range(ncoords):
                k = coordinates[i, c]
                if k < 0:
                    reps[i, c] = 0.0
                else:
                    u = theta[start + k]
                    if u >= 0.0:
                        z = math.exp(-u)
                        a = 1.0 / (1.0 + z)
                    else:
                        z = math.exp(u)
                        a = z / (1.0 + z)
                    reps[i, c] = a
                    if jacs is not None:
                        jacs[i, c, k] = a * (1.0 - a)
        elif modes[i] == 2:
            u = theta[start]
            if u >= 0.0:
                z = math.exp(-u)
                sig = 1.0 / (1.0 + z)
            else:
                z = math.exp(u)
                sig = z / (1.0 + z)
            a = 0.5 * sig
            da = 0.5 * (sig * (1.0 - sig))
            for c in range(4):
                reps[i, c] = a if c < 2 else 0.5 - a
                if jacs is not None:
                    jacs[i, c, 0] = da if c < 2 else -da
        else:
            if sizes[i] == 0:
                for c in range(ncoords):
                    reps[i, c] = 1.0 / ncoords
                continue
            largest = 0.0
            for k in range(sizes[i]):
                largest = max(largest, theta[start + k])
            total = 0.0
            for c in range(ncoords):
                k = coordinates[i, c]
                val = theta[start + k] if k >= 0 else 0.0
                e = math.exp(val - largest)
                reps[i, c] = e
                total += e
            for c in range(ncoords):
                reps[i, c] /= total
            if jacs is not None:
                for c in range(ncoords):
                    for d in range(ncoords):
                        k = coordinates[i, d]
                        if k >= 0:
                            z = reps[i, c] * reps[i, d]
                            jacs[i, c, k] = reps[i, c] - z if c == d else -z


def _assemble_jacobian(all_vals, free_grads, packed, v, weights, mults, starts, sizes, nfixed, jac):
    """Fill coordinate and weight derivatives in one sweep over the equation rows."""
    norbits = len(v)
    for row in range(jac.shape[0]):
        for i in range(norbits):
            jac[row, i] = all_vals[row, i] * (2.0 * mults[i] * v[i])
        for i in range(len(starts)):
            scale = mults[nfixed + i] * weights[nfixed + i]
            for j in range(sizes[i]):
                value = 0.0
                for c in range(packed.shape[1]):
                    value += free_grads[row, i, c] * packed[i, c, j]
                jac[row, starts[i] + j] = scale * value


_map_orbits_fast = compiled(_map_orbits)
_assemble_fast = compiled(_assemble_jacobian)


# ---------------------------------------------------------------- boundary orbit builders

def build_square_boundary_orbits(degree, facet_kind):
    """Return fixed boundary orbits [(rep_2d, mult), ...] on [-1, 1]^2."""
    p = (degree + 1) // 2
    if facet_kind == "lgl":
        m_f = p + 1
        x1d, _ = gauss_lobatto_1d(m_f)
    elif facet_kind == "lg":
        m_f = p + 1
        x1d, _ = gauss_legendre_1d(m_f)
    elif facet_kind == "sbp-lgl":
        m_f = p + 2
        x1d, _ = gauss_lobatto_1d(m_f)
    else:
        raise ValueError("unsupported square facet kind: %s" % facet_kind)
    orbits = []
    seen = set()
    for xv in x1d:
        a = abs(float(xv))
        if a < 1e-14:
            a = 0.0
        elif abs(a - 1.0) < 1e-14:
            a = 1.0
        key = round(a, 12)
        if key in seen:
            continue
        seen.add(key)
        rep = np.array([1.0, a], dtype=float)
        mult = len(_expand_box_orbit(rep))
        orbits.append((rep, mult))
    return orbits


def build_cube_boundary_orbits(degree, facet_kind, face_nodes=None):
    """Return fixed boundary orbits [(rep_3d, mult), ...] on [-1, 1]^3."""
    if face_nodes is not None:
        raw_2d = np.asarray(face_nodes, dtype=float)
    else:
        p = (degree + 1) // 2
        if facet_kind == "lgl":
            x1d, _ = gauss_lobatto_1d(p + 1)
        elif facet_kind == "lg":
            x1d, _ = gauss_legendre_1d(p + 1)
        else:
            raise ValueError("unsupported cube facet kind: %s" % facet_kind)
        grid = np.array(list(itertools.product(x1d, x1d)), dtype=float)
        raw_2d = grid
    orbits = []
    seen = set()
    for row in raw_2d:
        coords = sorted((1.0, abs(float(row[0])), abs(float(row[1]))), reverse=True)
        cleaned = []
        for v in coords:
            if v < 1e-14:
                cleaned.append(0.0)
            elif abs(v - 1.0) < 1e-14:
                cleaned.append(1.0)
            else:
                cleaned.append(v)
        key = tuple(round(v, 11) for v in cleaned)
        if key in seen:
            continue
        seen.add(key)
        rep = np.array(cleaned, dtype=float)
        mult = len(_expand_box_orbit(rep))
        orbits.append((rep, mult))
    return orbits


def build_triangle_boundary_orbits(degree, facet_kind):
    """Return fixed boundary orbits [(bary_3d, mult), ...] on the reference triangle."""
    p = (degree + 1) // 2
    if facet_kind == "sbp-lgl":
        m_f = p + 2
        x1d, _ = gauss_lobatto_1d(m_f)
    elif facet_kind == "sbp-lg":
        m_f = p + 1
        x1d, _ = gauss_legendre_1d(m_f)
    elif facet_kind == "lgl":
        m_f = max(2, (degree + 3) // 2)
        x1d, _ = gauss_lobatto_1d(m_f)
    else:
        raise ValueError("unsupported triangle facet kind: %s" % facet_kind)
    orbits = []
    seen = set()
    for xv in x1d:
        t = 0.5 * (1.0 + float(xv))
        if t < 1e-14:
            t = 0.0
        elif abs(t - 1.0) < 1e-14:
            t = 1.0
        bary = tuple(sorted((t, 1.0 - t, 0.0), reverse=True))
        key = tuple(round(v, 11) for v in bary)
        if key in seen:
            continue
        seen.add(key)
        rep = np.array(bary, dtype=float)
        mult = len(_expand_simplex_orbit(rep))
        orbits.append((rep, mult))
    return orbits


def build_tetra_boundary_orbits_from_face(face_bary):
    """Lift a 2D S3-symmetric triangle rule (barycentric rows) onto the 4 tetrahedron faces."""
    orbits = []
    seen = set()
    for row in face_bary:
        b = [0.0 if abs(v) < 1e-14 else float(v) for v in row]
        b4 = tuple(sorted(b + [0.0], reverse=True))
        key = tuple(round(v, 11) for v in b4)
        if key in seen:
            continue
        seen.add(key)
        rep = np.array(b4, dtype=float)
        mult = len(_expand_simplex_orbit(rep))
        orbits.append((rep, mult))
    return orbits


# ---------------------------------------------------------------- nonlinear LM solver

class CollocatedProblem:
    """Fixed-boundary + free-interior full-symmetry cubature moment system."""

    def __init__(self, domain, degree, fixed_orbits, free_kinds):
        self.domain = domain
        self.dim = DOMAIN_DIM[domain]
        self.is_box = domain in ("square", "cube")
        self.degree = degree
        self.fixed_orbits = fixed_orbits
        self.free_kinds = list(free_kinds)
        if self.is_box:
            self.basis = BoxInvariantBasis(self.dim, degree)
            meta = BOX_ORBIT_META[self.dim]
        else:
            self.basis = SimplexInvariantBasis(self.dim, degree)
            meta = SIMPLEX_ORBIT_META[self.dim]
        self.m = self.basis.m
        self.n_fixed = len(fixed_orbits)
        self.n_free = len(self.free_kinds)
        self.n_orbits = self.n_fixed + self.n_free
        self.fixed_mults = np.array([mult for _, mult in fixed_orbits], dtype=float)
        self.free_mults = np.array([meta[k][0] for k in self.free_kinds], dtype=float)
        self.all_mults = np.concatenate([self.fixed_mults, self.free_mults])
        self.total_nodes = int(np.sum(self.all_mults))
        self.coord_slices = []
        offset = self.n_orbits
        for k in self.free_kinds:
            n_p = meta[k][1]
            self.coord_slices.append(slice(offset, offset + n_p))
            offset += n_p
        self.n_params = offset
        ncoords = self.dim if self.is_box else self.dim + 1
        maps = (_BOX_PARAM_MAP if self.is_box else _SIMPLEX_PARAM_MAP)[self.dim]
        self.free_coordinates = np.array([maps[k] for k in self.free_kinds], dtype=np.int64).reshape(-1, ncoords)
        self.free_modes = np.array([0 if self.is_box else 2 if k == "sym6" else 1
                                    for k in self.free_kinds], dtype=np.int64)
        self.free_starts = np.array([sl.start for sl in self.coord_slices], dtype=np.int64)
        self.free_sizes = np.array([sl.stop - sl.start for sl in self.coord_slices], dtype=np.int64)
        # Precompute invariant basis values at the fixed boundary representatives.
        if self.n_fixed > 0:
            fixed_reps = np.array([rep for rep, _ in fixed_orbits], dtype=float)
            self.fixed_vals = self.basis.eval_values(fixed_reps)
        else:
            self.fixed_vals = np.zeros((self.m, 0))

    def _representatives(self, theta, start=0, stop=None, grad=True):
        """Map a block of free orbits; large-degree solvers can keep a bounded chunk."""
        stop = self.n_free if stop is None else stop
        count = stop - start
        ncoords = self.dim if self.is_box else self.dim + 1
        reps = np.empty((count, ncoords))
        packed = np.zeros((count, ncoords, 3)) if grad else None
        if _map_orbits_fast is not None and theta.dtype == np.float64 and count >= 4:
            _map_orbits_fast(theta, self.free_starts[start:stop], self.free_sizes[start:stop],
                             self.free_coordinates[start:stop], self.free_modes[start:stop], reps, packed)
        else:
            for i, index in enumerate(range(start, stop)):
                kind, sl = self.free_kinds[index], self.coord_slices[index]
                if self.is_box:
                    rep, _, j_rep = _box_orbit_rep_and_jac(self.dim, kind, theta[sl])
                else:
                    rep, _, j_rep = _simplex_orbit_rep_and_jac(self.dim, kind, theta[sl])
                reps[i] = rep
                if grad:
                    packed[i, :, :self.free_sizes[index]] = j_rep
        return reps, packed

    def _unpack_packed(self, theta, grad=True):
        """Return weights, representative array and optionally packed parameter derivatives."""
        v = theta[:self.n_orbits]
        reps, packed = self._representatives(theta, grad=grad)
        return v * v, reps, packed

    def unpack(self, theta):
        """Map unconstrained vector theta -> (weights_per_orbit, free_reps, free_jacs)."""
        weights, reps, packed = self._unpack_packed(theta)
        return weights, list(reps), [packed[i, :, :size] for i, size in enumerate(self.free_sizes)]

    def residual_and_jacobian(self, theta):
        """Return moment residual vector r (M,) and exact Jacobian J (M, n_params)."""
        v = theta[:self.n_orbits]
        weights, reps, packed = self._unpack_packed(theta)
        if self.n_free > 0:
            free_vals, free_grads = self.basis.eval_and_grad(reps)
            all_vals = np.hstack([self.fixed_vals, free_vals])
        else:
            free_grads = np.zeros((self.m, 0, self.dim if self.is_box else self.dim + 1))
            all_vals = self.fixed_vals
        r = all_vals @ (self.all_mults * weights) - self.basis.exact
        jac = np.zeros((self.m, self.n_params))
        if (_assemble_fast is not None and theta.dtype == np.float64 and self.m * self.n_params >= 256):
            _assemble_fast(all_vals, free_grads, packed, v, weights, self.all_mults, self.free_starts,
                           self.free_sizes, self.n_fixed, jac)
        else:
            jac[:, :self.n_orbits] = all_vals * (2.0 * self.all_mults * v)[None, :]
            for idx, sl in enumerate(self.coord_slices):
                if sl.start == sl.stop:
                    continue
                scale = self.free_mults[idx] * weights[self.n_fixed + idx]
                jac[:, sl] = scale * (free_grads[:, idx, :] @ packed[idx, :, :self.free_sizes[idx]])
        return r, jac

    def residual_only(self, theta):
        """Return moment residual vector r (M,), avoiding derivatives at rejected trial steps."""
        weights, reps, _ = self._unpack_packed(theta, grad=False)
        if self.n_free > 0:
            all_vals = np.hstack([self.fixed_vals, self.basis.eval_values(reps)])
        else:
            all_vals = self.fixed_vals
        return all_vals @ (self.all_mults * weights) - self.basis.exact

    def expand_rule(self, theta):
        """Expand theta into full Cartesian nodes (N, dim) and weights (N,)."""
        weights, reps, _ = self.unpack(theta)
        all_reps = [rep for rep, _ in self.fixed_orbits] + reps
        node_rows = []
        weight_rows = []
        for rep, w in zip(all_reps, weights):
            if self.is_box:
                pts = _expand_box_orbit(rep)
                for row in pts:
                    node_rows.append(_clean_box_row(row))
                    weight_rows.append(float(w))
            else:
                bary_pts = _expand_simplex_orbit(rep)
                for brow in bary_pts:
                    node_rows.append(_clean_simplex_row(brow[1:]))
                    weight_rows.append(float(w))
        return np.array(node_rows, dtype=float), np.array(weight_rows, dtype=float)

    def nnls_init_weights(self, theta):
        """Replace weight parameters in theta with NNLS weights for the current interior positions."""
        _, reps, _ = self._unpack_packed(theta, grad=False)
        if self.n_free > 0:
            all_vals = np.hstack([self.fixed_vals, self.basis.eval_values(reps)])
        else:
            all_vals = self.fixed_vals
        mat = all_vals * self.all_mults[None, :]
        w_nnls, _ = nnls(mat, self.basis.exact)
        avg_w = DOMAIN_VOL[self.domain] / self.total_nodes
        w_init = np.maximum(w_nnls, 0.05 * avg_w)
        out = theta.copy()
        out[:self.n_orbits] = np.sqrt(w_init)
        return out


def _lm_solve(prob, theta0, max_iter=250, tol=1e-14, deadline=None):
    """Marquardt-scaled Levenberg-Marquardt solver with SVD fallback."""
    theta = theta0.copy()
    r, jac = prob.residual_and_jacobian(theta)
    cost = 0.5 * float(r @ r)
    lam = 1e-3
    for it in range(max_iter):
        if deadline is not None and time.monotonic() >= deadline:
            break
        if float(np.max(np.abs(r))) < tol:
            break
        if os.environ.get("SBP_VERBOSE") and it % 10 == 0:
            print("  lm iteration %d residual %.3e" % (it, float(np.max(np.abs(r)))), flush=True)
        col_norms = np.linalg.norm(jac, axis=0)
        scale = np.where(col_norms > 1e-12, col_norms, 1.0)
        js = jac / scale[None, :]
        jtj = js.T @ js
        g = js.T @ r
        accepted = False
        for _ in range(12):
            if deadline is not None and time.monotonic() >= deadline:
                break
            diag = np.maximum(np.diag(jtj), 1e-10)
            lhs = jtj + lam * np.diag(diag)
            try:
                step_s = -np.linalg.solve(lhs, g)
            except np.linalg.LinAlgError:
                step_s, _, _, _ = np.linalg.lstsq(lhs, -g, rcond=None)
            step = step_s / scale
            cand = theta + step
            r_cand = prob.residual_only(cand)
            cost_cand = 0.5 * float(r_cand @ r_cand)
            if cost_cand < cost:
                theta = cand
                r, jac = prob.residual_and_jacobian(theta)
                cost = cost_cand
                lam = max(lam * 0.3, 1e-14)
                accepted = True
                break
            lam = min(lam * 5.0, 1e12)
        if not accepted:
            break
    # Final minimum-norm Gauss-Newton polish steps for full 64-bit accuracy.
    for _ in range(10):
        if deadline is not None and time.monotonic() >= deadline:
            break
        r, jac = prob.residual_and_jacobian(theta)
        if float(np.max(np.abs(r))) < 1e-15:
            break
        step, _, _, _ = np.linalg.lstsq(jac, -r, rcond=1e-14)
        cand = theta + step
        r_cand = prob.residual_only(cand)
        if float(r_cand @ r_cand) < float(r @ r):
            theta = cand
        else:
            break
    return theta, float(np.max(np.abs(prob.residual_only(theta))))


def _vp_fit(prob, theta, jac=True):
    """Weights by linear least squares at fixed positions (variable projection, Kaufman Jacobian)."""
    _, reps, packed = prob._unpack_packed(theta, grad=jac)
    if jac:
        free_vals, free_grads = prob.basis.eval_and_grad(reps)
    else:
        free_vals = prob.basis.eval_values(reps)
    design = np.hstack([prob.fixed_vals, free_vals]) * prob.all_mults[None, :]
    q, r_fac, piv = scipy_qr(design, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r_fac))
    k = int(np.sum(diag > 1e-12 * diag[0]))
    qk, rk = q[:, :k], r_fac[:k, :k]
    w = np.zeros(design.shape[1])
    w[piv[:k]] = solve_triangular(rk, qk.T @ prob.basis.exact)
    res = design @ w - prob.basis.exact
    if not jac:
        return res, w
    jc = np.zeros((design.shape[0], prob.n_params - prob.n_orbits))
    for i, sl in enumerate(prob.coord_slices):
        jc[:, sl.start - prob.n_orbits:sl.stop - prob.n_orbits] = (
            prob.free_mults[i] * w[prob.n_fixed + i] * (free_grads[:, i, :] @ packed[i, :, :prob.free_sizes[i]]))
    jp = jc - qk @ (qk.T @ jc)
    dw = np.zeros((design.shape[1], jc.shape[1]))
    dw[piv[:k]] = -solve_triangular(rk, qk.T @ jc)
    return res, w, jp, dw


def _vp_solve(prob, theta0, max_iter=300, w_floor=0.0, deadline=None):
    """Levenberg-Marquardt on the interior coordinates only; the weights follow as the linear
    least-squares solution, negative weights are pushed back by a penalty. Returns theta with
    the weights set to sqrt(w) (for the usual _lm_solve polish) and the moment residual."""
    n0 = prob.n_orbits

    def full(x, jac):
        th = theta0.copy()
        th[n0:] = x
        out = _vp_fit(prob, th, jac)
        w = out[1]
        ref = abs(float(np.sum(prob.all_mults * w))) / prob.total_nodes + 1e-300
        neg = np.minimum(w / ref - w_floor, 0.0)
        r = np.concatenate([out[0], neg])
        if not jac:
            return r
        return r, np.vstack([out[2], (neg != 0)[:, None] / ref * out[3]]), w

    x = theta0[n0:].copy()
    r, j, w = full(x, True)
    cost, lam = 0.5 * float(r @ r), 1e-3
    for _ in range(max_iter):
        if deadline is not None and time.monotonic() >= deadline:
            break
        if float(np.max(np.abs(r[:prob.m]))) < 1e-14 and not np.any(r[prob.m:]):
            break
        g, h = j.T @ r, j.T @ j
        accepted = False
        for _ in range(12):
            if deadline is not None and time.monotonic() >= deadline:
                break
            try:
                step = -np.linalg.solve(h + lam * np.diag(np.maximum(np.diag(h), 1e-10)), g)
            except np.linalg.LinAlgError:
                lam *= 5.0
                continue
            rc = full(x + step, False)
            cc = 0.5 * float(rc @ rc)
            if cc < cost:
                x = x + step
                r, j, w = full(x, True)
                cost, lam, accepted = cc, max(lam * 0.3, 1e-14), True
                break
            lam = min(lam * 5.0, 1e12)
        if not accepted:
            break
    th = theta0.copy()
    th[n0:] = x
    th[:n0] = np.sqrt(np.maximum(w, 1e-12))
    return th, float(np.max(np.abs(r[:prob.m])))


TARGETED_START = False
ELIMINATE = False
START_SIZE = None
MAX_POINTS = None  # optional hard publication cap from a proven better higher-degree rule
BIG_START = False
# cube: fraction of the tensor-product node count of the theta-space BCC lattice start (0 = off, --lattice-start)
LATTICE_START = 0.0
BIG_START_2D = False
FAST_ELIMINATE = False
BIG_START_2D_FACTOR = 1.6
COMPACT_START = False
COMPACT_SECONDS = 110.0

# orbit-kind counts (axis-like, diag3, diag2, plane0, plane2, gen) of the large interior starts of --big-start
BIG_START_SHAPES = [(2, 2, 2, 3, 3, 3), (1, 2, 2, 2, 2, 2), (2, 3, 3, 4, 4, 4), (1, 1, 2, 2, 2, 3), (2, 2, 3, 3, 3, 4)]
# larger starts, only tried when the shapes above fail (high degrees)
BIG_START_FALLBACK = [(2, 3, 3, 4, 5, 6), (3, 4, 4, 6, 6, 8), (4, 5, 5, 8, 8, 10)]


def _logit(x):
    x = min(max(float(x), 1e-9), 1.0 - 1e-9)
    return math.log(x / (1.0 - x))


def _embed_points(is_box, pts):
    """Embed points so that Euclidean distance is the distance in angle coordinates."""
    pts = np.asarray(pts, dtype=float)
    if is_box:
        return np.arccos(np.clip(pts, -1.0, 1.0))
    return np.sqrt(np.clip(pts, 0.0, None))


def _candidate_reps(is_box, kind):
    """Deterministic candidate representatives (box: [0,1]^2 coordinates; simplex: barycentric)."""
    if is_box:
        g = 60
        x = np.cos(0.5 * math.pi * (np.arange(g) + 0.5) / g)
        if kind == "axis":
            return [np.array([a, 0.0]) for a in x]
        if kind == "diag":
            return [np.array([a, a]) for a in x]
        return [np.array([x[i], x[j]]) for i in range(g) for j in range(i + 1, g)]
    if kind == "sym3":
        g = 200
        return [np.array([a, a, 1.0 - 2.0 * a]) for a in 0.5 * (np.arange(g) + 0.5) / g
                if abs(a - 1.0 / 3.0) > 1e-3]
    g = 90
    out = []
    for i in range(1, g):
        for j in range(1, g - i):
            k = g - i - j
            if i > j > k:
                out.append(np.array([i, j, k], dtype=float) / g)
    return out


def _targeted_theta(prob):
    """Deterministic start: farthest-point filling in angle coordinates (2D domains only).

    Each free orbit takes the candidate whose images keep the largest distance to all
    fixed boundary nodes and to the orbits already placed (uniform angle-space spacing).
    """
    if prob.dim != 2:
        return _targeted_theta_sampled(prob)
    is_box = prob.is_box
    expand = _expand_box_orbit if is_box else _expand_simplex_orbit
    placed = [_embed_points(is_box, expand(rep)) for rep, _ in prob.fixed_orbits]
    theta = np.zeros(prob.n_params)
    order = sorted(range(prob.n_free), key=lambda i: (prob.free_kinds[i] != "center",
                                                     prob.free_kinds[i] not in ("axis", "diag", "sym3")))
    for idx in order:
        kind = prob.free_kinds[idx]
        sl = prob.coord_slices[idx]
        if kind == "center":
            continue
        cands = _candidate_reps(is_box, kind)
        existing = np.vstack(placed) if placed else np.zeros((0, 3 if not is_box else 2))
        best, best_score = None, -1.0
        for c in cands:
            img = _embed_points(is_box, expand(c))
            score = np.inf
            if len(img) > 1:
                dm = np.linalg.norm(img[:, None] - img[None, :], axis=2)
                score = float(np.min(dm[np.triu_indices(len(img), 1)]))
            if len(existing):
                score = min(score, float(np.min(np.linalg.norm(img[:, None] - existing[None, :], axis=2))))
            if score > best_score + 1e-12:
                best, best_score = c, score
        placed.append(_embed_points(is_box, expand(best)))
        if is_box:
            theta[sl] = [_logit(v) for v in best[: sl.stop - sl.start]]
        elif kind == "sym3":
            theta[sl] = [math.log((1.0 - 2.0 * best[0]) / best[0])]
        else:
            theta[sl] = [math.log(best[1] / best[0]), math.log(best[2] / best[0])]
    theta[:prob.n_orbits] = 1.0
    return prob.nnls_init_weights(theta)


def _targeted_theta_sampled(prob, n_cand=600):
    """Farthest-point start for 3D domains: candidates are a fixed deterministic sample of the orbit parameters.

    The candidate with the largest minimal distance (angle coordinates) to the fixed boundary nodes and to
    the orbits placed before is taken; the sample uses a fixed generator, so the start is deterministic.
    """
    is_box = prob.is_box
    rng = np.random.default_rng(12345)
    placed = []
    for rep, _ in prob.fixed_orbits:
        pts = _expand_box_orbit(rep) if is_box else _expand_simplex_orbit(rep)
        placed.append(_embed_points(is_box, pts))
    theta = np.zeros(prob.n_params)
    low = ("axis", "diag3", "diag2", "sym4", "sym6")
    order = sorted(range(prob.n_free), key=lambda i: (prob.free_kinds[i] != "center",
                                                     prob.free_kinds[i] not in low,
                                                     prob.free_kinds[i] in ("gen", "gen24")))
    for idx in order:
        kind = prob.free_kinds[idx]
        sl = prob.coord_slices[idx]
        n_p = sl.stop - sl.start
        if kind == "center":
            continue
        existing = np.vstack(placed) if placed else np.zeros((0, 3))
        best, best_score, best_img = None, -1.0, None
        for _ in range(n_cand):
            q = rng.normal(0.0, 1.3, size=n_p)
            if is_box:
                rep, _m, _j = _box_orbit_rep_and_jac(3, kind, q)
                img = _embed_points(True, _expand_box_orbit(rep))
            else:
                rep, _m, _j = _simplex_orbit_rep_and_jac(3, kind, q)
                img = _embed_points(False, _expand_simplex_orbit(rep))
            score = np.inf
            if len(img) > 1:
                dm = np.linalg.norm(img[:, None] - img[None, :], axis=2)
                score = float(np.min(dm[np.triu_indices(len(img), 1)]))
            if len(existing):
                score = min(score, float(np.min(np.linalg.norm(img[:, None] - existing[None, :], axis=2))))
            if score > best_score + 1e-12:
                best, best_score, best_img = q, score, img
        placed.append(best_img)
        theta[sl] = best
    theta[:prob.n_orbits] = 1.0
    return prob.nnls_init_weights(theta)


def _random_theta(prob, rng):
    """Draw a deterministic seeded initial parameter vector for prob."""
    theta = np.zeros(prob.n_params)
    avg_w = DOMAIN_VOL[prob.domain] / prob.total_nodes
    theta[:prob.n_orbits] = np.sqrt(avg_w * rng.uniform(0.5, 1.5, size=prob.n_orbits))
    for sl in prob.coord_slices:
        n_p = sl.stop - sl.start
        if n_p > 0:
            theta[sl] = rng.normal(0.0, 1.1, size=n_p)
    return prob.nnls_init_weights(theta)


def _enumerate_interior_structures(domain, m_eqs, rank_fixed, max_extra_nodes):
    """Enumerate interior orbit-kind lists sorted by (total interior nodes, orbit count)."""
    is_box = domain in ("square", "cube")
    dim = DOMAIN_DIM[domain]
    meta = BOX_ORBIT_META[dim] if is_box else SIMPLEX_ORBIT_META[dim]
    kinds = list(meta.keys())
    need_params = max(0, m_eqs - rank_fixed)
    results = []

    def backtrack(idx, cur_kinds, cur_nodes, cur_params, node_cap):
        if idx == len(kinds):
            if cur_params >= need_params:
                results.append((cur_nodes, len(cur_kinds), tuple(cur_kinds)))
            return
        kind = kinds[idx]
        mult, n_p = meta[kind]
        param_gain = 1 + n_p
        max_cnt = 1 if kind == "center" else (node_cap - cur_nodes) // mult
        for cnt in range(max_cnt + 1):
            new_nodes = cur_nodes + cnt * mult
            if new_nodes > node_cap:
                break
            backtrack(
                idx + 1,
                cur_kinds + [kind] * cnt,
                new_nodes,
                cur_params + cnt * param_gain,
                node_cap,
            )

    min_ratio = min(meta[k][0] / (1 + meta[k][1]) for k in kinds if k != "center")
    base_cap = int(math.ceil(max(1, need_params) * min_ratio)) + max_extra_nodes
    backtrack(0, [], 0, 0, base_cap)
    results.sort(key=lambda item: (item[0], item[1], item[2]))
    return [list(item[2]) for item in results]


def _has_full_generic_rank(prob, rng):
    """Check whether the moment Jacobian has full row rank at a generic interior point."""
    if prob.n_params < prob.m:
        return False
    theta = np.zeros(prob.n_params)
    theta[:prob.n_orbits] = rng.uniform(0.5, 1.5, size=prob.n_orbits)
    for sl in prob.coord_slices:
        n_p = sl.stop - sl.start
        if n_p > 0:
            theta[sl] = rng.normal(0.0, 0.8, size=n_p)
    _, jac = prob.residual_and_jacobian(theta)
    svals = np.linalg.svd(jac, compute_uv=False)
    if len(svals) < prob.m:
        return False
    return float(svals[prob.m - 1]) > 1e-10 * max(1.0, float(svals[0]))


def _validate_candidate(domain, degree, nodes, weights, expected_n):
    """Check monomial residual, positivity, boundary presence, and node separation."""
    if len(weights) != expected_n:
        return False, float("inf")
    if float(np.min(weights)) < MIN_WEIGHT:
        return False, float("inf")
    marg = boundary_margin(domain, nodes)
    if marg < -1e-12 or marg > 1e-12:
        return False, float("inf")
    if min_pair_distance(nodes) < MIN_PAIR_DIST:
        return False, float("inf")
    res = monomial_residual(domain, degree, nodes, weights)
    if res > RES_ACCEPT:
        return False, res
    return True, res


def _eliminate_batches(domain, degree, fixed_orbits, prob, theta, deadline=None):
    """Drop the k interior orbits with the smallest total weight at once (k halves on failure)."""
    k = max(2, prob.n_free // 8)
    while k >= 2 and prob.n_free > k + 1:
        if deadline is not None and time.monotonic() >= deadline:
            break
        wts = theta[:prob.n_orbits] ** 2
        free_w = wts[prob.n_fixed:] * prob.free_mults
        drop = set(i for i in np.argsort(free_w) if prob.free_kinds[i] != "center")
        drop = set(list(sorted(drop, key=lambda i: free_w[i]))[:k])
        kinds = [kd for j, kd in enumerate(prob.free_kinds) if j not in drop]
        new = CollocatedProblem(domain, degree, fixed_orbits, kinds)
        ok = False
        if new.n_params >= new.m:
            keep = [j for j in range(prob.n_free) if j not in drop]
            parts = [np.concatenate([theta[:prob.n_fixed], theta[prob.n_fixed:prob.n_orbits][keep]])]
            for j in keep:
                parts.append(theta[prob.coord_slices[j]])
            theta0 = new.nnls_init_weights(np.concatenate(parts))
            th, res = _lm_solve(new, theta0, deadline=deadline)
            if res <= 1e-12:
                nodes, weights = new.expand_rule(th)
                ok, _ = _validate_candidate(domain, degree, nodes, weights, new.total_nodes)
        if ok:
            prob, theta = new, th
        else:
            k //= 2
    return prob, theta


def _eliminate_orbits(domain, degree, fixed_orbits, prob, theta, max_candidates=8, single_attempt=False, deadline=None):
    """Warm-start node removal: drop one interior orbit, re-solve, repeat while it converges."""
    if FAST_ELIMINATE and not single_attempt:
        prob, theta = _eliminate_batches(domain, degree, fixed_orbits, prob, theta, deadline=deadline)
    while prob.n_free > 1:
        if deadline is not None and time.monotonic() >= deadline:
            break
        wts = theta[:prob.n_orbits] ** 2
        free_w = wts[prob.n_fixed:] * prob.free_mults
        order = [i for i in np.argsort(free_w) if prob.free_kinds[i] != "center"] + \
                [i for i in np.argsort(free_w) if prob.free_kinds[i] == "center"]
        done = False
        for i in order[:max_candidates]:
            if deadline is not None and time.monotonic() >= deadline:
                break
            kinds = [k for j, k in enumerate(prob.free_kinds) if j != i]
            new = CollocatedProblem(domain, degree, fixed_orbits, kinds)
            if new.n_params < new.m:
                continue
            w_old = theta[:prob.n_orbits]
            w_new = np.delete(w_old, prob.n_fixed + i)
            parts = [w_new]
            for j, sl in enumerate(prob.coord_slices):
                if j != i:
                    parts.append(theta[sl])
            theta0 = new.nnls_init_weights(np.concatenate(parts))
            th, res = _lm_solve(new, theta0, max_iter=40 if single_attempt else 250, deadline=deadline)
            if res > 1e-12:
                continue
            nodes, weights = new.expand_rule(th)
            ok, mono = _validate_candidate(domain, degree, nodes, weights, new.total_nodes)
            if ok:
                prob, theta, done = new, th, True
                break
        if single_attempt or not done:
            break
    nodes, weights = prob.expand_rule(theta)
    ok, mono = _validate_candidate(domain, degree, nodes, weights, prob.total_nodes)
    return {"nodes": nodes, "weights": weights, "residual": mono, "free_kinds": prob.free_kinds}


# tetrahedron: orbit counts (sym4, sym6, sym12, gen24) of the large interior starts
BIG_START_SHAPES_TETRA = [(1, 1, 2, 2), (1, 1, 3, 3), (2, 2, 3, 4), (2, 2, 4, 6), (3, 3, 6, 8)]
# larger starts, only tried when the shapes above give no rule (high degrees)
BIG_START_FALLBACK_TETRA = [(4, 4, 8, 12), (5, 5, 10, 14)]


def _lattice_start_cube(degree, fixed_orbits, frac):
    """Cube start from a BCC lattice in angle coordinates theta = arccos(x).

    The lattice points (i + 1/2) pi/m and i pi/m (all three coordinates of the same kind) lie in the open cube; m is the
    smallest integer for which the interior has at least frac * ((degree + 3) / 2)^3 - (boundary nodes) nodes. Every
    point is mapped to its orbit under the full octahedral group; the weights are NNLS weights.
    """
    tol = 1e-7
    m_t = (degree + 3) // 2
    n_bnd = sum(mu for _, mu in fixed_orbits)
    target = int(frac * m_t ** 3) - n_bnd
    mult = {"center": 1, "axis": 6, "diag3": 8, "diag2": 12, "plane0": 24, "plane2": 24, "gen": 48}

    def classify(x):
        a, b, c = x
        if a < tol:
            return "center", []
        if b < tol:
            return "axis", [a]
        if c < tol:
            return ("diag2", [a]) if abs(a - b) < tol else ("plane0", [a, b])
        if abs(a - b) < tol and abs(b - c) < tol:
            return "diag3", [a]
        if abs(a - b) < tol:
            return "plane2", [a, c]
        if abs(b - c) < tol:
            return "plane2", [b, a]
        return "gen", [a, b, c]

    for m in range(2, 200):
        a_set = (np.arange(m) + 0.5) * math.pi / m
        b_set = np.arange(1, m) * math.pi / m
        reps = {}
        for ts in (a_set, b_set):
            x = np.abs(np.cos(ts))
            for i, j, k in itertools.product(range(len(ts)), repeat=3):
                v = np.sort(np.array([x[i], x[j], x[k]]))[::-1]
                reps[tuple(np.round(v, 9))] = v
        orbits = [classify(v) for v in reps.values()]
        if sum(mult[k] for k, _ in orbits) >= target:
            break
    prob = CollocatedProblem("cube", degree, fixed_orbits, ["center"] + [k for k, _ in orbits if k != "center"])
    theta = np.zeros(prob.n_params)
    for sl, (kind, par) in zip(prob.coord_slices[1:], [o for o in orbits if o[0] != "center"]):
        theta[sl] = [_logit(v) for v in par]
    theta[:prob.n_orbits] = 1.0
    return prob, prob.nnls_init_weights(theta)


def _classify_box_rep(rep, tol=1e-8):
    """Classify a canonical sorted absolute interior box representative."""
    if len(rep) == 2:
        a, b = rep
        if a < tol:
            return "center", []
        if b < tol:
            return "axis", [a]
        if abs(a - b) < tol:
            return "diag", [a]
        return "gen", [a, b]
    a, b, c = rep
    if a < tol:
        return "center", []
    if b < tol:
        return "axis", [a]
    if c < tol:
        return ("diag2", [a]) if abs(a - b) < tol else ("plane0", [a, b])
    if abs(a - b) < tol and abs(b - c) < tol:
        return "diag3", [a]
    if abs(a - b) < tol:
        return "plane2", [a, c]
    if abs(b - c) < tol:
        return "plane2", [b, a]
    return "gen", [a, b, c]


def _box_orbit_key(rep):
    return tuple(np.round(np.sort(np.abs(rep))[::-1], 10))


def _warm_box_problem(domain, degree, fixed_orbits, source):
    """Retain proven source interior orbit coordinates; replace only the required boundary.

    If the fixed boundary matches the source, retain its weights as well. If it
    differs, refit all weights initially by NNLS. No source rule is modified.
    """
    dim = DOMAIN_DIM[domain]
    rows = np.asarray(source["nodes"], dtype=float)
    weights = np.asarray(source["weights"], dtype=float)
    groups = {}
    for i, x in enumerate(rows):
        groups.setdefault(_box_orbit_key(x), []).append(i)
    fixed_weights = {}
    kinds, params, interior_weights = [], [], []
    for key, ids in groups.items():
        if np.max(np.abs(rows[ids])) >= 1.0 - 1e-12:
            fixed_weights[key] = (float(np.mean(weights[ids])), len(ids))
            continue
        rep = np.sort(np.abs(rows[ids]), axis=1)[:, ::-1].mean(axis=0)
        kind, values = _classify_box_rep(rep)
        mult, npar = BOX_ORBIT_META[dim][kind]
        if len(ids) != mult or len(values) != npar:
            return None
        encoded = np.array([_logit(v) for v in values])
        representative, _, _ = _box_orbit_rep_and_jac(dim, kind, encoded)
        expanded = _expand_box_orbit(representative)
        if len(expanded) != mult or cKDTree(rows[ids]).query(expanded)[0].max() > 1e-8:
            # A nearly coincident or almost-boundary orbit cannot be reused as
            # an ordinary full interior orbit with this parameterization.
            return None
        kinds.append(kind)
        params.append(encoded)
        interior_weights.append(float(np.mean(weights[ids])))
    prob = CollocatedProblem(domain, degree, fixed_orbits, kinds)
    theta = np.zeros(prob.n_params)
    for sl, par in zip(prob.coord_slices, params):
        theta[sl] = par
    fw = [fixed_weights.get(_box_orbit_key(rep)) for rep, _ in fixed_orbits]
    match = (len(fixed_weights) == len(fixed_orbits) and
             all(v is not None and v[1] == mult for v, (_, mult) in zip(fw, fixed_orbits)))
    if match:
        theta[:prob.n_orbits] = np.sqrt([v[0] for v in fw] + interior_weights)
    else:
        theta[:prob.n_orbits] = 1.0
        theta = prob.nnls_init_weights(theta)
    return prob, theta



def _warm_triangle_problem(degree, fixed_orbits, source):
    """Reuse exact weighted full-S3 orbit structure, changing only fixed edges."""
    xy = np.asarray(source["nodes"], dtype=float)
    bary = np.column_stack((1.0 - xy.sum(axis=1), xy))
    weights = np.asarray(source["weights"], dtype=float)
    key_of = lambda rep: tuple(np.round(np.sort(rep)[::-1], 10))
    groups = {}
    for i, row in enumerate(bary):
        groups.setdefault(key_of(row), []).append(i)
    fixed_weights, kinds, params, interior_weights = {}, [], [], []
    for key, ids in groups.items():
        if np.min(bary[ids]) <= 1e-12:
            fixed_weights[key] = (float(np.mean(weights[ids])), len(ids))
            continue
        a, b, c = np.sort(bary[ids], axis=1)[:, ::-1].mean(axis=0)
        if max(abs(a-b), abs(b-c)) < 1e-9:
            kind, par = "center", []
        elif abs(a-b) < 1e-9:
            kind, par = "sym3", [math.log(c / ((a+b)/2))]
        elif abs(b-c) < 1e-9:
            kind, par = "sym3", [math.log(a / ((b+c)/2))]
        else:
            kind, par = "gen6", [math.log(b/a), math.log(c/a)]
        mult, npar = SIMPLEX_ORBIT_META[2][kind]
        if len(ids) != mult or len(par) != npar:
            return None
        rep, _, _ = _simplex_orbit_rep_and_jac(2, kind, par)
        expanded = _expand_simplex_orbit(rep)
        if len(expanded) != mult or cKDTree(bary[ids]).query(expanded)[0].max() > 1e-8:
            return None
        kinds.append(kind)
        params.append(par)
        interior_weights.append(float(np.mean(weights[ids])))
    prob = CollocatedProblem("triangle", degree, fixed_orbits, kinds)
    theta = np.zeros(prob.n_params)
    for sl, par in zip(prob.coord_slices, params):
        theta[sl] = par
    fw = [fixed_weights.get(key_of(rep)) for rep, _ in fixed_orbits]
    match = (len(fixed_weights) == len(fixed_orbits) and
             all(v is not None and v[1] == mult for v, (_, mult) in zip(fw, fixed_orbits)))
    if match:
        theta[:prob.n_orbits] = np.sqrt([v[0] for v in fw] + interior_weights)
    else:
        theta[:prob.n_orbits] = 1.0
        theta = prob.nnls_init_weights(theta)
    return prob, theta



def _warm_tetra_problem(degree, fixed_orbits, source):
    """Reuse the actual weighted Td interior orbit layout of a proved rule."""
    xyz = np.asarray(source["nodes"], dtype=float)
    bary = np.column_stack((1.0 - xyz.sum(axis=1), xyz))
    weights = np.asarray(source["weights"], dtype=float)
    key_of = lambda rep: tuple(np.round(np.sort(rep)[::-1], 10))
    groups = {}
    for i, row in enumerate(bary):
        groups.setdefault(key_of(row), []).append(i)
    fixed_weights, kinds, params, interior_weights = {}, [], [], []
    for key, ids in groups.items():
        if np.min(bary[ids]) <= 1e-12:
            fixed_weights[key] = (float(np.mean(weights[ids])), len(ids))
            continue
        rep = np.sort(bary[ids],axis=1)[:,::-1].mean(axis=0)
        kind, par = _classify_tetra_orbit(rep, tol=1e-8)
        mult, npar = SIMPLEX_ORBIT_META[3][kind]
        if len(ids) != mult or len(par) != npar:
            return None
        b, _, _ = _simplex_orbit_rep_and_jac(3,kind,par)
        expanded = _expand_simplex_orbit(b)
        if len(expanded) != mult or cKDTree(bary[ids]).query(expanded)[0].max() > 1e-8:
            return None
        kinds.append(kind)
        params.append(par)
        interior_weights.append(float(np.mean(weights[ids])))
    prob = CollocatedProblem("tetra",degree,fixed_orbits,kinds)
    theta = np.zeros(prob.n_params)
    for sl, par in zip(prob.coord_slices,params):
        theta[sl] = par
    fw = [fixed_weights.get(key_of(rep)) for rep,_ in fixed_orbits]
    match = (len(fixed_weights)==len(fixed_orbits) and
             all(v is not None and v[1]==mult for v,(_,mult) in zip(fw,fixed_orbits)))
    if match:
        theta[:prob.n_orbits] = np.sqrt([v[0] for v in fw]+interior_weights)
    else:
        theta[:prob.n_orbits] = 1.0
        theta = prob.nnls_init_weights(theta)
    return prob,theta


def _stored_box_sources(domain, degree, limit):
    """Proven nearby collocated rules, nearest degree first; no tensor fallback sources."""
    files = []
    for family, tag in (("boundary_collocated_recursive", "SBR"), ("boundary_collocated", "SBP")):
        from rule_paths import domain_directory
        folder = domain_directory(ROOT / "rules", family, domain)
        for path in folder.glob("CA-%s-*-*-PI-%s.json" % (DOMAIN_SYM[domain], tag)):
            parts = path.stem.split("-")
            sd, count = int(parts[2]), int(parts[3])
            if abs(sd - degree) <= 6 and count <= limit:
                # Prefer the same or higher degree at equal distance on a
                # tetrahedron; q+1 often has exactly the required q faces.
                distance = (abs(sd-degree), sd<degree) if domain=="tetra" else (abs(sd-degree), False)
                files.append((distance, count, tag != "SBR", path))
    for _, _, _, path in sorted(files):
        if not is_proven_and_ready(path):
            continue
        rule = load_rule(path)
        if (rule.get("domain") != domain or rule.get("quality") != "PI" or
                rule.get("symmetry") != "full" or "tensor-product Gauss-Lobatto" in rule.get("method", "")):
            continue
        yield rule, path.relative_to(ROOT).as_posix()


def _compact_lattice_box(domain, degree, fixed_orbits, fraction):
    """A deterministic staggered angle lattice with a sub-tensor point budget."""
    dim = DOMAIN_DIM[domain]
    tensor_count = ((degree + 3) // 2) ** dim
    target = max(1, int(fraction * tensor_count) - sum(mult for _, mult in fixed_orbits))
    for m in range(2, 2 * degree + 4):
        reps = {}
        for ts in ((np.arange(m) + .5) * math.pi / m, np.arange(1, m) * math.pi / m):
            coord = np.unique(np.round(np.abs(np.cos(ts)), 12))
            for values in itertools.combinations_with_replacement(coord, dim):
                rep = np.asarray(values[::-1])
                reps[_box_orbit_key(rep)] = rep
        orbits = [_classify_box_rep(rep) for rep in reps.values()]
        if sum(BOX_ORBIT_META[dim][k][0] for k, _ in orbits) >= target:
            break
    else:
        return None
    prob = CollocatedProblem(domain, degree, fixed_orbits, [kind for kind, _ in orbits])
    if prob.total_nodes >= tensor_count or prob.n_params < prob.m:
        return None
    theta = np.zeros(prob.n_params)
    for sl, (_, par) in zip(prob.coord_slices, orbits):
        theta[sl] = [_logit(v) for v in par]
    theta[:prob.n_orbits] = 1.0
    return prob, prob.nnls_init_weights(theta)



def _triangle_mirror_replacements(prob, theta, deadline):
    """Use extra mirror orbit parameters to reduce nodes even at square rank.

    A generic six-point orbit carries three parameters. Two three-point
    mirror orbits carry four at the same node count, so replacing the
    former permits removing a one-point centroid without reducing the
    available parameter count. Two generic orbits can also become three
    mirror orbits, saving three nodes with the same six parameters.
    Rank nearest-to-mirror generic orbits first.
    """
    _, reps, _ = prob.unpack(theta)
    candidates = []
    for i, (kind, rep) in enumerate(zip(prob.free_kinds, reps)):
        if kind != "gen6":
            continue
        a,b,c = np.sort(rep)
        if b-a < c-b:
            pair, gap = (a+b)/2, b-a
        else:
            pair, gap = (b+c)/2, c-b
        candidates.append((gap, i, pair))
    w = theta[:prob.n_orbits] ** 2

    def attempt(drop, values):
        if time.monotonic() >= deadline:
            return None
        keep = [j for j in range(prob.n_free) if j not in drop]
        kinds = [prob.free_kinds[j] for j in keep] + ["sym3"]*len(values)
        new = CollocatedProblem("triangle", prob.degree, prob.fixed_orbits, kinds)
        if new.n_params < new.m:
            return None
        total = sum(prob.free_mults[j]*w[prob.n_fixed+j] for j in drop)
        encoded = [math.log((1-2*v)/v) for v in values]
        guess = np.r_[theta[:prob.n_fixed], theta[prob.n_fixed+np.array(keep,dtype=int)],
                      np.full(len(values),np.sqrt(total/(3*len(values)))),
                      *[theta[prob.coord_slices[j]] for j in keep], encoded]
        local_deadline = min(deadline,time.monotonic()+max(2.,(deadline-time.monotonic())*.25))
        start = new.nnls_init_weights(guess)
        th, res = _lm_solve(new,start,max_iter=150,deadline=local_deadline)
        if res <= 1e-12:
            x,w_new = new.expand_rule(th)
            ok, _ = _validate_candidate("triangle",prob.degree,x,w_new,new.total_nodes)
            if ok:
                return new,th
        return None

    # First try the larger 12 -> 9 move on nearby candidate mirror lines.
    pairs = sorted(itertools.combinations(candidates,2),
                   key=lambda ab: ab[0][0]+ab[1][0]+abs(ab[0][2]-ab[1][2]))
    for (g1,i,a),(g2,j,b) in pairs[:8]:
        if time.monotonic() >= deadline:
            return None
        a,b=sorted((a,b))
        mid=(a+b)/2
        delta=max(.002,(b-a)/2,(g1+g2)/4)
        hit=attempt((i,j),(max(1e-5,mid-delta),mid,min(.49999,mid+delta)))
        if hit is not None:
            return hit
    if "center" in prob.free_kinds:
        center = prob.free_kinds.index("center")
        for gap,i,pair in sorted(candidates)[:8]:
            if time.monotonic() >= deadline:
                return None
            for factor in (.75,1.5):
                delta = max(.001, factor*gap/2)
                hit=attempt((center,i),(max(1e-5,pair-delta),min(.49999,pair+delta)))
                if hit is not None:
                    return hit
    return None


def _solve_compact_box(domain, degree, fixed_orbits, save_fit=None):
    """Try plausible compact warm/lattice layouts rather than axis-only enumeration.

    A valid compact incumbent is checkpointed before bounded interior removal.
    A failed or oversized start never becomes a candidate, and the Lobatto
    tensor formula is never used in this search path.
    """
    deadline = time.monotonic() + COMPACT_SECONDS
    dim = DOMAIN_DIM[domain]
    tensor_count = ((degree + 3) // 2) ** dim
    if sum(mu for _, mu in fixed_orbits) >= tensor_count:
        return None

    def starts():
        for source, path in itertools.islice(_stored_box_sources(domain, degree, tensor_count - 1), 4):
            if time.monotonic() >= deadline:
                return
            warm = (_warm_triangle_problem(degree, fixed_orbits, source) if domain == "triangle"
                    else _warm_tetra_problem(degree, fixed_orbits, source) if domain == "tetra"
                    else _warm_box_problem(domain, degree, fixed_orbits, source))
            yield warm, "stored interior from " + path
        if domain == "tetra":
            # The driver has an independently bounded lattice fallback.
            # This route specifically reuses a compact proven incumbent.
            return
        if domain == "triangle":
            for ratio in (1.0, .9, .8):
                if time.monotonic() >= deadline:
                    return
                yield _lattice_problem(degree, fixed_orbits, ratio), "triangle angular lattice %.2f" % ratio
            return
        for fraction in ((.60, .72, .82) if dim == 3 else (.65, .77, .87)):
            if time.monotonic() >= deadline:
                return
            yield _compact_lattice_box(domain, degree, fixed_orbits, fraction), "staggered angle lattice %.2f" % fraction

    def family_ok(fit):
        from atlas_symmetry import rule_symmetry_key
        x, w = fit["nodes"], fit["weights"]
        symmetry = rule_symmetry_key(dict(domain=domain, nodes=x, weights=w))
        if FAMILY_TAG == "SBR" and domain in ("cube","tetra"):
            return boundary_check.is_recursive(domain, x, w, degree, symmetry)
        if not boundary_check.is_boundary_collocated(domain, x, w, degree, symmetry):
            return False
        return FAMILY_TAG != "SBR" or boundary_check.has_corners(domain, x)

    best = None
    for start, label in starts():
        if time.monotonic() >= deadline:
            break
        if start is None:
            continue
        prob, theta0 = start
        if prob.n_params < prob.m or prob.total_nodes >= tensor_count:
            continue
        if best is not None and prob.total_nodes >= len(best["weights"]):
            continue
        print("Compact %s start: %s (%d nodes, %d unknowns / %d equations)" % (
            domain, label, prob.total_nodes, prob.n_params, prob.m), flush=True)
        theta = theta0
        res = float(np.max(np.abs(prob.residual_only(theta))))
        # Preserve time for alternate layouts and for elimination of a good start.
        trial_deadline = min(deadline, time.monotonic() + max(3.0, (deadline-time.monotonic()) * .35))
        if res > 1e-12:
            theta, res = _lm_solve(prob, theta, max_iter=160, deadline=trial_deadline)
        if res > 1e-12 and time.monotonic() < trial_deadline:
            theta, res = _vp_solve(prob, theta0, max_iter=100, w_floor=.005, deadline=trial_deadline)
            if time.monotonic() < trial_deadline:
                theta, res = _lm_solve(prob, theta, max_iter=100, deadline=trial_deadline)
        if res > 1e-12:
            continue
        nodes, weights = prob.expand_rule(theta)
        ok, mono = _validate_candidate(domain, degree, nodes, weights, prob.total_nodes)
        if not ok:
            continue
        candidate = dict(nodes=nodes, weights=weights, residual=mono, free_kinds=prob.free_kinds,
                         compact_source=label)
        if not family_ok(candidate):
            continue
        best = candidate
        if save_fit is not None:
            save_fit(best)
        if ELIMINATE and time.monotonic() < deadline:
            # Batch weak orbits before single-orbit trials; both preserve all
            # fixed face nodes and use the original numerical validator.
            reduced_prob, reduced_theta = _eliminate_batches(domain, degree, fixed_orbits, prob, theta,
                                                               deadline=deadline)
            if domain == "triangle" and time.monotonic() < deadline:
                replacement = _triangle_mirror_replacements(reduced_prob, reduced_theta, deadline)
                if replacement is not None:
                    reduced_prob, reduced_theta = replacement
            reduced = _eliminate_orbits(domain, degree, fixed_orbits, reduced_prob, reduced_theta,
                                        max_candidates=6, deadline=deadline)
            if (len(reduced["weights"]) < len(best["weights"]) and reduced["residual"] <= RES_ACCEPT
                    and family_ok(reduced)):
                reduced["compact_source"] = label
                best = reduced
                if save_fit is not None:
                    save_fit(best)
        # A compact candidate is sufficient; do not burn the full budget trying
        # unrelated larger layouts after a successful elimination campaign.
        break
    return best


def _solve_big_start(domain, degree, fixed_orbits):
    """Cube: solve with a large interior (many orbits of every kind), then remove orbits one by one.

    The deterministic targeted start is used for each shape in BIG_START_SHAPES; the smallest
    verified rule after the warm-start elimination is returned.
    """
    best = None
    if domain == "cube" and LATTICE_START > 0.0:
        prob, theta0 = _lattice_start_cube(degree, fixed_orbits, LATTICE_START)
        theta, inv_res = _lm_solve(prob, theta0, max_iter=600)
        if inv_res > 1e-12 or float(np.min(prob.expand_rule(theta)[1])) <= 0.0:
            return None
        return _eliminate_orbits(domain, degree, fixed_orbits, prob, theta, max_candidates=300)
    if domain == "tetra":
        shapes = [(("sym4", "sym6", "sym12", "gen24"), t) for t in BIG_START_SHAPES_TETRA + BIG_START_FALLBACK_TETRA]
        n_regular = len(shapes)
    else:
        names = ("axis", "diag3", "diag2", "plane0", "plane2", "gen")
        shapes = [(names, t) for t in BIG_START_SHAPES + BIG_START_FALLBACK]
        n_regular = len(BIG_START_SHAPES)
    for pos, (names, counts) in enumerate(shapes):
        if best is not None and pos >= n_regular:
            break
        kinds = ["center"]
        for name, cnt in zip(names, counts):
            kinds += [name] * cnt
        prob = CollocatedProblem(domain, degree, fixed_orbits, kinds)
        theta0 = _targeted_theta(prob)
        theta, inv_res = _lm_solve(prob, theta0)
        if inv_res > 1e-12:
            # variable projection (weights solved linearly) as second attempt
            theta, _ = _vp_solve(prob, theta0)
            theta, inv_res = _lm_solve(prob, theta)
        if inv_res > 1e-12:
            continue
        nodes, weights = prob.expand_rule(theta)
        if float(np.min(weights)) <= 0.0:
            continue  # the elimination re-validates every intermediate rule
        cand = _eliminate_orbits(domain, degree, fixed_orbits, prob, theta, max_candidates=40)
        if cand["residual"] < RES_ACCEPT and (best is None or len(cand["weights"]) < len(best["weights"])):
            best = cand
    return best


def _solve_big_start_2d(domain, degree, fixed_orbits):
    """Square/triangle: one large interior (about BIG_START_2D_FACTOR times the free unknowns) from the
    targeted start, then interior orbits are removed one by one with warm-start re-solves."""
    dummy = CollocatedProblem(domain, degree, fixed_orbits, [])
    rank_fixed = int(np.linalg.matrix_rank(dummy.fixed_vals, tol=1e-10)) if dummy.fixed_vals.shape[1] > 0 else 0
    params = int(math.ceil(BIG_START_2D_FACTOR * max(1, dummy.m - rank_fixed)))
    best = None
    # lines (axis, diag / sym3) carry about sqrt(params) / 2 orbits each, the rest are generic orbits
    for line_share in (0.5, 0.35, 0.7):
        n_line = max(1, int(round(line_share * math.sqrt(params))))
        if domain == "square":
            kinds = ["center"] + ["axis"] * n_line + ["diag"] * n_line
            n_gen = max(0, (params - 1 - 2 * 2 * n_line + 2) // 3)
            kinds += ["gen"] * n_gen
        else:
            kinds = ["center"] + ["sym3"] * n_line
            n_gen = max(0, (params - 1 - 2 * n_line + 2) // 3)
            kinds += ["gen6"] * n_gen
        prob = CollocatedProblem(domain, degree, fixed_orbits, kinds)
        theta, inv_res = _lm_solve(prob, _targeted_theta(prob))
        if inv_res > 1e-12:
            continue
        nodes, weights = prob.expand_rule(theta)
        if float(np.min(weights)) <= 0.0:
            continue
        cand = _eliminate_orbits(domain, degree, fixed_orbits, prob, theta, max_candidates=40)
        if cand["residual"] < RES_ACCEPT and (best is None or len(cand["weights"]) < len(best["weights"])):
            best = cand
    return best


# triangle: --lattice-start gives the spacing in units of pi / (degree + 2); 0.9 and 0.8 times it follow if it fails
LATTICE_SPACINGS = (1.0, 0.9, 0.8)
LATTICE_ONLY = False


def _lattice_problem(degree, fixed_orbits, spacing, weights="nnls"):
    """Triangle: regular hexagonal lattice in angle coordinates as start (full D3 symmetry).

    With s_i = sqrt(lambda_i) the triangle is the positive octant of the unit sphere. The lattice
    lives in the tangent plane at the centroid (exponential map), one lattice vector is parallel to
    an edge direction, so the lattice is invariant under the full symmetry group. Lattice points
    closer than 0.35 spacings to the boundary are dropped, the others give the interior orbits.
    """
    step = spacing * math.pi / (degree + 2)
    c = np.ones(3) / math.sqrt(3.0)
    u1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    u2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    reps, seen = [], set()
    radius = int(2.0 / step) + 2
    for i in range(-radius, radius + 1):
        for j in range(-radius, radius + 1):
            v = (i + 0.5 * j) * step * u1 + j * step * math.sqrt(3.0) / 2.0 * u2
            nv = float(np.linalg.norm(v))
            p = c if nv < 1e-12 else math.cos(nv) * c + math.sin(nv) * v / nv
            if p.min() < 0.35 * step:
                continue
            b = np.sort(p * p)[::-1]
            key = tuple(np.round(b, 8))
            if key not in seen:
                seen.add(key)
                reps.append(b)
    fixed_pts = np.vstack([_embed_points(False, _expand_simplex_orbit(rep)) for rep, _ in fixed_orbits])
    kinds, coords, reps_kept = [], [], []
    for b in reps:
        img = _embed_points(False, _expand_simplex_orbit(b))
        if float(np.min(np.linalg.norm(img[:, None] - fixed_pts[None], axis=2))) <= 0.4 * math.pi / (degree + 2):
            continue
        reps_kept.append(b)
        if abs(b[0] - b[1]) < 1e-9 and abs(b[1] - b[2]) < 1e-9:
            kinds.append("center")
        elif abs(b[0] - b[1]) < 1e-9:
            kinds.append("sym3")
            coords.append([math.log((1.0 - 2.0 * b[0]) / b[0])])
        elif abs(b[1] - b[2]) < 1e-9:
            kinds.append("sym3")
            coords.append([math.log((1.0 - 2.0 * b[1]) / b[1])])
        else:
            kinds.append("gen6")
            coords.append([math.log(b[1] / b[0]), math.log(b[2] / b[0])])
    prob = CollocatedProblem("triangle", degree, fixed_orbits, kinds)
    theta = np.zeros(prob.n_params)
    theta[:prob.n_orbits] = 1.0
    j = 0
    for i, kind in enumerate(kinds):
        if kind != "center":
            theta[prob.coord_slices[i]] = coords[j]
            j += 1
    if weights == "density":
        # weights proportional to the equilibrium density sqrt(lambda0 lambda1 lambda2), floored near the boundary
        allreps = [rep for rep, _ in fixed_orbits] + [np.array(b) for b in reps_kept]
        rho = np.array([math.sqrt(max(np.sort(r)[0], (0.5 * step) ** 2) * np.sort(r)[1] * np.sort(r)[2]) for r in allreps])
        w = 0.5 * rho / float(np.sum(prob.all_mults * rho))
        theta[:prob.n_orbits] = np.sqrt(w)
        return prob, theta
    return prob, prob.nnls_init_weights(theta)


def merge_orbit_nodes(prob, theta):
    """Expand the orbits to distinct nodes; orbits that collapsed (mirror lines, boundary) are merged with their weights added."""
    from scipy.spatial import cKDTree
    w_orb, reps, _ = prob.unpack(theta)
    allreps = [r for r, _ in prob.fixed_orbits] + list(reps)
    pts, ws = [], []
    for r, w, m in zip(allreps, w_orb, prob.all_mults):
        orbit = [_clean_simplex_row(b[1:]) for b in _expand_simplex_orbit(r)]
        for q in orbit:
            pts.append(q)
            ws.append(w * m / len(orbit))
    pts, ws = np.array(pts), np.array(ws)
    parent = list(range(len(pts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in cKDTree(pts).query_pairs(1e-9):
        parent[find(a)] = find(b)
    groups = {}
    for i in range(len(pts)):
        groups.setdefault(find(i), []).append(i)
    nodes = np.array([pts[g[0]] for g in groups.values()])
    weights = np.array([ws[g].sum() for g in groups.values()])
    return nodes, weights


def _solve_lattice_start(domain, degree, fixed_orbits):
    """Triangle: lattice start (denser lattices if it fails), then orbit removal."""
    if domain != "triangle":
        raise ValueError("--lattice-start is implemented for the triangle only")
    for ratio in LATTICE_SPACINGS:
        prob, theta0 = _lattice_problem(degree, fixed_orbits, ratio * LATTICE_START)
        theta, res = _lm_solve(prob, theta0)
        if res > 1e-12:
            theta, _ = _vp_solve(prob, theta)
            theta, res = _lm_solve(prob, theta)
        if res > 1e-12:
            continue
        nodes, weights = prob.expand_rule(theta)
        if float(np.min(weights)) <= 0.0:
            continue
        if LATTICE_ONLY:
            ok, mono = _validate_candidate(domain, degree, nodes, weights, prob.total_nodes)
            if ok:
                return {"nodes": nodes, "weights": weights, "residual": mono, "free_kinds": prob.free_kinds}
            continue
        cand = _eliminate_orbits(domain, degree, fixed_orbits, prob, theta, max_candidates=40)
        if cand["residual"] < RES_ACCEPT:
            return cand


# ---------------------------------------------------------------- greedy angle-space start (tetrahedron)

GREEDY_RATIO = None  # --greedy-start: unknowns of the start = ratio * number of invariant moment equations
_TETRA_PERMS = np.array(list(itertools.permutations(range(4))))
_GREEDY_MULT_PARAMS = {"sym4": 1, "sym6": 1, "sym12": 2, "gen24": 3}


def _greedy_sample(kind, n, rng):
    """Deterministic pool of orbit representatives, as unit vectors u = sqrt(barycentric) (angle space)."""
    if kind == "sym4":
        ph = (np.arange(n) + 0.5) / n * (math.pi / 2)
        return np.stack([np.sin(ph) / math.sqrt(3)] * 3 + [np.cos(ph)], axis=1)
    if kind == "sym6":
        ps = (np.arange(n) + 0.5) / n * (math.pi / 2)
        c, s_ = np.cos(ps) / math.sqrt(2), np.sin(ps) / math.sqrt(2)
        return np.stack([c, c, s_, s_], axis=1)
    if kind == "sym12":
        v = np.abs(rng.normal(size=(n, 3)))
        v /= np.linalg.norm(v, axis=1)[:, None]
        return np.stack([v[:, 0] / math.sqrt(2)] * 2 + [v[:, 1], v[:, 2]], axis=1)
    v = np.abs(rng.normal(size=(n, 4)))
    return v / np.linalg.norm(v, axis=1)[:, None]


def _greedy_params(kind, u):
    """Unconstrained orbit parameters (see _simplex_orbit_rep_and_jac) of the representative u."""
    b = u * u
    if kind == "sym4":
        return [math.log(b[3] / b[0])]
    if kind == "sym6":
        return [math.log(2 * b[0] / (1 - 2 * b[0]))]
    if kind == "sym12":
        return [math.log(b[2] / b[0]), math.log(b[3] / b[0])]
    return [math.log(b[1] / b[0]), math.log(b[2] / b[0]), math.log(b[3] / b[0])]


def _greedy_min_dist(images, existing):
    out = np.full(images.shape[0], np.inf)
    for j in range(0, len(existing), 256):
        out = np.minimum(out, np.linalg.norm(images[:, 0, None, :] - existing[None, j:j + 256, :], axis=2).min(axis=1))
    return out


def _greedy_start_problem(degree, fixed_orbits, ratio, n_cand=4000):
    """Deterministic farthest-point filling of the interior in angle space (sqrt of barycentric coordinates).

    Orbit after orbit, the candidate (any kind) with the largest minimal distance to the boundary nodes and
    to the orbits placed before is taken, until the unknowns reach ratio * (invariant moment equations).
    """
    m = SimplexInvariantBasis(3, degree).m
    rng = np.random.default_rng(1)
    existing = np.vstack([np.sqrt(np.clip(_expand_simplex_orbit(r), 0, None)) for r, _ in fixed_orbits])
    pools = {}
    for kind in _GREEDY_MULT_PARAMS:
        u = _greedy_sample(kind, n_cand, rng)
        im = u[:, _TETRA_PERMS]
        d = np.linalg.norm(im[:, :, None] - im[:, None, :], axis=3)
        d[d < 1e-9] = np.inf
        pools[kind] = [u, im, d.reshape(n_cand, -1).min(axis=1), _greedy_min_dist(im, existing)]
    total, chosen = len(fixed_orbits), []
    while total < ratio * m:
        best = None
        for kind, (u, im, self_min, d_ex) in pools.items():
            score = np.minimum(self_min, d_ex)
            i = int(np.argmax(score))
            if best is None or score[i] > best[0]:
                best = (score[i], kind, i)
        _, kind, i = best
        u, im = pools[kind][0], pools[kind][1]
        chosen.append((kind, _greedy_params(kind, u[i])))
        total += 1 + _GREEDY_MULT_PARAMS[kind]
        new = np.unique(np.round(im[i], 10), axis=0)
        for pool in pools.values():
            pool[3] = np.minimum(pool[3], _greedy_min_dist(pool[1], new))
    prob = CollocatedProblem("tetra", degree, fixed_orbits, ["center"] + [k for k, _ in chosen])
    theta = np.zeros(prob.n_params)
    for (_, q), sl in zip(chosen, prob.coord_slices[1:]):
        theta[sl] = q
    theta[:prob.n_orbits] = 1.0
    return prob, prob.nnls_init_weights(theta)


def _solve_greedy_start(degree, fixed_orbits):
    """One greedy start, one LM solve (variable projection as second attempt), then orbit elimination."""
    prob, theta0 = _greedy_start_problem(degree, fixed_orbits, GREEDY_RATIO)
    theta, res = _lm_solve(prob, theta0)
    if res > 1e-12:
        theta, _ = _vp_solve(prob, theta0)
        theta, res = _lm_solve(prob, theta)
    if res > 1e-12:
        return None
    nodes, weights = prob.expand_rule(theta)
    ok, _ = _validate_candidate("tetra", degree, nodes, weights, prob.total_nodes)
    if not ok:
        return None
    best = {"nodes": nodes, "weights": weights, "free_kinds": prob.free_kinds}
    cand = _eliminate_orbits("tetra", degree, fixed_orbits, prob, theta, max_candidates=40)
    if len(cand["weights"]) <= len(weights):
        best = cand
    return best


def _repo_facet_rule(domain, degree, recursive, require_corners=False):
    """Reuse the smallest proven face meeting at least the required degree.

    Higher-degree rules integrate every required lower-degree polynomial. A
    recursive facet additionally needs corners and the prescribed edge rule.
    The latter is checked at the source's (at least as high) degree, never by
    relabeling or dropping any source nodes.
    """
    files = []
    for family, tag in (("boundary_collocated_recursive", "SBR"), ("boundary_collocated", "SBP")):
        pattern = "CA-%s-*-*-PI-%s.json" % (DOMAIN_SYM[domain], tag)
        from rule_paths import domain_directory
        folder = domain_directory(ROOT / "rules", family, domain)
        for path in folder.glob(pattern):
            parts = path.stem.split("-")
            source_degree, count = int(parts[2]), int(parts[3])
            if source_degree >= degree:
                files.append((count, source_degree, tag != "SBR", path, family))
    for _, source_degree, _, path, family in sorted(files):
        if not is_proven_and_ready(path):
            continue
        rule = load_rule(path)
        if (rule.get("domain"), rule.get("degree"), rule.get("family"), rule.get("quality")) != (
                domain, source_degree, family, "PI"):
            continue
        nodes = np.asarray(rule["nodes"], dtype=float)
        weights = np.asarray(rule["weights"], dtype=float)
        if not boundary_check.is_boundary_collocated(domain, nodes, weights, source_degree, rule["symmetry"]):
            continue
        if (recursive or require_corners) and not boundary_check.has_corners(domain, nodes):
            continue
        source = path.relative_to(ROOT).as_posix()
        print("Reusing proven %s face (degree %d >= %d): %s" % (
            domain, source_degree, degree, source), flush=True)
        return nodes, source
    return None


# ---------------------------------------------------------------- BCC lattice start (tetrahedron)

TETRA_LATTICE = None  # --tetra-lattice: unknowns of the start = ratio * number of invariant moment equations
WEIGHT_FLOOR = 0.0  # --weight-floor: variable projection pushes every weight above this fraction of the mean weight
_TETRA_TANGENT = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2.0


def _tetra_lattice_reps(step, fixed_pts, drop=0.4):
    """Sorted squared unit vectors (barycentric representatives) of the BCC lattice points of spacing step.

    With u = sqrt(barycentric) the tetrahedron is the positive orthant of the unit 3-sphere. The lattice lives in
    the tangent space at the centroid (exponential map); the three basis vectors are permuted and sign-changed by
    the tetrahedral group, so the BCC lattice is invariant under the full symmetry group S4.
    Points closer than 0.3 nearest-neighbour distances to the boundary or 0.4 to a fixed boundary node are dropped.
    """
    nn = step * math.sqrt(3.0) / 2.0
    centre = np.ones(4) / 2.0
    radius = int(1.9 / step) + 2
    r = np.arange(-radius, radius + 1)
    gi, gj, gk = np.meshgrid(r, r, r, indexing="ij")
    base = np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=1).astype(float)
    reps = {}
    for off in (0.0, 0.5):
        v = (base + off) * step
        nv = np.linalg.norm(v, axis=1)
        keep = nv < math.pi / 2 * 1.3
        v, nv = v[keep], nv[keep]
        w = v @ _TETRA_TANGENT
        safe = np.where(nv < 1e-12, 1.0, nv)[:, None]
        pts = np.where(nv[:, None] < 1e-12, centre[None, :],
                       np.cos(nv)[:, None] * centre[None, :] + np.sin(nv)[:, None] * w / safe)
        for p in pts[pts.min(axis=1) >= 0.3 * nn]:
            b = np.sort(p * p)[::-1]
            reps.setdefault(tuple(np.round(b, 8)), b)
    out = []
    # The nearest fixed boundary point is the same exact Euclidean query,
    # without allocating an orbit-by-boundary dense distance matrix each time.
    tree = cKDTree(fixed_pts)
    for b in reps.values():
        img = np.sqrt(np.clip(_expand_simplex_orbit(b), 0, None))
        if np.min(tree.query(img, k=1)[0]) > drop * nn:
            out.append(b)
    return out


def _classify_tetra_orbit(b, tol=1e-7):
    """Orbit kind and unconstrained parameters (see _simplex_orbit_rep_and_jac) of sorted barycentric coordinates b."""
    groups = []
    for x in b:
        if groups and abs(groups[-1][0] - x) < tol:
            groups[-1][1] += 1
        else:
            groups.append([x, 1])
    counts = sorted(g[1] for g in groups)
    if len(groups) == 1:
        return "center", []
    if counts == [1, 3]:
        triple = [g[0] for g in groups if g[1] == 3][0]
        single = [g[0] for g in groups if g[1] == 1][0]
        return "sym4", [math.log(single / triple)]
    if counts == [2, 2]:
        return "sym6", [math.log(2 * groups[0][0] / (1 - 2 * groups[0][0]))]
    if counts == [1, 1, 2]:
        pair = [g[0] for g in groups if g[1] == 2][0]
        other = [g[0] for g in groups if g[1] == 1]
        return "sym12", [math.log(other[0] / pair), math.log(other[1] / pair)]
    return "gen24", [math.log(b[1] / b[0]), math.log(b[2] / b[0]), math.log(b[3] / b[0])]


def _tetra_lattice_problem(degree, fixed_orbits, ratio):
    """BCC lattice start whose spacing is bisected so that the unknowns are ratio * (invariant moment equations)."""
    m = SimplexInvariantBasis(3, degree).m
    fixed_pts = np.vstack([np.sqrt(np.clip(_expand_simplex_orbit(r), 0, None)) for r, _ in fixed_orbits])
    extra = {"center": 0, "sym4": 1, "sym6": 1, "sym12": 2, "gen24": 3}
    lo, hi = 0.01, 1.0
    for _ in range(14):
        step = math.sqrt(lo * hi)
        reps = _tetra_lattice_reps(step, fixed_pts)
        params = len(fixed_orbits) + sum(1 + extra[_classify_tetra_orbit(b)[0]] for b in reps)
        if params > ratio * m:
            lo = step
        else:
            hi = step
    reps = _tetra_lattice_reps(hi, fixed_pts)
    kinds, coords = ["center"], [[]]
    for b in reps:
        kind, q = _classify_tetra_orbit(b)
        if kind != "center":
            kinds.append(kind)
            coords.append(q)
    prob = CollocatedProblem("tetra", degree, fixed_orbits, kinds)
    theta = np.zeros(prob.n_params)
    theta[:prob.n_orbits] = 1.0
    for sl, q in zip(prob.coord_slices, coords):
        if q:
            theta[sl] = q
    return prob, prob.nnls_init_weights(theta)


def _solve_tetra_lattice(degree, fixed_orbits):
    """One lattice start, variable projection with the weight floor, LM polish; optionally try dropping the lightest interior orbit."""
    prob, theta0 = _tetra_lattice_problem(degree, fixed_orbits, TETRA_LATTICE)
    # This legacy route tries at most one complete interior orbit deletion.
    # An orbit has at most 24 nodes; a larger overshoot cannot beat the cap.
    if MAX_POINTS is not None and prob.total_nodes > MAX_POINTS + (24 if ELIMINATE else 0):
        print("Skipping %d-node tetra lattice: cannot reach point cap %d in one orbit deletion."
              % (prob.total_nodes, MAX_POINTS), flush=True)
        return None
    theta, res = _vp_solve(prob, theta0, max_iter=500, w_floor=WEIGHT_FLOOR)
    theta, res = _lm_solve(prob, theta, max_iter=800)
    if res > 1e-12:
        return None
    nodes, weights = prob.expand_rule(theta)
    if float(np.min(weights)) <= 0.0 or min_pair_distance(nodes) < MIN_PAIR_DIST or abs(boundary_margin("tetra", nodes)) > 1e-12:
        return None
    sol = {"nodes": nodes, "weights": weights, "free_kinds": prob.free_kinds}
    if ELIMINATE:
        sol["lattice_fit"] = (prob, theta)
    return sol


def solve_collocated(domain, degree, fixed_orbits, seed=0, starts=24, max_extra=16, max_structures=400):
    """Search minimal interior orbit structures with fixed boundary orbits for a verified PI rule."""
    if LATTICE_START and domain == "triangle":
        return _solve_lattice_start(domain, degree, fixed_orbits)
    if TETRA_LATTICE and domain == "tetra":
        return _solve_tetra_lattice(degree, fixed_orbits)
    if GREEDY_RATIO and domain == "tetra":
        return _solve_greedy_start(degree, fixed_orbits)
    if BIG_START_2D and domain in ("square", "triangle"):
        return _solve_big_start_2d(domain, degree, fixed_orbits)
    if BIG_START and domain in ("cube", "tetra"):
        return _solve_big_start(domain, degree, fixed_orbits)
    rng = np.random.default_rng(seed)
    dummy = CollocatedProblem(domain, degree, fixed_orbits, [])
    if dummy.fixed_vals.shape[1] > 0:
        rank_fixed = int(np.linalg.matrix_rank(dummy.fixed_vals, tol=1e-10))
    else:
        rank_fixed = 0
    structures = _enumerate_interior_structures(domain, dummy.m, rank_fixed, max_extra)
    prioritize = START_SIZE and START_SIZE[:2] == (domain, degree)
    if prioritize:
        # Keep all boundary nodes. Rank feasible interior layouts by the
        # predicted total size, including the boundary orbits in the count.
        table = BOX_ORBIT_META if domain in ("square", "cube") else SIMPLEX_ORBIT_META
        meta = table[DOMAIN_DIM[domain]]

        def distance(kinds):
            total = dummy.total_nodes + sum(meta[k][0] for k in kinds)
            return abs(total - START_SIZE[2])

        structures = sorted(structures, key=distance)
    best = None
    best_nodes_count = None
    tried = 0
    for free_kinds in structures:
        prob = CollocatedProblem(domain, degree, fixed_orbits, free_kinds)
        if best_nodes_count is not None and prob.total_nodes >= best_nodes_count:
            if prioritize:
                continue
            break
        if not _has_full_generic_rank(prob, rng):
            continue
        tried += 1
        if tried > max_structures:
            break
        n_tries = 1 if prob.n_params == prob.n_orbits else starts
        if TARGETED_START:
            n_tries = 1
        for _ in range(n_tries):
            theta0 = _targeted_theta(prob) if TARGETED_START else None
            if theta0 is None:
                theta0 = _random_theta(prob, rng)
            theta, inv_res = _lm_solve(prob, theta0)
            if inv_res > 1e-12:
                continue
            nodes, weights = prob.expand_rule(theta)
            ok, mono_res = _validate_candidate(domain, degree, nodes, weights, prob.total_nodes)
            if ok:
                best = {
                    "nodes": nodes,
                    "weights": weights,
                    "residual": mono_res,
                    "free_kinds": free_kinds,
                }
                best_nodes_count = prob.total_nodes
                if ELIMINATE:
                    best = _eliminate_orbits(domain, degree, fixed_orbits, prob, theta)
                    if prioritize:
                        best_nodes_count = len(best["weights"])
                break
    return best


def find_compact_tetra_face_rule(face_degree, facet_kind, seed=0, starts=24):
    """Find an S3-symmetric triangle rule of degree face_degree minimizing tetrahedron boundary nodes."""
    if face_degree <= 2 and facet_kind != "recursive":
        # Three edge midpoints are exact for degree 2 on the triangle and lift to 6 edge midpoints on the tetrahedron.
        return np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]], dtype=float)
    # Prefer shared boundary nodes on the triangle face so the 4 tetrahedron faces share vertices and edges.
    if facet_kind == "sbp-lgl":
        fixed_edge = build_triangle_boundary_orbits(face_degree, "lgl")
        sol = solve_collocated("triangle", face_degree, fixed_edge, seed=seed, starts=starts, max_extra=12)
        if sol is None:
            fixed_edge = build_triangle_boundary_orbits(face_degree, "sbp-lgl")
            sol = solve_collocated("triangle", face_degree, fixed_edge, seed=seed + 17, starts=starts, max_extra=18)
    elif facet_kind == "recursive":
        # the face is itself a boundary-collocated triangle rule (its edges are SBP-LGL nodes)
        fixed_edge = build_triangle_boundary_orbits(face_degree, "sbp-lgl")
        sol = solve_collocated("triangle", face_degree, fixed_edge, seed=seed, starts=starts, max_extra=18)
    else:
        fixed_edge = build_triangle_boundary_orbits(face_degree, "sbp-lg")
        sol = solve_collocated("triangle", face_degree, fixed_edge, seed=seed, starts=starts, max_extra=18)
    if sol is None:
        raise RuntimeError("failed to construct degree-%d triangle face rule" % face_degree)
    xy = sol["nodes"]
    bary = np.column_stack([1.0 - xy.sum(axis=1), xy])
    return bary


# ---------------------------------------------------------------- rule packaging

def make_rule_id(domain, degree, points):
    """Format canonical Cubature Atlas rule id."""
    return "CA-%s-%02d-%d-PI-%s" % (DOMAIN_SYM[domain], degree, points, FAMILY_TAG)


def build_rule_record(domain, degree, nodes, weights, method, seed, command):
    """Assemble an Atlas rule dictionary ready for dumps_rule."""
    n_pts = len(weights)
    rid = make_rule_id(domain, degree, n_pts)
    res = monomial_residual(domain, degree, nodes, weights)
    if domain in ("interval", "square", "cube"):
        clean_nodes = [_clean_box_row(row) for row in nodes]
    else:
        clean_nodes = [_clean_simplex_row(row) for row in nodes]
    return {
        "id": rid,
        "family": FAMILY_ID,
        "domain": domain,
        "dimension": DOMAIN_DIM[domain],
        "degree": int(degree),
        "points": int(n_pts),
        "quality": "PI",
        "origin": "found",
        "method": method,
        "author": AUTHOR_NAME,
        "reproduce": {
            "script": SCRIPT_REL,
            "seed": seed,
            "command": command,
        },
        "status": "proposed",
        "residual_reported": float(res),
        "nodes": clean_nodes,
        "weights": [float(w) for w in weights],
    }


def _format_search_cmd(domain, degree, facet, seed, starts, max_extra):
    """Format reproducible CLI invocation for a searched boundary-collocated rule."""
    cmd = "python %s %s --degree %d --facet %s --seed %d --starts %d" % (
        SCRIPT_REL,
        domain,
        degree,
        facet,
        seed,
        starts,
    )
    if START_SIZE and START_SIZE[:2] == (domain, degree):
        cmd += " --start-points %d" % START_SIZE[2]
    if MAX_POINTS is not None:
        cmd += " --max-points %d" % MAX_POINTS
    if max_extra != 16:
        cmd += " --max-extra %d" % max_extra
    if FAMILY_TAG == "SBR":
        cmd += " --family recursive"
    if TARGETED_START:
        cmd += " --targeted"
    if ELIMINATE:
        cmd += " --eliminate"
    if BIG_START:
        cmd += " --big-start"
    if BIG_START_2D:
        cmd += " --big-start-2d"
    if GREEDY_RATIO:
        cmd += " --greedy-start %g" % GREEDY_RATIO
    if TETRA_LATTICE:
        cmd += " --tetra-lattice %g" % TETRA_LATTICE
        if WEIGHT_FLOOR:
            cmd += " --weight-floor %g" % WEIGHT_FLOOR
    if FAST_ELIMINATE:
        cmd += " --fast-eliminate"
    if LATTICE_START:
        cmd += " --lattice-start" if LATTICE_START == 1.0 else " --lattice-start %g" % LATTICE_START
        if LATTICE_ONLY:
            cmd += " --lattice-only"
    if BIG_START_2D_FACTOR != 1.6:
        cmd += " --big-factor %g" % BIG_START_2D_FACTOR
    if COMPACT_START:
        cmd += " --compact-start --compact-seconds %g" % COMPACT_SECONDS
    return cmd + " --out results"


def generate_rule(domain, degree, facet="lgl", tensor=False, seed=0, starts=24, max_extra=16, save_start=None):
    """Generate a single boundary-collocated PI rule record for (domain, degree)."""
    if domain == "interval":
        if degree % 2 == 0:
            raise ValueError("interval Gauss-Lobatto rules have odd degree 2m - 3")
        m = (degree + 3) // 2
        x, w = gauss_lobatto_1d(m)
        nodes = x[:, None]
        method = "%d-point Gauss-Lobatto quadrature rule on [-1, 1] (boundary nodes at -1 and 1)" % m
        cmd = "python %s interval --degree %d --out results" % (SCRIPT_REL, degree)
        return build_rule_record(domain, degree, nodes, w, method, None, cmd)

    if domain == "square":
        if degree % 2 == 0:
            raise ValueError("full-symmetry square rules have odd degree")
        if tensor:
            m = (degree + 3) // 2
            x1d, w1d = gauss_lobatto_1d(m)
            pts = np.array(list(itertools.product(x1d, x1d)), dtype=float)
            wts = np.array([a * b for a, b in itertools.product(w1d, w1d)], dtype=float)
            method = "%dx%d tensor-product Gauss-Lobatto rule on [-1, 1]^2" % (m, m)
            cmd = "python %s square --degree %d --tensor --out results" % (SCRIPT_REL, degree)
            return build_rule_record(domain, degree, pts, wts, method, None, cmd)
        fixed = build_square_boundary_orbits(degree, facet)

        def record(fit):
            method = (
                "Full-symmetry boundary-collocated PI rule on [-1, 1]^2 with fixed %s edge nodes "
                "and %d interior orbits solved by Levenberg-Marquardt"
                % (facet.upper(), len(fit["free_kinds"]))
            )
            if "compact_source" in fit:
                method += "; compact warm start: " + fit["compact_source"]
            cmd = _format_search_cmd("square", degree, facet, seed, starts, max_extra)
            return build_rule_record(domain, degree, fit["nodes"], fit["weights"], method, seed, cmd)

        if COMPACT_START:
            sol = _solve_compact_box("square", degree, fixed,
                                     (lambda fit: save_start(record(fit))) if save_start else None)
        else:
            sol = solve_collocated("square", degree, fixed, seed=seed, starts=starts, max_extra=max_extra)
        if sol is None:
            raise RuntimeError("no square rule found for degree %d (facet=%s)" % (degree, facet))
        return record(sol)

    if domain == "cube":
        if degree % 2 == 0:
            raise ValueError("full-symmetry cube rules have odd degree")
        if tensor:
            m = (degree + 3) // 2
            x1d, w1d = gauss_lobatto_1d(m)
            pts = np.array(list(itertools.product(x1d, x1d, x1d)), dtype=float)
            wts = np.array([a * b * c for a, b, c in itertools.product(w1d, w1d, w1d)], dtype=float)
            method = "%dx%dx%d tensor-product Gauss-Lobatto rule on [-1, 1]^3" % (m, m, m)
            cmd = "python %s cube --degree %d --tensor --out results" % (SCRIPT_REL, degree)
            return build_rule_record(domain, degree, pts, wts, method, None, cmd)
        face_source = None
        if facet in ("face", "recursive"):
            stored = _repo_facet_rule("square", degree, facet == "recursive" or FAMILY_TAG == "SBR")
            if stored is not None:
                face_nodes, face_source = stored
            else:
                if LATTICE_START > 0.0:
                    raise RuntimeError("--lattice-start needs a proven square face of degree %d" % degree)
                try:
                    face_rec = generate_rule("square", degree, facet="lgl", tensor=False, seed=seed, starts=starts,
                                             max_extra=max_extra)
                except RuntimeError:
                    # Try the deterministic targeted face start only if no stored proof matched.
                    global TARGETED_START, ELIMINATE
                    saved = (TARGETED_START, ELIMINATE)
                    TARGETED_START, ELIMINATE = True, True
                    try:
                        face_rec = generate_rule("square", degree, facet="lgl", tensor=False, seed=seed, starts=starts,
                                                 max_extra=max(max_extra, 40))
                    except RuntimeError as exc:
                        raise RuntimeError("failed to construct degree-%d square face rule" % degree) from exc
                    finally:
                        TARGETED_START, ELIMINATE = saved
                face_nodes = face_rec["nodes"]
            fixed = build_cube_boundary_orbits(degree, "lgl", face_nodes=face_nodes)
        else:
            fixed = build_cube_boundary_orbits(degree, facet)
        def record(fit):
            method = (
                "Full-symmetry boundary-collocated PI rule on [-1, 1]^3 with fixed %s face nodes "
                "and %d interior orbits solved by Levenberg-Marquardt"
                % (facet.upper(), len(fit["free_kinds"]))
            )
            if face_source:
                method += "; fixed face nodes from " + face_source
            if "compact_source" in fit:
                method += "; compact warm start: " + fit["compact_source"]
            elif BIG_START:
                method += (" (large targeted interior start, then interior orbits removed one by one with warm-start "
                           "re-solves)")
            cmd = _format_search_cmd("cube", degree, facet, seed, starts, max_extra)
            return build_rule_record(domain, degree, fit["nodes"], fit["weights"], method, seed, cmd)

        if COMPACT_START:
            sol = _solve_compact_box("cube", degree, fixed,
                                     (lambda fit: save_start(record(fit))) if save_start else None)
        else:
            sol = solve_collocated("cube", degree, fixed, seed=seed, starts=starts, max_extra=max_extra)
        if sol is None:
            raise RuntimeError("no cube rule found for degree %d (facet=%s)" % (degree, facet))
        return record(sol)

    if domain == "triangle":
        fixed = build_triangle_boundary_orbits(degree, facet)
        p = (degree + 1) // 2

        def record(fit):
            method = (
                "Full-symmetry diagonal-E SBP boundary-collocated PI rule on the triangle with fixed %s "
                "edge nodes (facet degree >= %d) and %d interior orbits solved by Levenberg-Marquardt"
                % (facet.upper(), 2 * p if facet.startswith("sbp") else degree, len(fit["free_kinds"]))
            )
            if "compact_source" in fit:
                method += "; compact warm start: " + fit["compact_source"]
            cmd = _format_search_cmd("triangle", degree, facet, seed, starts, max_extra)
            return build_rule_record(domain, degree, fit["nodes"], fit["weights"], method, seed, cmd)

        if COMPACT_START:
            sol = _solve_compact_box("triangle", degree, fixed,
                                    (lambda fit: save_start(record(fit))) if save_start else None)
        else:
            sol = solve_collocated("triangle", degree, fixed, seed=seed, starts=starts, max_extra=max_extra)
        if sol is None:
            raise RuntimeError("no triangle rule found for degree %d (facet=%s)" % (degree, facet))
        return record(sol)

    if domain == "tetra":
        p = (degree + 1) // 2
        face_degree = 2 * p
        face_source = None
        if facet == "recursive" and face_degree <= 2:
            # faces carry vertices + centroid (a positive degree-2 triangle rule), edges the two end points
            face_bary = np.array([[1.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]])
            fixed = build_tetra_boundary_orbits_from_face(face_bary)
        else:
            if facet == "recursive":
                stored = _repo_facet_rule("triangle", face_degree, True)
            elif facet in ("sbp-lgl", "lgl", "face") and (GREEDY_RATIO or TETRA_LATTICE or COMPACT_START):
                stored = _repo_facet_rule("triangle", face_degree, False, require_corners=True)
            else:
                stored = None
            if stored is not None:
                xy, face_source = stored
                face_bary = np.column_stack([1.0 - xy.sum(axis=1), xy])
            else:
                face_bary = find_compact_tetra_face_rule(face_degree, facet, seed=seed, starts=starts)
            fixed = build_tetra_boundary_orbits_from_face(face_bary)
        def record(fit):
            method = (
                "Full-symmetry diagonal-E SBP boundary-collocated PI rule on the tetrahedron with fixed "
                "degree-at-least-%d %s face nodes and %d interior orbits solved by Levenberg-Marquardt"
                % (face_degree, facet.upper(), len(fit["free_kinds"]))
            )
            if face_source:
                method += "; fixed face nodes from " + face_source
            if "compact_source" in fit:
                method += "; compact warm start: " + fit["compact_source"]
            cmd = _format_search_cmd("tetra", degree, facet, seed, starts, max_extra)
            return build_rule_record(domain, degree, fit["nodes"], fit["weights"], method, seed, cmd)

        if COMPACT_START:
            sol = _solve_compact_box("tetra", degree, fixed,
                                    (lambda fit: save_start(record(fit))) if save_start else None)
        else:
            sol = solve_collocated("tetra", degree, fixed, seed=seed + 101, starts=starts, max_extra=max_extra)
        if sol is None:
            raise RuntimeError("no tetra rule found for degree %d (facet=%s)" % (degree, facet))
        if "lattice_fit" in sol:
            if save_start is not None:
                save_start(record(sol))
            prob, theta = sol["lattice_fit"]
            sol = _eliminate_orbits("tetra", degree, fixed, prob, theta,
                                    max_candidates=1, single_attempt=True)
        return record(sol)

    raise ValueError("unknown domain: %s" % domain)


def parse_args(argv=None):
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("domain", choices=("interval", "square", "cube", "triangle", "tetra"))
    parser.add_argument("--degree", type=int, required=True, help="target polynomial degree")
    parser.add_argument(
        "--facet",
        default=None,
        choices=("lgl", "lg", "sbp-lgl", "sbp-lg", "face", "recursive"),
        help="boundary facet node configuration",
    )
    parser.add_argument(
        "--family",
        choices=("base", "recursive"),
        default="base",
        help="recursive: family boundary_collocated_recursive (tag SBR), faces are rules of the family itself",
    )
    parser.add_argument("--tensor", action="store_true", help="construct tensor-product Gauss-Lobatto rule on square/cube")
    parser.add_argument("--seed", type=int, default=0, help="random seed for interior orbit search")
    parser.add_argument("--starts", type=int, default=24, help="random starts per interior orbit structure")
    parser.add_argument("--start-points", type=int, help="prefer orbit layouts near this total size")
    parser.add_argument("--max-points", type=int, help="avoid tetra lattice starts beyond the proven point-saving cap plus one orbit")
    parser.add_argument("--max-extra", type=int, default=16, help="extra interior node cap above parameter-count estimate")
    parser.add_argument("--targeted", action="store_true", help="deterministic farthest-point start in angle coordinates (square, triangle) instead of random starts")
    parser.add_argument("--eliminate", action="store_true", help="after a solution, remove interior orbits one by one with warm-start re-solves")
    parser.add_argument("--big-factor", type=float, default=1.6, help="--big-start-2d: number of start unknowns as a multiple of the free moment equations (default 1.6; smaller starts remove fewer orbits)")
    parser.add_argument("--fast-eliminate", action="store_true", help="remove several interior orbits per step first (large starts at high degree), then one by one")
    parser.add_argument("--big-start-2d", action="store_true", help="square, triangle: one large targeted interior start (about 1.6 times the number of free unknowns), then remove orbits one by one (implies --targeted)")
    parser.add_argument("--greedy-start", type=float, default=None, metavar="RATIO", help="tetra: deterministic farthest-point interior start in angle space with RATIO times the moment equations as unknowns, faces from the stored triangle rules (no ladder), then orbit elimination")
    parser.add_argument("--lattice-only", action="store_true", help="triangle --lattice-start: keep the lattice solution without removing orbits")
    parser.add_argument("--save-start", action="store_true", help="save an initial validated lattice or compact rule before elimination")
    parser.add_argument("--compact-start", action="store_true", help="reuse proven compact interior orbits (all domains) or an angular lattice (2D/boxes), then bounded elimination")
    parser.add_argument("--compact-seconds", type=float, default=110.0, help="wall-clock search budget for --compact-start")
    parser.add_argument("--tetra-lattice", type=float, default=None, metavar="RATIO", help="tetra: BCC lattice in angle coordinates (Td invariant) with RATIO times the moment equations as unknowns as the deterministic start, faces from the stored triangle rules")
    parser.add_argument("--weight-floor", type=float, default=0.0, metavar="EPS", help="--tetra-lattice: variable projection keeps every weight above EPS times the mean weight")
    parser.add_argument("--big-start", action="store_true", help="cube, tetra: large targeted interior start, then remove orbits one by one (implies --targeted)")
    parser.add_argument("--lattice-start", type=float, nargs="?", const=1.0, default=0.0, metavar="FRAC", help="triangle: regular lattice in angle coordinates as the large interior start (full symmetry), then remove orbits (use with --fast-eliminate); cube: BCC lattice in angle coordinates with about FRAC times the tensor-product node count (implies --big-start and --fast-eliminate), then remove orbits one by one")
    parser.add_argument("--out", required=True, help="output directory for generated rule JSON")
    args = parser.parse_args(argv)
    if args.compact_start and (args.domain not in ("triangle", "square", "cube", "tetra") or args.tensor):
        parser.error("--compact-start is a non-tensor triangle/square/cube/tetra search")
    if not math.isfinite(args.compact_seconds) or args.compact_seconds <= 0:
        parser.error("--compact-seconds must be positive and finite")
    return args


def main(argv=None):
    args = parse_args(argv)
    global FAMILY_ID, FAMILY_TAG
    global TARGETED_START
    global ELIMINATE
    TARGETED_START = args.targeted
    global START_SIZE, MAX_POINTS
    START_SIZE = (args.domain, args.degree, args.start_points) if args.start_points else None
    MAX_POINTS = args.max_points
    ELIMINATE = args.eliminate
    global BIG_START, BIG_START_2D, FAST_ELIMINATE, BIG_START_2D_FACTOR, LATTICE_START, GREEDY_RATIO
    global TETRA_LATTICE, WEIGHT_FLOOR, COMPACT_START, COMPACT_SECONDS
    COMPACT_START, COMPACT_SECONDS = args.compact_start, args.compact_seconds
    GREEDY_RATIO = args.greedy_start
    TETRA_LATTICE = args.tetra_lattice
    WEIGHT_FLOOR = args.weight_floor
    BIG_START_2D_FACTOR = args.big_factor
    FAST_ELIMINATE = args.fast_eliminate
    cube_lattice = args.domain == "cube" and args.lattice_start > 0.0
    BIG_START = args.big_start or cube_lattice
    LATTICE_START = args.lattice_start
    FAST_ELIMINATE = FAST_ELIMINATE or cube_lattice
    BIG_START_2D = args.big_start_2d
    global LATTICE_ONLY
    LATTICE_ONLY = args.lattice_only
    if BIG_START or BIG_START_2D or LATTICE_START:
        TARGETED_START = True
    facet = args.facet
    if args.family == "recursive":
        FAMILY_ID = "boundary_collocated_recursive"
        FAMILY_TAG = "SBR"
        if facet is None and args.domain in ("cube", "tetra"):
            facet = "recursive"
    if facet is None:
        if args.domain in ("triangle", "tetra"):
            facet = "sbp-lgl"
        else:
            facet = "lgl"
    out_dir = Path(args.out)

    def save(rule):
        # The parent can terminate this process at any time. Only expose complete JSON.
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / (rule["id"] + ".json")
        with tempfile.TemporaryDirectory(dir=out_dir) as scratch:
            pending = Path(scratch) / "pending.tmp"
            pending.write_text(dumps_rule(rule), encoding="utf8", newline="\n")
            pending.replace(target)
        return target

    rule = generate_rule(
        args.domain,
        args.degree,
        facet=facet,
        tensor=args.tensor,
        seed=args.seed,
        starts=args.starts,
        max_extra=args.max_extra,
        save_start=save if args.save_start else None,
    )
    out_path = save(rule)
    print(
        "%s: degree=%d points=%d res=%.2e -> %s"
        % (rule["id"], rule["degree"], rule["points"], rule["residual_reported"], out_path)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
