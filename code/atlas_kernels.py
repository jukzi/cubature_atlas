"""Optional cached CPU kernels for repeated double precision solver evaluations."""
import os

import numpy as np


def compiled(function):
    """Keep Numba optional and respect both the atlas and Numba disable switches."""
    if os.environ.get("CUBATURE_NO_NUMBA", "") not in ("", "0"):
        return None
    try:
        from numba import config, njit
    except ImportError:
        return None
    if config.DISABLE_JIT:
        return None
    return njit(cache=True)(function)


def _fill(x, p, dp, stable, columns):
    """Bonnet recurrence. NumPy handles all columns together, Numba one scalar at a time."""
    for k in range(1, len(p) - 1):
        a = 2 * k + 1
        for i in columns:
            p[k + 1, i] = (a * x[i] * p[k, i] - k * p[k - 1, i]) / (k + 1)
            if dp is not None:
                # Preserve each solver's derivative recurrence, including at the endpoints.
                if stable:
                    dp[k + 1, i] = dp[k - 1, i] + a * p[k, i]
                else:
                    dp[k + 1, i] = (a * (p[k, i] + x[i] * dp[k, i]) - k * dp[k - 1, i]) / (k + 1)


_fill_fast = compiled(_fill)


def legendre(x, degree, *, derivative=True, stable=False, measure=None):
    """Return degree-first tables for classical, Lebesgue or probability normalization."""
    x = np.asarray(x)
    shape = (degree + 1,) + x.shape
    x = x.ravel()
    p = np.empty((degree + 1, x.size), dtype=np.result_type(x.dtype, np.float64))
    dp = np.empty_like(p) if derivative else None
    p[0] = 1.0
    if derivative:
        dp[0] = 0.0
    if degree:
        p[1] = x
        if derivative:
            dp[1] = 1.0
    if _fill_fast is not None and degree >= 4 and x.dtype == np.float64 and x.size:
        _fill_fast(x, p, dp, stable, np.arange(x.size))
    else:
        _fill(x, p, dp, stable, (slice(None),))
    if measure is not None:
        scale = np.sqrt((2 * np.arange(degree + 1) + 1) / measure)[:, None]
        p *= scale
        if derivative:
            dp *= scale
    if derivative:
        return p.reshape(shape), dp.reshape(shape)
    return p.reshape(shape)


def _repulsion(points, images):
    """Accumulate the S3 image forces without allocating a quadratic distance tensor."""
    force = np.zeros_like(points)
    for i in range(len(points)):
        for j in range(len(images)):
            if i == j:
                continue
            distance = 0.0
            for c in range(4):
                delta = points[i, c] - images[j, c]
                distance += delta * delta
            factor = max(distance, 1e-12) ** (-2.5)
            for c in range(4):
                force[i, c] += factor * (points[i, c] - images[j, c])
    return force


repulsion = compiled(_repulsion)
