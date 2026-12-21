"""Compare full-symmetry PI candidates in the angular coordinates of their starts."""
import math
import numpy as np


def min_angle(rule):
    """Minimum angle to any face in degrees, with the simplex angles summing to 90°."""
    nodes = np.asarray(rule['nodes'])
    x, w = nodes[:, :-1], nodes[:, -1]
    if not np.isfinite(nodes).all() or np.any(w <= 0):
        raise ValueError('Expected finite nodes and strictly positive weights')
    if rule['domain'] in ('square', 'cube'):
        return math.degrees(math.acos(np.max(np.abs(x))))
    bary = np.c_[x, 1-x.sum(axis=1)]
    if bary.min() < 0:
        raise ValueError('Exterior simplex node')
    # Invert u_i = sin²(theta_i) / sum_j sin²(theta_j).
    lo, hi = np.zeros((len(x), 1)), np.ones((len(x), 1))
    for _ in range(54):
        scale = (lo+hi)/2
        small = np.arcsin(np.sqrt(scale*bary)).sum(axis=1, keepdims=True) < math.pi/2
        lo, hi = np.where(small, scale, lo), np.where(small, hi, scale)
    return math.degrees(math.asin(math.sqrt(np.min(bary*((lo+hi)/2)))))


def improves(angle, incumbent):
    """Ignore ties at floating-point precision."""
    return angle > incumbent and not math.isclose(angle, incumbent, rel_tol=1e-12, abs_tol=1e-12)
