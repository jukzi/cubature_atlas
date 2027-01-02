"""Gram matrix of complete spherical harmonic evaluation by the addition theorem."""
import numpy as np


def harmonic_gram(dots, degree, *, block_rows=32):
    """Return sum_{ell=0}^degree (2 ell + 1) P_ell(dots).

    Only a row block of recurrence temporaries resides in memory at once.
    The recurrence and summation order for every entry are unchanged.
    The returned full Gram is still passed to the usual eigenvalue check.
    """
    gram = np.empty_like(dots)
    for start in range(0, dots.shape[0], block_rows):
        block = dots[start:start + block_rows]
        previous = np.ones_like(block)
        total = previous.copy()
        if degree:
            current = block.copy()
            total += 3 * current
            for ell in range(2, degree + 1):
                following = ((2 * ell - 1) * block * current - (ell - 1) * previous) / ell
                total += (2 * ell + 1) * following
                previous, current = current, following
        gram[start:start + block_rows] = total
    return gram
