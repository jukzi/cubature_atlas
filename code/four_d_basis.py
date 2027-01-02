"""Small-workspace orthonormal moments for the two 4D fixed-weight solvers."""
from math import factorial
import numpy as np
from scipy.linalg import svd
from search_memory import workspace_budget_bytes


def simplex_dubiner_scale(exponents):
    """Exact L2 normalization on the probability simplex (any dimension).

    In collapsed coordinate k the Jacobi parameter is 2*tail+d-1-k.
    Its squared norm on [0,1] with that Jacobi density is
    1/(2*e_k+2*tail+d-k). The probability simplex density contributes d!.
    No quadrature grid or sampled polynomial matrix is needed.
    """
    e = np.asarray(exponents, dtype=np.int64)
    dim = e.shape[1]
    suffix = np.cumsum(e[:, ::-1], axis=1)[:, ::-1]
    factors = 2.0 * suffix + np.arange(dim, 0, -1)
    return np.sqrt(np.prod(factors, axis=1) / factorial(dim))


def invariant_dimension(exponents, group, simplex):
    """Exact invariant polynomial dimension by averaging monomial traces."""
    e = np.asarray(exponents, dtype=np.int64)
    fixed = 0
    if simplex:
        # Homogeneous barycentric monomials of total degree q form a basis.
        degree = int(e.sum(axis=1).max())
        b = np.column_stack((degree - e.sum(axis=1), e))
        vertices = np.vstack((np.zeros(e.shape[1]), np.eye(e.shape[1])))
        for a, shift in group:
            y = vertices @ a.T + shift
            perm = np.argmax(np.column_stack((1.0 - y.sum(axis=1), y)), axis=1)
            fixed += int(np.count_nonzero(np.all(b == b[:, perm], axis=1)))
    else:
        # Signed permutations act diagonally on fixed Cartesian monomials.
        for a, _ in group:
            perm = np.argmax(np.abs(a), axis=1)
            negative = a[np.arange(len(perm)), perm] < 0
            same = np.all(e == e[:, perm], axis=1)
            fixed += int(np.sum(1 - 2 * (e[same][:, negative].sum(axis=1) % 2)))
    if fixed % len(group):
        raise ValueError("Nonintegral invariant moment dimension")
    return fixed // len(group)


def projection_workspace_bytes(count, rank, rows=None):
    """Estimate the initial compressed projection's dense working set."""
    if rank == 0:
        return 0
    if rank == count - 1:
        return 16 * count * rank
    cols = count - 1
    rows = min(2 * count, 2 * rank + 20) if rows is None else rows
    small = min(rows, cols)
    return 8 * (4 * rows * cols + 3 * small * small + cols * rank)


def fixed_workspace_bytes(exponents, group, simplex, representatives):
    """Conservative peak for projection or a fixed-weight LM evaluation.

    The large raw derivative arrays have only one row per representative;
    the nonlinear solve itself uses the smaller invariant dimension.
    """
    count = len(exponents)
    rank = invariant_dimension(exponents, group, simplex) - 1
    variables = 5 if simplex else 4
    evaluation = 8 * (12 * representatives * count
                      + 4 * representatives * rank * variables
                      + 5 * rank * rank + 2 * rank * count)
    return max(projection_workspace_bytes(count, rank), evaluation)


def invariant_basis(exponents, group, simplex, values, rng):
    """Orthonormal coefficients of all nonconstant invariant moments.

    The group-averaged evaluation rows span exactly the invariant space.
    Its dimension is known from the group trace, so sampling proportional to
    this rank avoids an oversized 2*M by M matrix for small symmetry groups.
    Verify the numerical rank and enlarge the sample if needed; a failed
    rank check must never silently discard invariant moment equations.
    """
    count = len(exponents)
    rank = invariant_dimension(exponents, group, simplex) - 1
    if rank == 0:
        return np.empty((count, 0))
    if len(group) == 1:
        if 16 * count * rank > workspace_budget_bytes():
            raise MemoryError("4D invariant basis exceeds available workspace")
        return np.eye(count)[:, 1:]
    rows = min(2 * count, 2 * rank + 20)
    while True:
        cols = count - 1
        # Input, compact LAPACK copies/workspace, both thin singular-vector
        # factors, and the retained rank columns. Count temporary copies too.
        peak = projection_workspace_bytes(count, rank, rows)
        budget = workspace_budget_bytes()
        if peak > budget:
            raise MemoryError("4D invariant projection exceeds available workspace")
        if simplex:
            # Mix uniform points with boundary-rich points to resolve high
            # polynomial modes. Both distributions have full interior support.
            uniform = rng.dirichlet(np.ones(exponents.shape[1] + 1), rows // 2)
            near = rng.dirichlet(np.full(exponents.shape[1] + 1, 0.5), rows - rows // 2)
            y = np.vstack((uniform, near))[:, 1:]
        else:
            y = rng.uniform(-1, 1, (rows, exponents.shape[1]))
        # Keep evaluation temporaries bounded independently of total rows.
        # This is a batch size, not a limit on the polynomial degree.
        block = max(1, min(rows, (budget - 8 * rows * cols) // (8 * count * 12)))
        sampled = np.zeros((rows, cols), order="F")
        for first in range(0, rows, block):
            sl = slice(first, min(first + block, rows))
            for a, shift in group:
                sampled[sl] += values(y[sl] @ a.T + shift)[:, 1:]
        sampled /= len(group)
        _, s, vt = svd(sampled, full_matrices=False, overwrite_a=True, check_finite=False)
        cutoff = s[0] * 1e-9
        if np.count_nonzero(s > cutoff) == rank:
            basis = np.zeros((count, rank))
            basis[1:] = vt[:rank].T
            return basis
        del sampled, s, vt, _
        if rows == 2 * count:
            raise ValueError("Could not resolve every invariant moment")
        rows = min(2 * count, 2 * rows)
