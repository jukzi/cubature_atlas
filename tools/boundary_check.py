"""Criteria of the families boundary_collocated and boundary_collocated_recursive, checked from the stored rule (NumPy with optional Numba).

A rule is boundary collocated when
  1. it has the full symmetry of its domain (disk: the dihedral group D2 or D4, D6, ...),
  2. all weights are positive and all nodes lie in the closed domain,
  3. on every facet (edge of a polygon, face of a polyhedron) the nodes that lie on that facet carry a quadrature rule
     with strictly positive weights that is exact for the polynomials of degree <= facet_degree(domain, n)
     (the weights are free: the boundary operator of a diagonal-E SBP scheme has its own weights).
On the ball and the spherical shell the facets are the boundary spheres (radius 1, and 1/2 for the shell); each of them
needs a positive rule on the sphere of degree n. On the hyperball the facet is the unit 3-sphere,
with a positive quadrature of degree n for restrictions of four-variable polynomials.
On the disk the facet is the boundary circle; it needs a positive rule of degree n on the circle.
On the cylinder the facets are the two end disks and the side surface, on the cone the base disk and the lateral surface
(the apex belongs to it). Each needs a positive rule of degree n for the polynomials restricted to it. The full symmetry
of these two is that of the family best symmetric (atlas_symmetry.axial_best_symmetric): D2 about the axis, on the
cylinder also the mirror z -> -z.
Recursive: in addition every facet rule of dimension >= 2 is itself boundary collocated (its edges again carry positive
rules of the required degree); the check uses the same facet tests one dimension lower.
"""
import itertools
import os
from functools import lru_cache
import numpy as np

TOL = 1e-12          # same as INSIDE_TOL in build_atlas.py
BOX = ("interval", "square", "cube", "tesseract")
NO_BOUNDARY = frozenset(("interval", "line_gauss", "plane_gauss", "space_gauss",
                         "hyperspace_gauss", "sphere", "torus", "sphere3"))
RECURSIVE = frozenset(("cube", "tetra", "tesseract", "pentatope"))


def facet_degree(dom, n):
    """Required degree of the facet rule for a volume rule of degree n: n on square and cube, 2p with p = floor((n + 1) / 2)
    on triangle and tetrahedron (diagonal-E SBP condition of Worku, Hicken, Zingg 2024), i.e. n + 1 for odd n."""
    if dom in ("triangle", "tetra", "pentatope"):
        return 2 * ((n + 1) // 2)
    return n


def edge_degree(n):
    """Degree of the Gauss-Lobatto rule on the edges of a face (m nodes are exact to 2m - 3, an odd number): n for odd n, n - 1 for even n."""
    return 2 * ((n + 1) // 2) - 1


def _real_array(values):
    """Return real data, including complex dtypes with exactly zero imaginary parts."""
    values = np.asarray(values)
    if np.iscomplexobj(values):
        if np.any(values.imag != 0):
            return None
        values = values.real
    return values


def nnls(A, b, maxiter=None):
    """Lawson-Hanson active-set solver for min |A x - b| subject to x >= 0 (NumPy with optional Numba)."""
    A, b = _real_array(A), _real_array(b)
    if A is None or b is None:
        raise ValueError("NNLS requires real-valued moment data")
    m, k = A.shape
    x = np.zeros(k)
    passive = np.zeros(k, bool)
    w = A.T @ (b - A @ x)
    it = 0
    maxiter = maxiter or 5 * k + 50
    scale = max(np.abs(A).max(), 1e-300)
    while (~passive).any() and w[~passive].max() > 1e-12 * scale * max(1.0, np.abs(b).max()) and it < maxiter:
        it += 1
        j = np.where(~passive)[0][np.argmax(w[~passive])]
        passive[j] = True
        while True:
            s = np.zeros(k)
            s[passive] = np.linalg.lstsq(A[:, passive], b, rcond=None)[0]
            if s[passive].min() > 0:
                break
            neg = passive & (s <= 0)
            alpha = np.min(x[neg] / (x[neg] - s[neg] + 1e-300))
            x = x + alpha * (s - x)
            passive &= x > 1e-14
            if not passive.any():
                break
        x = s
        w = A.T @ (b - A @ x)
    return x


def _jacobi(j, a, t):
    """Jacobi polynomial P_j^{(a,0)}(t) by the three-term recurrence (values for all j' <= j not needed)."""
    p0 = np.ones_like(t)
    if j == 0:
        return p0
    p1 = 0.5 * ((a + 2) * t + a)
    for k in range(2, j + 1):
        c = 2 * k + a
        a1 = 2 * k * (k + a) * (c - 2)
        a2 = (c - 1) * a * a
        a3 = (c - 2) * (c - 1) * c
        a4 = 2 * (k + a - 1) * (k - 1) * c
        p0, p1 = p1, ((a2 + a3 * t) * p1 - a4 * p0) / a1
    return p1


def _legendre(i, t):
    return np.polynomial.legendre.legval(t, [0] * i + [1])


def _facet_rows(deg, linear, z, rows, columns):
    """Generate each Jacobi row once, in the same (i,j) order as the facet moments."""
    start = 0
    for i in range(deg + 1):
        a = 2 * i + 1
        rows[start] = 1.0
        if i < deg:
            rows[start + 1] = 0.5 * ((a + 2) * z + a)
        for j in range(2, deg - i + 1):
            c = 2 * j + a
            a1 = 2 * j * (j + a) * (c - 2)
            a2 = (c - 1) * a * a
            a3 = (c - 2) * (c - 1) * c
            a4 = 2 * (j + a - 1) * (j - 1) * c
            for t in columns:
                rows[start + j, t] = ((a2 + a3 * z[t]) * rows[start + j - 1, t]
                                      - a4 * rows[start + j - 2, t]) / a1
        # Multiply only after the recurrence to preserve rounding near vertices.
        for j in range(deg - i + 1):
            for t in columns:
                rows[start + j, t] *= linear[i, t]
        start += deg - i + 1


@lru_cache(maxsize=1)
def _facet_kernel():
    """Load Numba only for substantial triangle faces."""
    if os.environ.get("CUBATURE_NO_NUMBA", "") not in ("", "0"):
        return None
    try:
        from numba import config, njit
    except ImportError:
        return None
    if config.DISABLE_JIT:
        return None
    return njit(cache=True)(_facet_rows)


def _basis(kind, k, deg, P):
    """Rows: orthogonal polynomials of degree <= deg at the points P (len x k); kind box on [-1,1]^k, simplex on the unit simplex."""
    rows = []
    if kind == "box":
        # Evaluate each Legendre factor once, then reuse it in all products.
        tables = [np.polynomial.legendre.legvander(P[:, j], deg).T for j in range(k)]
        for idx in itertools.product(range(deg + 1), repeat=k):
            if sum(idx) <= deg:
                rows.append(np.prod([tables[j][a] for j, a in enumerate(idx)], axis=0))
    elif k == 1:
        for i in range(deg + 1):
            rows.append(_legendre(i, 2 * P[:, 0] - 1))
    elif k == 3:
        # Lift the triangle Dubiner basis to each tetrahedral slice z=constant.
        z = P[:, 2]
        scale = 1 - z
        xy = P[:, :2] / np.where(scale > TOL, scale, 1)[:, None]
        triangle = _basis(kind, 2, deg, xy)
        row = 0
        for i in range(deg + 1):
            for j in range(deg + 1 - i):
                face = triangle[row] * scale ** (i + j)
                row += 1
                for l in range(deg + 1 - i - j):
                    rows.append(face * _jacobi(l, 2 * (i + j) + 2, 2 * z - 1))
    else:   # triangle, Dubiner basis on (a, b) with a, b >= 0, a + b <= 1
        a, b = P[:, 0], P[:, 1]
        den = 1 - b
        u = np.where(den > 1e-14, 2 * a / np.where(den > 1e-14, den, 1) - 1, 0.0)
        factors = np.array([_legendre(i, u) * den ** i for i in range(deg + 1)])
        table = np.empty(((deg + 1) * (deg + 2) // 2, len(P)))
        kernel = _facet_kernel() if table.size >= 32768 and P.dtype == np.float64 else None
        if kernel is None:
            _facet_rows(deg, factors, 2 * b - 1, table, (slice(None),))
        else:
            kernel(deg, factors, 2 * b - 1, table, np.arange(len(P)))
        return table
    return np.array(rows)


_ref = {}


def _norms_and_rhs(kind, k, deg):
    """Row scale (L2 norm on the facet) and the exact integrals (only the constant has one)."""
    key = (kind, k, deg)
    if key not in _ref:
        if k == 3:
            # Analytic squared norms avoid a large 3D reference tensor grid.
            norms = []
            for i in range(deg + 1):
                for j in range(deg + 1 - i):
                    for l in range(deg + 1 - i - j):
                        if kind == "box":
                            norms.append(8 / ((2*i+1)*(2*j+1)*(2*l+1)))
                        else:
                            norms.append(1 / ((2*i+1)*(2*i+2*j+2)*(2*i+2*j+2*l+3)))
            rhs = np.zeros(len(norms))
            rhs[0] = np.sqrt(norms[0])
            _ref[key] = (np.sqrt(norms), rhs)
            return _ref[key]
        m = 2 * deg + 3
        x, w = np.polynomial.legendre.leggauss(m)
        if kind == "box":
            Q = np.array(list(itertools.product(x, repeat=k)))
            W = np.prod(np.array(list(itertools.product(w, repeat=k))), axis=1)
        else:
            x01, w01 = (x + 1) / 2, w / 2
            if k == 1:
                Q, W = x01[:, None], w01
            else:
                Q = np.array([(xi, yj * (1 - xi)) for xi in x01 for yj in x01])
                W = np.array([wi * wj * (1 - xi) for xi, wi in zip(x01, w01) for wj in w01])
                Q = Q[:, ::-1] if False else Q
        B = _basis(kind, k, deg, Q)
        nrm = np.sqrt((B * B * W).sum(1))
        rhs = (B * W).sum(1) / nrm
        rhs[np.abs(rhs) < 1e-12 * np.abs(rhs).max()] = 0.0
        _ref[key] = (nrm, rhs)
    return _ref[key]


GRID_TOL = 1e-12
SPHERE_RADII = {"ball": (1.0,), "shell": (1.0, 0.5)}


def _sphere_monomials(deg, P):
    """x^a y^b z^c with c <= 1 and a + b + c <= deg: a basis of the polynomials of degree <= deg restricted to the sphere."""
    powers = [P[:, j] ** np.arange(deg + 1)[:, None] for j in range(3)]
    return np.array([powers[0][a] * powers[1][b] * powers[2][c]
                     for c in range(min(deg, 1) + 1) for b in range(deg + 1 - c) for a in range(deg + 1 - c - b)])


@lru_cache(maxsize=None)
def _sphere_reference(deg):
    """(T, rhs): T makes the monomials orthonormal on the unit sphere, rhs are the integrals of the orthonormal functions."""
    z, wz = np.polynomial.legendre.leggauss(deg + 1)
    phi = 2 * np.pi * np.arange(2 * deg + 2) / (2 * deg + 2)
    s = np.sqrt(1 - z * z)
    Q = np.stack([np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)), np.outer(z, np.ones(len(phi)))], -1).reshape(-1, 3)
    W = np.outer(wz, np.full(len(phi), 2 * np.pi / len(phi))).ravel()
    B = _sphere_monomials(deg, Q)
    U, sv, _ = np.linalg.svd(B * np.sqrt(W), full_matrices=False)
    T = (U / sv).T
    return T, T @ (B @ W)


def _sphere3_basis(deg, P):
    """L2-orthonormal real Hopf harmonics on S3, degree <= deg.

    In complex coordinates z1 = x+iy, z2 = z+iw, t = |z1|^2 is uniform
    on [0,1] under normalized surface measure and the two angles are independent
    uniform. Modes of angular orders a,b have Jacobi factor
    P_k^(b,a)(2t-1), with a+b+2k <= deg. Products span all polynomial
    restrictions since even radial powers reduce using |z1|^2+|z2|^2=1.
    """
    from scipy.special import eval_jacobi, gammaln

    z1 = P[:, 0] + 1j * P[:, 1]
    z2 = P[:, 2] + 1j * P[:, 3]
    t = np.clip(np.abs(z1)**2, 0, 1)
    # Powers of the complex Cartesian coordinates include the radial factors
    # and are well-defined even at either degenerate angular coordinate.
    modes1 = [z1**a for a in range(deg + 1)]
    modes2 = [z2**b for b in range(deg + 1)]
    area = 2*np.pi**2
    rows = []
    for a in range(deg + 1):
        m1 = [modes1[a].real] + ([modes1[a].imag] if a else [])
        for b in range(deg - a + 1):
            m2 = [modes2[b].real] + ([modes2[b].imag] if b else [])
            for k in range((deg - a - b)//2 + 1):
                log_norm = (gammaln(k+a+1)+gammaln(k+b+1)-gammaln(k+1)
                            -gammaln(k+a+b+1)-np.log(2*k+a+b+1))
                norm = np.sqrt(area*np.exp(log_norm)/(len(m1)*len(m2)))
                radial = eval_jacobi(k, b, a, 2*t-1)/norm
                rows.extend(radial*f*g for f in m1 for g in m2)
    return np.array(rows)


def _surface_quadrature(kind, deg):
    """Reference quadrature (points, weights) on a facet of the cylinder or cone, exact for products of two polynomials."""
    phi = 2 * np.pi * np.arange(2 * deg + 2) / (2 * deg + 2)
    wphi = np.full(len(phi), 2 * np.pi / len(phi))
    t, wt = np.polynomial.legendre.leggauss(deg + 2)
    if kind == "tube":                       # x^2 + y^2 = 1, |z| <= 1, coordinates (x, y, z)
        rad, z, wr = np.ones_like(t), t, wt
    else:
        rad, wr = (t + 1) / 2, wt / 2 * (t + 1) / 2                    # r in [0, 1] with r dr
        z = rad
        if kind == "mantle":                 # x^2 + y^2 = z^2, area element sqrt(2) z dz dphi
            wr = np.sqrt(2) * wr
    Q = np.stack([np.outer(rad, np.cos(phi)), np.outer(rad, np.sin(phi)), np.outer(z, np.ones(len(phi)))], -1).reshape(-1, 3)
    return (Q[:, :2] if kind == "disk" else Q), np.outer(wr, wphi).ravel()


def _surface_basis(kind, deg, P):
    """Orthogonal polynomials of degree <= deg restricted to the facet; the constant is first. With t = atan2(y, x):
    disk:   r^m P_k^(0,m)(2 r^2 - 1) cos/sin(m t), m + 2 k <= deg;
    tube:   P_j(z) cos/sin(m t), m + j <= deg (surface x^2 + y^2 = 1);
    mantle: z^m P_j^(0,2m+1)(2 z - 1) cos/sin(m t), m + j <= deg (surface x^2 + y^2 = z^2, measure z dz dt)."""
    r, t = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0])
    rows = []
    for m in range(deg + 1):
        angular = [np.cos(m * t)] + ([np.sin(m * t)] if m else [])
        if kind == "disk":
            radial = [r ** m * (-1) ** k * _jacobi(k, m, 1 - 2 * r * r) for k in range((deg - m) // 2 + 1)]
        elif kind == "tube":
            radial = [_legendre(j, P[:, 2]) for j in range(deg - m + 1)]
        else:
            z = P[:, 2]
            radial = [z ** m * (-1) ** j * _jacobi(j, 2 * m + 1, 1 - 2 * z) for j in range(deg - m + 1)]
        rows += [f * g for f in radial for g in angular]
    return np.array(rows)


@lru_cache(maxsize=None)
def _surface_reference(kind, deg):
    """(norms, rhs, area) of the kinds disk, tube and mantle: L2 norms of the basis and integrals of the normalised functions."""
    Q, W = _surface_quadrature(kind, deg)
    B = _surface_basis(kind, deg, Q)
    norms = np.sqrt((B * B) @ W)
    rhs = np.zeros(len(B))
    rhs[0] = norms[0]                    # every other function is orthogonal to the constant
    return norms, rhs, float(W.sum())


def _grid_axes(P):
    """The sorted distinct coordinates (one array per axis) when the rows of P are exactly the full product grid X x Y,
    else None."""
    P = _real_array(P)
    if P is None:
        return None
    keys = np.round(P / GRID_TOL).astype(np.int64)
    axes = [np.unique(keys[:, j]) for j in range(P.shape[1])]
    n = 1
    for a in axes:
        n *= len(a)
    if n != len(np.unique(keys, axis=0)) or n != len(P):
        return None
    out = []
    for j, a in enumerate(axes):
        vals = [P[keys[:, j] == v, j][0] for v in a]
        out.append(np.array(vals))
    return out


def has_positive_rule(P, kind, k, d, fast=True):
    """True if the points P carry a quadrature rule with strictly positive weights that is exact for all polynomials of degree <= d.

    Shortcut (fast=True): on a box with k >= 2 whose points are exactly a full product grid X1 x ... x Xk, positive rules
    on every Xi that are exact to degree d give the product rule, which is positive and exact to total degree d. If any
    one-dimensional test fails, the general computation below decides."""
    P = _real_array(P)
    if P is None or len(P) == 0:
        return False
    if fast and kind == "box" and k >= 2:
        axes = _grid_axes(P)
        if axes is not None and all(has_positive_rule(a[:, None], "box", 1, d, fast=False) for a in axes):
            return True
    if kind == "circle":
        angle = np.arange(1, d + 1)[:, None] * np.arctan2(P[:, 1], P[:, 0])
        A = np.vstack([np.full((1, len(P)), 1 / np.sqrt(2)), np.cos(angle), np.sin(angle)]) / np.sqrt(np.pi)
        rhs = np.zeros(2 * d + 1)
        rhs[0] = np.sqrt(2 * np.pi)
        volume = 2 * np.pi
    elif kind == "sphere":
        T, rhs = _sphere_reference(d)
        if len(P) < 2:
            return False
        A = T @ _sphere_monomials(d, P)
        volume = 4 * np.pi
    elif kind == "sphere3":
        # A positive degree-d rule gives the exact Gram matrix through
        # floor(d/2); its rank cannot exceed the number of trace nodes.
        half = d//2
        if len(P) < (half+1)*(half+2)*(2*half+3)//6:
            return False
        if P.shape[1] != 4 or np.max(np.abs(np.linalg.norm(P, axis=1)-1)) > TOL:
            return False
        A = _sphere3_basis(d, P)
        volume = 2*np.pi**2
        rhs = np.zeros(len(A))
        rhs[0] = np.sqrt(volume)
    elif kind in ("disk", "tube", "mantle"):
        norms, rhs, volume = _surface_reference(kind, d)
        A = _surface_basis(kind, d, P) / norms[:, None]
    else:
        nrm, rhs = _norms_and_rhs(kind, k, d)
        A = _basis(kind, k, d, P) / nrm[:, None]
        volume = rhs[0] / A[0, 0]                 # A[0] is the constant
    # weights >= eps (strictly positive): substitute w = eps + v with v >= 0
    eps = 1e-13 * volume / len(P)
    # For large facets, first try the unconstrained minimum-norm weights.
    # A strictly positive solution with the same residual bound is a witness.
    # Failure proves nothing, so keep the full nonnegative search as fallback.
    if len(P) >= 32:
        candidate = np.linalg.lstsq(A, rhs, rcond=None)[0]
        # Small negative roundoff is common near zero. Check all moments
        # again after projection, with exactly the same bound as below.
        candidate = np.maximum(candidate, eps)
        if np.abs(A @ candidate - rhs).max() < 1e-9 * max(1.0, np.abs(rhs).max()):
            return True
    x = nnls(A, rhs - eps * A.sum(1)) + eps
    return bool(np.abs(A @ x - rhs).max() < 1e-9 * max(1.0, np.abs(rhs).max()))


def facets(dom, X):
    """Point sets on the facets: coordinates inside the facet, kind and dimension of the facet."""
    d = X.shape[1]
    out = []
    if dom == "disk":
        return [X[np.abs(np.linalg.norm(X, axis=1) - 1) <= TOL]], "circle", 1
    if dom == "hyperball":
        return [X[np.abs(np.linalg.norm(X, axis=1) - 1) <= TOL]], "sphere3", 3
    if dom in SPHERE_RADII:
        r = np.linalg.norm(X, axis=1)
        return [X[np.abs(r - R) <= TOL] / R for R in SPHERE_RADII[dom]], "sphere", 2
    if dom in BOX:
        for i in range(d):
            for s in (-1.0, 1.0):
                out.append(np.delete(X[np.abs(X[:, i] - s) <= TOL], i, axis=1))
        return out, "box", d - 1
    lam = np.c_[X, 1 - X.sum(1)]
    for i in range(d + 1):
        L = np.delete(lam[lam[:, i] <= TOL], i, axis=1)
        out.append(L[:, :d - 1] if d > 1 else L[:, :0])
    return out, "simplex", d - 1


def prism_facets(X):
    """The five faces of the triangular prism as (points in face coordinates, kind): the triangles z = -1, 1 in (x, y) and
    the squares x = 0, y = 0, x + y = 1 in (2t - 1, z) with t the coordinate along the triangle edge."""
    out = [(X[np.abs(X[:, 2] - s) <= TOL][:, :2], "simplex") for s in (-1.0, 1.0)]
    for on, t in ((np.abs(X[:, 0]) <= TOL, X[:, 1]), (np.abs(X[:, 1]) <= TOL, X[:, 0]), (np.abs(1 - X[:, 0] - X[:, 1]) <= TOL, X[:, 0])):
        out.append((np.c_[2 * t[on] - 1, X[on, 2]], "box"))
    return out


def pyramid_facets(X):
    """Square base and four triangular faces in affine reference coordinates."""
    out = [(X[np.abs(X[:, 2]) <= TOL][:, :2], "box")]
    for axis in (0, 1):
        for sign in (-1, 1):
            P = X[np.abs(sign*X[:, axis]+X[:, 2]-1) <= TOL]
            z = P[:, 2]
            out.append((np.c_[(P[:, 1-axis]+1-z)/2, z], "simplex"))
    return out


def axial_facets(dom, X):
    """The facets of the cylinder and the cone as (points, kind): end disks in (x, y), curved surface in (x, y, z)."""
    r = np.hypot(X[:, 0], X[:, 1])
    ends = (-1.0, 1.0) if dom == "cylinder" else (1.0,)
    out = [(X[np.abs(X[:, 2] - s) <= TOL][:, :2], "disk") for s in ends]
    if dom == "cylinder":
        out.append((X[np.abs(r - 1) <= TOL], "tube"))
    else:
        out.append((X[np.abs(r - X[:, 2]) <= TOL], "mantle"))
    return out


def _distinct_facets(faces):
    """Reuse a completed check only for byte-identical ordered facet arrays.

    No sorting, approximate equality or symmetry assumption is involved.
    Keeping point order, dtype and shape fixed also preserves the numerical
    behaviour of the facet quadrature solver.
    """
    seen = set()
    for P in faces:
        key = (P.dtype.str, P.shape, P.tobytes())
        if key not in seen:
            seen.add(key)
            yield P


def facets_have_rules(dom, X, d):
    """Every facet of the domain carries a positive rule of degree d on the nodes that lie on it."""
    if dom == "pyramid":
        return all(has_positive_rule(P, kind, 2, facet_degree("triangle", d) if kind == "simplex" else d)
                   for P, kind in pyramid_facets(X))
    if dom == "prism":
        # triangles need the simplex degree 2 floor((d + 1) / 2), squares the volume degree d
        return all(has_positive_rule(P, kind, 2, facet_degree("triangle", d) if kind == "simplex" else d)
                   for P, kind in prism_facets(X))
    if dom in ("cylinder", "cone"):
        return all(has_positive_rule(P, kind, 2, d) for P, kind in axial_facets(dom, X))
    fs, kind, k = facets(dom, X)
    return all(has_positive_rule(P, kind, k, d) for P in _distinct_facets(fs))


def edges_of_faces_have_rules(dom, X, d):
    """3D: every edge of every face carries a positive rule of degree d (with the nodes of the face on that edge)."""
    fs, kind, k = facets(dom, X)
    sub = "square" if dom == "cube" else "triangle"
    return all(facets_have_rules(sub, P, d) for P in _distinct_facets(fs))


def flags_without_nodes(dom, symmetry):
    """Resolve the same flags without coordinates when the old test short-circuits.

    None means actual node/weight checks are still required. Axial symmetry
    must always be tested on the nodes, not inferred from the symmetry label.
    """
    if dom in NO_BOUNDARY:
        return None, None
    if dom in ("cylinder", "cone"):
        return None
    symmetric = symmetry == "full"
    if dom == "disk":
        # The group of the disk is infinite: even dihedral groups count.
        symmetric = symmetry[:1] == "d" and symmetry[1:].isdigit() and int(symmetry[1:]) % 2 == 0
    if not symmetric:
        return False, False if dom in RECURSIVE else None
    return None


def is_boundary_collocated(dom, X, W, n, symmetry):
    """None where the family does not exist (interval, sphere and unsupported round domains)."""
    flags = flags_without_nodes(dom, symmetry)
    if flags is not None:
        return flags[0]
    symmetric = True
    if dom in ("cylinder", "cone"):
        import atlas_symmetry
        symmetric = atlas_symmetry.axial_best_symmetric({"domain": dom, "nodes": X, "weights": W})
    return bool(symmetric and W.min() > 0 and facets_have_rules(dom, X, facet_degree(dom, n)))


def _recursive_after_boundary(dom, X, n, symmetry):
    """Check recursive traces after boundary collocation has already passed."""
    if dom in ("tesseract", "pentatope"):
        sub = "cube" if dom == "tesseract" else "tetra"
        degree = facet_degree(dom, n)
        # Volume weights restricted to a facet are not its quadrature weights.
        # Only positivity is needed here, since each trace solves for its own.
        return all(is_recursive(sub, P, np.ones(len(P)), degree, symmetry)
                   for P in _distinct_facets(facets(dom, X)[0]))
    V = np.array(list(itertools.product((-1.0, 1.0), repeat=3))) if dom == "cube" else np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    corners = all(np.abs(X - v).max(1).min() <= TOL for v in V)     # Gauss-Lobatto edges contain the vertices
    return bool(corners and edges_of_faces_have_rules(dom, X, edge_degree(facet_degree(dom, n))))


def is_recursive(dom, X, W, n, symmetry):
    """Check all lower-dimensional traces of a 3D or 4D collocated rule."""
    if dom not in RECURSIVE:
        return None
    return bool(is_boundary_collocated(dom, X, W, n, symmetry)
                and _recursive_after_boundary(dom, X, n, symmetry))


def boundary_flags(dom, X, W, n, symmetry):
    """Compute both flags, sharing the top-level facet quadrature test."""
    bc = is_boundary_collocated(dom, X, W, n, symmetry)
    rec = bool(bc and _recursive_after_boundary(dom, X, n, symmetry)) if dom in RECURSIVE else None
    return bc, rec


def has_corners(dom, X):
    """True if every vertex of the square or triangle is a node (the edges are Gauss-Lobatto rules)."""
    if dom == "square":
        V = np.array(list(itertools.product((-1.0, 1.0), repeat=2)))
    elif dom == "triangle":
        V = np.array([[0, 0], [1, 0], [0, 1.0]])
    else:
        return True
    return all(np.abs(X - v).max(1).min() <= TOL for v in V)
