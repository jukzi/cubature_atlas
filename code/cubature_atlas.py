"""Cubature atlas: search and certificate for cubature rules with positive weights.
Domains: interval [-1,1], square [-1,1]^2, cube [-1,1]^3,
         triangle (0,0)(1,0)(0,1), tetra (0,0,0)(1,0,0)(0,1,0)(0,0,1),
         pyramid 0 <= z <= 1, |x|, |y| <= 1-z,
         prism triangle (0,0)(1,0)(0,1) times z in [-1,1].
Needs only numpy and scipy."""
import os
import numpy as np
from atlas_kernels import compiled, legendre as legendre_tables
from itertools import product
from scipy.optimize import least_squares

DIM = {"interval": 1, "square": 2, "cube": 3, "triangle": 2, "tetra": 3, "pyramid": 3, "sphere": 3, "ball": 3, "shell": 3, "prism": 3, "disk": 2, "torus": 3, "cylinder": 3, "cone": 3, "tesseract": 4, "pentatope": 4, "hyperball": 4, "sphere3": 4}
VOL = {"interval": 2.0, "square": 4.0, "cube": 8.0, "triangle": 0.5, "tetra": 1 / 6, "pyramid": 4 / 3, "sphere": 4 * np.pi, "ball": 4 * np.pi / 3, "shell": 7 * np.pi / 6, "prism": 1.0, "disk": np.pi, "torus": 8 * np.pi ** 2, "cylinder": 2 * np.pi, "cone": np.pi / 3, "tesseract": 16.0, "pentatope": 1 / 24, "hyperball": np.pi**2 / 2, "sphere3": 2 * np.pi**2}
BOX = ("interval", "square", "cube", "tesseract")


def indices(name, p):
    """Multi-indices (i,j,k) with i+j+k <= p."""
    d = DIM[name]
    return [t for t in product(range(p + 1), repeat=d) if sum(t) <= p]


_INDEX_CACHE = {}


def cached_indices(name, p):
    """(list, array) of the multi-indices of indices(name, p), built once per (name, p); do not modify the result.  raw() is called once per block of points, and for the cube at degree 71 the list has 64,824 entries."""
    key = (name, p)
    if key not in _INDEX_CACHE:
        lst = indices(name, p)
        _INDEX_CACHE[key] = (lst, np.array(lst))
    return _INDEX_CACHE[key]


def legendre(p, x):
    return list(legendre_tables(x, p, derivative=False))


def homLegendre(p, x, s):
    """s^i * P_i((2x-s)/s), without dividing by s."""
    Q = [np.ones_like(x), 2 * x - s]
    for i in range(1, p):
        Q.append(((2 * i + 1) * (2 * x - s) * Q[i] - i * s * s * Q[i - 1]) / (i + 1))
    return Q[: p + 1]


def homJacobi(p, a, y, t):
    """t^j * P_j^(a,0)((2y-t)/t), without dividing by t."""
    R = [np.ones_like(y), (a + 2) * y - t]
    for m in range(1, p):
        an = 2 * (m + 1) * (m + a + 1) * (2 * m + a)
        R.append(((2 * m + a + 1) * (((2 * m + a + 2) * (2 * m + a)) * (2 * y - t) + a * a * t) * R[m]
                  - 2 * (m + a) * m * (2 * m + a + 2) * t * t * R[m - 1]) / an)
    return R[: p + 1]


def _box_products(tables, indices, out):
    for p in range(out.shape[0]):
        for k in range(out.shape[1]):
            value = tables[0, indices[k, 0], p]
            for c in range(1, indices.shape[1]):
                value *= tables[c, indices[k, c], p]
            out[p, k] = value


_box_products_fast = compiled(_box_products)


def raw(name, p, X):
    """Orthogonal polynomials (Legendre products, Dubiner basis), matrix (points x basis). X may be complex."""
    if name in ("hyperball", "sphere3"):
        raise NotImplementedError("native orthogonal basis for 4D radial domains is not yet available")
    idx, T = cached_indices(name, p)
    if (_NUMBA_PRODUCT is not None and name in ("triangle", "prism", "pyramid")
            and X.ndim == 2 and X.shape[1] == DIM[name] and X.dtype in (np.float64, np.complex128)
            and len(X) * len(idx) >= 1024):
        out = np.empty((len(X), len(idx)), dtype=X.dtype)
        _NUMBA_PRODUCT(p, X, T, out, name == "pyramid", bool(np.iscomplexobj(X)))
        return out
    if name in BOX:
        # one array operation per axis instead of one np.prod call per basis function (the same products in the same order, much faster for large degrees);
        # the output (points x basis) is filled in blocks of columns, so that the temporaries stay small (the cube at degree 71 has 64,824 columns)
        Ls = [legendre_tables(X[:, c], p, derivative=False) for c in range(X.shape[1])]
        out = np.empty((X.shape[0], len(idx)), dtype=np.result_type(*Ls))
        if _box_products_fast is not None and out.size >= 1024:
            _box_products_fast(np.stack(Ls), T, out)
            return out
        step = max(1, 4_000_000 // max(1, X.shape[0]))
        for a in range(0, len(idx), step):
            Tb = T[a:a + step]
            F = Ls[0][Tb[:, 0]]
            for c in range(1, len(Ls)):
                F = F * Ls[c][Tb[:, c]]
            out[:, a:a + step] = F.T
        return out
    if name == "triangle":
        x, y = X[:, 0], X[:, 1]
        Q = homLegendre(p, x, 1 - y)
        Rs = {i: homJacobi(p, 2 * i + 1, y, np.ones_like(y)) for i in range(p + 1)}
        return np.stack([Q[i] * Rs[i][j] for i, j in idx], 1)
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    if name == "prism":
        # triangle Dubiner basis in (x, y) times Legendre in z
        Q = homLegendre(p, x, 1 - y)
        Rs = {i: homJacobi(p, 2 * i + 1, y, np.ones_like(y)) for i in range(p + 1)}
        L = legendre(p, z)
        return np.stack([Q[i] * Rs[i][j] * L[k] for i, j, k in idx], axis=1)
    if name == "pyramid":
        # At height z each horizontal Legendre factor carries (1-z)^i.
        # The two factors squared and the Jacobian give Jacobi alpha.
        h = 1 - z
        A = homLegendre(p, (x + h)/2, h)
        B = homLegendre(p, (y + h)/2, h)
        J = [homJacobi(p-m, 2*m+2, z, np.ones_like(z)) for m in range(p+1)]
        return np.stack([A[i]*B[j]*J[i+j][k] for i, j, k in idx], axis=1)
    return _tetra_raw(p, x, y, z, idx)


def _tetra_raw_reference(p, x, y, z, idx):
    """Dubiner basis of the tetrahedron, one numpy vector operation per basis function (the original code; kept as the reference for tests)."""
    Q = homLegendre(p, x, 1 - y - z)
    # the recurrences depend only on i (R) and on i + j (P): one evaluation per value instead of one per basis function (same numbers, much faster for large degrees)
    Rc = {}
    Pc = {}
    out = []
    for i, j, k in idx:
        if i not in Rc:
            Rc[i] = homJacobi(p, 2 * i + 1, y, 1 - z)
        if i + j not in Pc:
            Pc[i + j] = homJacobi(p, 2 * (i + j) + 2, z, np.ones_like(z))
        out.append(Q[i] * Rc[i][j] * Pc[i + j][k])
    return np.stack(out, 1)


def _tetra_raw_vectorized(p, x, y, z, idx):
    """The same numbers as _tetra_raw_reference (bitwise), numpy only: the recurrences run for all i (or all i + j) at once, the basis is gathered
    in blocks of columns by three fancy-index products instead of a Python loop over the basis functions."""
    T = cached_indices("tetra", p)[1]
    npts = len(x)
    Q = np.stack(homLegendre(p, x, 1 - y - z))
    ar = np.arange(p + 1)

    def jacobi_all(a, yy, t):
        """homJacobi(p, a[m], yy, t) for every m at once: array (m, j, point); a is an integer column (p + 1, 1)."""
        R = np.empty((p + 1, p + 1, npts), dtype=np.result_type(yy, t))
        R[:, 0] = 1
        if p:
            R[:, 1] = (a + 2) * yy - t
        for m in range(1, p):
            an = 2 * (m + 1) * (m + a + 1) * (2 * m + a)
            R[:, m + 1] = ((2 * m + a + 1) * (((2 * m + a + 2) * (2 * m + a)) * (2 * yy - t) + a * a * t) * R[:, m]
                           - 2 * (m + a) * m * (2 * m + a + 2) * t * t * R[:, m - 1]) / an
        return R

    R = jacobi_all((2 * ar + 1)[:, None], y, 1 - z)
    P = jacobi_all((2 * ar + 2)[:, None], z, np.ones_like(z))
    out = np.empty((npts, len(idx)), dtype=np.result_type(Q, R, P))
    step = max(1, 4_000_000 // max(1, npts))
    for a0 in range(0, len(idx), step):
        Tb = T[a0:a0 + step]
        F = Q[Tb[:, 0]] * R[Tb[:, 0], Tb[:, 1]] * P[Tb[:, 0] + Tb[:, 1], Tb[:, 2]]
        out[:, a0:a0 + step] = F.T
    return out


_NUMBA_TETRA = None
_NUMBA_PRODUCT = None
if os.environ.get("CUBATURE_NO_NUMBA", "") in ("", "0"):
    try:
        import numba as _numba
        if _numba.config.DISABLE_JIT:
            raise ImportError("Numba disabled")

        @_numba.njit(cache=True, inline="always")
        def _quot(v, d, cplx):
            # numpy divides a complex array by an integer as v * (1 / d) (Smith's algorithm with a zero imaginary part); the same here, so that the complex step gives the same bits
            if cplx:
                return v * (1.0 / d)
            return v / d

        @_numba.njit(cache=True)
        def _jacobi_row(row, lim, a, yy, t, cplx):
            """row[j] = homJacobi(lim, a, yy, t)[j] for one point (same recurrence, same operation order)."""
            row[0] = 1
            if lim >= 1:
                row[1] = (a + 2) * yy - t
            for m in range(1, lim):
                an = 2 * (m + 1) * (m + a + 1) * (2 * m + a)
                row[m + 1] = _quot(((2 * m + a + 1) * (((2 * m + a + 2) * (2 * m + a)) * (2 * yy - t) + a * a * t) * row[m]
                                    - 2 * (m + a) * m * (2 * m + a + 2) * t * t * row[m - 1]), an, cplx)

        @_numba.njit(cache=True)
        def _legendre_row(row, n, x, scale, cplx):
            """Homogeneous Legendre factors without division at collapsed vertices."""
            row[0] = 1.0
            if n:
                row[1] = x
            for i in range(1, n):
                row[i + 1] = _quot((2 * i + 1) * x * row[i] - i * scale * scale * row[i - 1], i + 1, cplx)

        @_numba.njit(cache=True)
        def _product_kernel(n, points, indices, out, pyramid, cplx):
            """Reuse two 1D factors and a triangular Jacobi table across each output row."""
            first = np.empty(n + 1, dtype=out.dtype)
            second = np.empty(n + 1, dtype=out.dtype)
            jacobi = np.empty((n + 1, n + 1), dtype=out.dtype)
            for p in range(len(points)):
                x = points[p, 0]
                y = points[p, 1]
                if pyramid:
                    z = points[p, 2]
                    h = 1.0 - z
                    _legendre_row(first, n, 2 * ((x + h) / 2) - h, h, cplx)
                    _legendre_row(second, n, 2 * ((y + h) / 2) - h, h, cplx)
                    for m in range(n + 1):
                        _jacobi_row(jacobi[m], n - m, 2 * m + 2, z, 1.0, cplx)
                else:
                    _legendre_row(first, n, 2 * x - (1 - y), 1 - y, cplx)
                    if points.shape[1] == 3:
                        _legendre_row(second, n, points[p, 2], 1.0, cplx)
                    for m in range(n + 1):
                        _jacobi_row(jacobi[m], n - m, 2 * m + 1, y, 1.0, cplx)
                for col in range(len(indices)):
                    i = indices[col, 0]
                    j = indices[col, 1]
                    if pyramid:
                        out[p, col] = first[i] * second[j] * jacobi[i + j, indices[col, 2]]
                    else:
                        value = first[i] * jacobi[i, j]
                        if points.shape[1] == 3:
                            value *= second[indices[col, 2]]
                        out[p, col] = value

        _NUMBA_PRODUCT = _product_kernel

        @_numba.njit(cache=True)
        def _tetra_kernel(n, x, y, z, T, out, cplx):
            """One pass per point: Q[i], R[i][j] and P[m][k] by the recurrences of homLegendre/homJacobi, then the products Q[i] * R[i][j] * P[i + j][k]."""
            Q = np.empty(n + 1, dtype=out.dtype)
            R = np.empty((n + 1, n + 1), dtype=out.dtype)
            P = np.empty((n + 1, n + 1), dtype=out.dtype)
            for p in range(x.shape[0]):
                xp, yp, zp = x[p], y[p], z[p]
                s = 1 - yp - zp
                Q[0] = 1
                if n:
                    Q[1] = 2 * xp - s
                for i in range(1, n):
                    Q[i + 1] = _quot((2 * i + 1) * (2 * xp - s) * Q[i] - i * s * s * Q[i - 1], i + 1, cplx)
                one = 1 + 0 * zp
                for i in range(n + 1):
                    _jacobi_row(R[i], n - i, 2 * i + 1, yp, 1 - zp, cplx)   # only j <= n - i is used
                    _jacobi_row(P[i], n - i, 2 * i + 2, zp, one, cplx)      # only k <= n - m is used
                for c in range(T.shape[0]):
                    i = T[c, 0]
                    out[p, c] = Q[i] * R[i, T[c, 1]] * P[i + T[c, 1], T[c, 2]]

        _NUMBA_TETRA = _tetra_kernel
    except ImportError:
        pass


def _tetra_raw(p, x, y, z, idx):
    """Dubiner basis of the tetrahedron (points x basis): numba kernel if numba is installed (and CUBATURE_NO_NUMBA is not set), else vectorised numpy for real points and the original loop for complex ones;
    both give the numbers of _tetra_raw_reference."""
    if _NUMBA_TETRA is not None:
        T = cached_indices("tetra", p)[1]
        dt = np.result_type(x, y, z, float)
        out = np.empty((len(x), len(idx)), dtype=dt)
        _NUMBA_TETRA(p, np.ascontiguousarray(x, dtype=dt), np.ascontiguousarray(y, dtype=dt), np.ascontiguousarray(z, dtype=dt), T, out, bool(np.iscomplexobj(out)))
        return out
    if np.iscomplexobj(x) or np.iscomplexobj(y) or np.iscomplexobj(z):
        # the vectorised version is slower than the loop for the complex step (measured at degree 50), so there the original code stays
        return _tetra_raw_reference(p, x, y, z, idx)
    return _tetra_raw_vectorized(p, x, y, z, idx)


def reference_rule(name, m):
    """Tensor Gauss rule (Duffy map for simplices), exact up to degree 2m-3."""
    g, w = np.polynomial.legendre.leggauss(m)
    if name in BOX:
        d = DIM[name]
        pts = np.array(list(product(g, repeat=d)))
        wt = np.prod(np.array(list(product(w, repeat=d))), axis=1)
        return pts, wt
    u, wu = (g + 1) / 2, w / 2
    if name in ("sphere3", "hyperball"):
        # Hopf coordinates: t uniform on [0,1], two independent uniform
        # angles. The S^3 area element is 1/2 dt dtheta dphi. The t-rule
        # is exact on the surviving even powers; odd powers cancel angularly.
        theta = 2*np.pi*np.arange(2*m)/ (2*m)
        t, a, b = np.meshgrid(u, theta, theta, indexing="ij")
        X = np.stack([np.sqrt(t)*np.cos(a), np.sqrt(t)*np.sin(a),
                      np.sqrt(1-t)*np.cos(b), np.sqrt(1-t)*np.sin(b)],axis=-1).reshape(-1,4)
        W = np.repeat(wu,(2*m)**2)/(2*m)**2
        if name == "sphere3":
            return X, W*VOL[name]
        # With s=r^2, normalized B^4 radial measure is 2s ds.
        from scipy.special import roots_jacobi
        z, wz = roots_jacobi(m,0,1)
        radii = np.sqrt((z+1)/2)
        return (radii[:,None,None]*X[None,:,:]).reshape(-1,4), (wz[:,None]*W[None,:]).ravel()*VOL[name]/2
    if name == "triangle":
        P = np.array(list(product(u, u))); W = np.array(list(product(wu, wu)))
        return np.c_[P[:, 0] * (1 - P[:, 1]), P[:, 1]], W[:, 0] * W[:, 1] * (1 - P[:, 1])
    P = np.array(list(product(u, u, u))); W = np.array(list(product(wu, wu, wu)))
    if name == "prism":
        # triangle collapsed in the first two parameters, z = 2 u - 1; the weights of z sum to 1 (length 2 times 1/2)
        return np.c_[P[:, 0] * (1 - P[:, 1]), P[:, 1], 2 * P[:, 2] - 1], 2 * W.prod(1) * (1 - P[:, 1])
    if name == "pyramid":
        return duffy(name, P), W.prod(1) * 4 * (1-P[:, 2])**2
    a, b, c = P.T
    return np.c_[a * (1 - b) * (1 - c), b * (1 - c), c], W.prod(1) * (1 - b) * (1 - c) ** 2


class Basis:
    """Orthonormal basis phi_k and targets T_k = integral of phi_k."""
    def __init__(self, name, n, check_ortho=True):
        # check_ortho=False skips the Gram matrix (basis size squared: several GB for the large rules) and the orthogonality test
        self.name, self.n, self.idx = name, n, indices(name, n)
        pts, wt = (None, None) if (name in BOX and not check_ortho) else reference_rule(name, n + 4)
        # blockwise (memory: the full points x basis matrix can reach several GB for the cube at degree 30)
        chunk = max(1, 2_000_000 // max(1, len(self.idx)))
        sq = np.zeros(len(self.idx)); T = np.zeros(len(self.idx)); G = np.zeros((len(self.idx), len(self.idx))) if check_ortho else None
        if name in BOX and not check_ortho:
            # the reference rule is a tensor grid and the basis a product of Legendre polynomials, so the sums over the grid factorise into one-dimensional sums: sum_g w_g phi_k(g)^2 = prod_c s2[k_c] and sum_g w_g phi_k(g) = prod_c s1[k_c] (same values up to rounding, without the points x basis matrix)
            g1, w1 = np.polynomial.legendre.leggauss(n + 4)
            L1 = legendre_tables(g1, n, derivative=False)
            s2 = (L1 * L1 * w1).sum(1)
            s1 = (L1 * w1).sum(1)
            Tidx = cached_indices(name, n)[1]
            sq = np.prod(s2[Tidx], axis=1)
            T = np.prod(s1[Tidx], axis=1)
        else:
            for a in range(0, len(pts), chunk):
                B = raw(name, n, pts[a:a + chunk]); w = wt[a:a + chunk]
                sq += (B * B * w[:, None]).sum(0); T += (B * w[:, None]).sum(0)
                if check_ortho:
                    G += B.T @ (B * w[:, None])
        self.scale = 1 / np.sqrt(sq)
        self.T = T * self.scale
        self.ortho = np.abs(G * self.scale[:, None] * self.scale[None, :] - np.eye(len(self.idx))).max() if check_ortho else float("nan")
        self.parity = np.array([sum(t) % 2 for t in self.idx])

    def __call__(self, X):
        return raw(self.name, self.n, X) * self.scale


def residual(B, X, W, sym=False):
    """Moment residual sum_i w_i phi_k(x_i) - T_k."""
    K = len(B.idx)
    if B.name in BOX and len(X) * K > 8_000_000 and X.shape[1] in (2, 3) and not np.iscomplexobj(X):
        # large box rule: the moments are sums of products of one-dimensional Legendre values, so they are computed as matrix products over the (n+1)^d array of moments
        # (about 1e10 operations for the cube at degree 71 instead of building the 1e9 x 3 entries of the points x basis matrix) and then picked by multi-index
        n = B.n
        Ls = [legendre_tables(X[:, c], n, derivative=False) for c in range(X.shape[1])]
        step = 4000
        R = 0
        for a in range(0, len(X), step):
            sl = slice(a, a + step)
            if X.shape[1] == 3:
                A = (Ls[0][:, None, sl] * Ls[1][None, :, sl]).reshape((n + 1) ** 2, -1)
                R = R + A @ (Ls[2][:, sl] * W[sl]).T
            else:
                R = R + Ls[0][:, sl] @ (Ls[1][:, sl] * W[sl]).T
        T = cached_indices(B.name, n)[1]
        if X.shape[1] == 3:
            m = R.reshape(n + 1, n + 1, n + 1)[T[:, 0], T[:, 1], T[:, 2]]
        else:
            m = R[T[:, 0], T[:, 1]]
        r = m * B.scale - B.T
        return r[B.parity == 0] if sym else r
    # blocks of points: the matrix (points x basis) of a large rule takes many GB (cube degree 71: 15,871 x 64,824 doubles = 8 GB); a rule that fits into one block is evaluated as before
    block = max(1, 8_000_000 // max(1, K))
    if len(X) <= block:
        r = B(X).T @ W - B.T
    else:
        r = -B.T.copy()
        for a in range(0, len(X), block):
            r += B(X[a:a + block]).T @ W[a:a + block]
    return r[B.parity == 0] if sym else r


def jacobian(B, X, W, sym=False):
    """Jacobian via complex step: columns = coordinates of all points, then weights."""
    N, d = X.shape
    Phi = B(X)
    J = np.empty((Phi.shape[1], N * d + N))
    for c in range(d):
        Xc = X.astype(complex); Xc[:, c] += 1e-30j
        J[:, c:N * d:d] = (B(Xc).imag / 1e-30 * W[:, None]).T
    J[:, N * d:] = Phi.T
    return J


def duffy(name, Q):
    if name in ("hyperball", "sphere3"):
        raise NotImplementedError("use a dedicated constrained radial solver")
    if name in BOX:
        return Q
    if name == "triangle":
        return np.c_[Q[:, 0] * (1 - Q[:, 1]), Q[:, 1]]
    if name == "pyramid":
        return np.c_[(2*Q[:, :2]-1)*(1-Q[:, 2:3]), Q[:, 2]]
    if name == "prism":
        return np.c_[Q[:, 0] * (1 - Q[:, 1]), Q[:, 1], 2 * Q[:, 2] - 1]
    a, b, c = Q.T
    return np.c_[a * (1 - b) * (1 - c), b * (1 - c), c]


def search(name, p, N, tries=50, seed=0, tol=1e-26):
    """Random start + bounded least squares (trf).
    Parameters: points in [-1,1]^d or Duffy parameters in [0,1]^d, weights >= 0."""
    B, d, rng = Basis(name, p), DIM[name], np.random.default_rng(seed)
    lo, hi = (-1.0, 1.0) if name in BOX else (0.0, 1.0)

    def res(x):
        return residual(B, duffy(name, x[:N * d].reshape(N, d)), x[N * d:])

    for _ in range(tries):
        x0 = np.r_[rng.uniform(lo, hi, N * d), np.full(N, VOL[name] / N)]
        r = least_squares(res, x0, bounds=(np.r_[np.full(N * d, lo), np.zeros(N)], np.r_[np.full(N * d, hi), np.full(N, np.inf)]),
                          xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=300)
        if 2 * r.cost < tol:
            return duffy(name, r.x[:N * d].reshape(N, d)), r.x[N * d:]
    return None


def margin(name, X):
    """Distance of the points to the domain boundary (negative = outside)."""
    if name in ("hyperball", "ball", "disk"):
        return 1 - np.linalg.norm(X, axis=1).max()
    if name == "shell":
        r = np.linalg.norm(X, axis=1)
        return min(1 - r.max(), r.min() - 0.5)
    if name == "cylinder":
        return min(1 - np.hypot(X[:, 0], X[:, 1]).max(), (1 - np.abs(X[:, 2])).min())
    if name == "cone":
        return min((X[:, 2] - np.hypot(X[:, 0], X[:, 1])).min(), (1 - X[:, 2]).min())
    if name == "torus":
        return -np.abs(np.sqrt((np.hypot(X[:, 0], X[:, 1]) - 2.0) ** 2 + X[:, 2] ** 2) - 1.0).max()
    if name in ("sphere3", "sphere"):
        return -np.abs(np.linalg.norm(X, axis=1)-1).max()
    if name in BOX:
        return (1 - np.abs(X)).min()
    if name == "pyramid":
        return min(X[:, 2].min(), (1-X[:, 2]-abs(X[:, :2]).max(1)).min())
    if name == "prism":
        return min(np.c_[X[:, :2], 1 - X[:, :2].sum(1)].min(), (1 - np.abs(X[:, 2])).min())
    return np.c_[X, 1 - X.sum(1)].min()


def split_symmetric(X, W, tol=1e-8):
    """Detect a centrally symmetric rule: pairs (p,-p) with equal weight plus optional centre.
    Returns (P, w, wc) with wc=None without centre, or None if the rule is not symmetric."""
    used = np.zeros(len(X), bool); P, w, wc = [], [], None
    for i in range(len(X)):
        if used[i]:
            continue
        if np.abs(X[i]).max() < tol:
            used[i] = True; wc = W[i]; continue
        dist = np.abs(X + X[i]).max(1); dist[used] = 9; dist[i] = 9
        j = int(np.argmin(dist))
        if dist[j] > tol or abs(W[j] - W[i]) > tol:
            return None
        used[i] = used[j] = True; P.append(X[i]); w.append(W[i])
    return np.array(P).reshape(-1, X.shape[1]), np.array(w), wc


class System:
    """Moment system F(x)=0 with parameter vector x (points, weights[, centre weight]).
    sym=True: only pairs +-p (even moments); otherwise all points (all moments)."""
    def __init__(self, B, d, sym, center):
        self.B, self.d, self.sym, self.center = B, d, sym, center
        self.rows = (B.parity == 0) if sym else np.ones(len(B.T), bool)
        self.f = 2.0 if sym else 1.0

    def unpack(self, x):
        d = self.d; nc = 1 if self.center else 0
        N = (len(x) - nc) // (d + 1)
        return x[:N * d].reshape(N, d), x[N * d:N * d + N], (x[-1] if nc else 0.0)

    def F(self, x):
        P, w, wc = self.unpack(x)
        r = self.f * (self.B(P).T @ w) - self.B.T
        if self.center:
            r = r + wc * self.B(np.zeros((1, self.d))).ravel()
        return r[self.rows]

    def J(self, x):
        P, w, wc = self.unpack(x); N, d = P.shape
        Phi = self.B(P)
        J = np.empty((len(self.B.T), len(x)))
        for c in range(d):
            Pc = P.astype(complex); Pc[:, c] += 1e-30j
            J[:, c:N * d:d] = (self.B(Pc).imag / 1e-30 * (self.f * w)[:, None]).T
        J[:, N * d:N * d + N] = self.f * Phi.T
        if self.center:
            J[:, -1] = self.B(np.zeros((1, d))).ravel()
        return J[self.rows]


def certificate(name, p, X, W, factor=2.0, seed=0):
    """Newton-Kantorovich certificate (Ben-Israel) for the underdetermined system F(x)=0.
    s = smallest singular value of J(x0) (full row rank), eta = |J^+ F(x0)|, L = Lipschitz constant of J.
    If h = L*eta/s^2 <= 1/2, an exact solution x* exists with |x* - x0| <= 2*eta.
    L is estimated from differences of J in 40 random directions and multiplied by `factor`
    (floating-point certificate, not an interval proof). Also reports whether the ball around x0
    keeps all weights positive and all points inside the domain."""
    B, d = Basis(name, p), DIM[name]
    sp = split_symmetric(X, W) if name in BOX else None
    if sp is not None:
        P, w, wc = sp
        S = System(B, d, True, wc is not None)
        x0 = np.r_[P.ravel(), w] if wc is None else np.r_[P.ravel(), w, wc]
        wmin = min(list(w) + ([wc] if wc is not None else []))
        mg = margin(name, np.vstack([P, -P])) if len(P) else 1.0
    else:
        S = System(B, d, False, False)
        x0 = np.r_[X.ravel(), W]; wmin = W.min(); mg = margin(name, X)
    F0 = S.F(x0); J0 = S.J(x0)
    sv = np.linalg.svd(J0, compute_uv=False)
    rank_ok = J0.shape[0] <= J0.shape[1] and sv[-1] > 1e-9 * sv[0]
    out = dict(M=J0.shape[0], p=J0.shape[1], sym=sp is not None, resid=float(np.abs(F0).max()),
               sigma=float(sv[-1]), cond=float(sv[0] / sv[-1]), rank_ok=bool(rank_ok), wmin=float(wmin), margin=float(mg))
    if not rank_ok:
        out.update(h=float("inf"), radius=float("inf"), certified=False, inside=False); return out
    eta = float(np.linalg.norm(np.linalg.lstsq(J0, F0, rcond=None)[0]))
    rng = np.random.default_rng(seed); rho = 1e-5; L = 0.0
    for _ in range(40):
        u = rng.normal(size=len(x0)); u /= np.linalg.norm(u)
        L = max(L, np.linalg.norm(S.J(x0 + rho * u) - J0, 2) / rho)
    L *= factor
    h = L * eta / sv[-1] ** 2
    r = 2 * eta
    out.update(eta=eta, L=float(L), h=float(h), radius=float(r), certified=bool(h <= 0.5),
               inside=bool(h <= 0.5 and wmin > r and mg > r))
    return out
