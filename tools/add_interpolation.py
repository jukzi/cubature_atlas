#!/usr/bin/env python3
"""Add numerical polynomial reconstruction degree and conditioning to proved rules.

Run from the repo: python tools/add_interpolation.py --report interpolation.jsonl
Preview: python tools/add_interpolation.py --dry-run --limit 10
Domain subset: python tools/add_interpolation.py --domain disk sphere
Retry: python tools/add_interpolation.py --retry-report interpolation.jsonl --report interpolation.jsonl

No quadrature weights enter the matrix. The largest complete numerically
full-rank space (dim <= nodes) is used; rectangular matrices describe
least-squares reconstruction, not arbitrary-data interpolation. This is a
float64 SVD measurement, not an interval proof: a singular value <=
N*eps*sigma_max is treated as rank deficient. For sphere and hypersphere,
the basis consists of intrinsic harmonic restrictions of the ambient
polynomials, evaluated on normalized rounded node directions.

The script processes the smallest rules first, uses dense or streaming QR
and SVD, and exploits only exact reflection/permutation closure of the
stored node set. The default workspace is half free physical RAM. It does
not substitute approximate condition numbers if the workspace is too
large. Such rules are flagged for retry on a larger computer. Existing
metadata is skipped unless --force is used; successful rules are saved
individually and Ctrl+C safely leaves prior progress intact.

Runtime on a 9.7 GiB CPU-only machine with two BLAS threads: 385-node
interval ~0.03 s, 458-node disk ~0.04 s, 890-node sphere ~0.16 s,
3960-node square ~12 s, 4366-node triangle ~17 s, 6087-node ball ~171 s
(before symmetry block reduction). The full atlas takes hours;
large asymmetrical 3D rules may require considerably more RAM.
"""
import argparse
import hashlib
from functools import lru_cache
import itertools
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import time

import numpy as np
from scipy import linalg, special

from rule_io import content_sha, points_of

DIM = {'interval': 1, 'triangle': 2, 'square': 2, 'disk': 2,
       'tetra': 3, 'cube': 3, 'pyramid': 3, 'prism': 3, 'sphere': 3,
       'ball': 3, 'pentatope': 4, 'tesseract': 4, 'hyperball': 4,
       'hypersphere': 4, 'sphere3': 4, 'shell': 3, 'torus': 3,
       'cylinder': 3, 'cone': 3,
       'line_gauss': 1, 'plane_gauss': 2, 'space_gauss': 3, 'hyperspace_gauss': 4}
BOX = {'interval', 'square', 'cube', 'tesseract'}
HERMITE = {'line_gauss', 'plane_gauss', 'space_gauss', 'hyperspace_gauss'}   # R^d with the weight exp(-|x|^2)
SIMPLEX = {'triangle', 'tetra', 'pentatope'}
SURFACE = {'sphere', 'sphere3', 'hypersphere'}
RADIAL = {'disk', 'ball', 'hyperball'} | SURFACE
GENERAL = {'shell', 'torus', 'cylinder', 'cone'}


class Unavailable(Exception):
    """No defensible numerical result within the available resources."""


def space_dimension(domain, degree):
    d = DIM[domain]
    count = math.comb(degree + d, d)
    if domain in SURFACE and degree >= 2:
        count -= math.comb(degree + d - 2, d)
    if domain == 'torus' and degree >= 4:
        # The ring torus is the degree-four algebraic surface; eliminate z^4.
        count -= math.comb(degree - 1, 3)
    return count


def dimension_cap(domain, nodes):
    if nodes < 1:
        raise ValueError('empty rule')
    high = 1
    while space_dimension(domain, high) <= nodes:
        high *= 2
    low = 0
    while high - low > 1:
        mid = (low + high) // 2
        if space_dimension(domain, mid) <= nodes:
            low = mid
        else:
            high = mid
    return low


def compositions(total, d):
    if d == 1:
        yield (total,)
    else:
        for i in range(total + 1):
            for tail in compositions(total-i, d-1):
                yield (i,) + tail


def indices(degree, d):
    for total in range(degree + 1):
        yield from compositions(total, d)


def hom_jacobi(n, alpha, t, h):
    """h^j P_j^(alpha,0)(t/h), no division on a collapsed face."""
    a = [np.ones_like(t)]
    if n:
        a.append(((alpha+2)*t + alpha*h)/2)
    for j in range(1, n):
        b = 2*j + alpha
        a.append(((b+1)*((b+2)*b*t + alpha**2*h)*a[-1]
                   - 2*(j+alpha)*j*(b+2)*h*h*a[-2])
                 / (2*(j+1)*(j+alpha+1)*b))
    return a


def selected_indices(degree, d, columns):
    if columns is None:
        return list(indices(degree, d))
    wanted = set(columns)
    return [idx for col, idx in enumerate(indices(degree, d)) if col in wanted]


def box_basis(domain, degree, x, columns=None):
    tabs = [np.polynomial.legendre.legvander(c, degree)
            * np.sqrt((2*np.arange(degree+1)+1)/2) for c in x.T]
    idxs = selected_indices(degree, x.shape[1], columns)
    B = np.empty((len(x), len(idxs)), order='F')
    for col, idx in enumerate(idxs):
        v = np.ones(len(x))
        for axis, k in enumerate(idx):
            v *= tabs[axis][:, k]
        B[:, col] = v
    return B


def hermite_basis(domain, degree, x, columns=None):
    """Tensor products of the orthonormal Hermite polynomials (weight exp(-x^2))."""
    tabs = []
    for c in x.T:
        t = np.empty((len(c), degree + 1))
        t[:, 0] = math.pi ** -0.25
        if degree:
            t[:, 1] = math.sqrt(2) * c * t[:, 0]
        for k in range(1, degree):
            t[:, k + 1] = math.sqrt(2 / (k + 1)) * c * t[:, k] - math.sqrt(k / (k + 1)) * t[:, k - 1]
        tabs.append(t)
    idxs = selected_indices(degree, x.shape[1], columns)
    B = np.empty((len(x), len(idxs)), order='F')
    for col, idx in enumerate(idxs):
        v = np.ones(len(x))
        for axis, k in enumerate(idx):
            v *= tabs[axis][:, k]
        B[:, col] = v
    return B


def collapsed_basis(domain, degree, x, columns=None, swapped=False):
    """Analytically normalized Dubiner/simplex, prism or pyramid basis."""
    d = x.shape[1]
    idxs = selected_indices(degree, d, columns)
    B = np.empty((len(x), len(idxs)), order='F')
    if domain == 'pyramid':
        h = 1-x[:, 2]
        ax, ay = (hom_jacobi(degree, 0, c, h) for c in x[:, :2].T)
        z = [hom_jacobi(degree-i, 2*i+2, 2*x[:, 2]-1,
                        np.ones(len(x))) for i in range(degree+1)]
        for col, (i,j,k) in enumerate(idxs):
            B[:, col] = ax[i]*ay[j]*z[i+j][k]*math.sqrt(
                (2*i+1)*(2*j+1)*(2*(i+j+k)+3)/4)
        return B
    sdim = 2 if domain == 'prism' else d
    if swapped:
        # Reorder barycentric coordinates so x and y are the first segment
        # endpoints, making exchange x<->y act by (-1)^i. Evaluate that
        # segment directly rather than subtracting a reconstructed coordinate.
        pair_h = x[:,0]+x[:,1]
        pair_t = x[:,0]-x[:,1]
        x = x.copy()
        x[:,1] = 1-pair_h-np.sum(x[:,2:sdim],axis=1)
    cache = {}
    for axis in range(sdim):
        h = 1-np.sum(x[:, axis+1:sdim], axis=1)
        t = 2*x[:, axis]-h
        if axis == 0 and swapped:
            h,t = pair_h,pair_t
        for prev in range(degree+1 if axis else 1):
            cache[axis, prev] = hom_jacobi(degree-prev, 2*prev+axis, t, h)
    if domain == 'prism':
        z = np.polynomial.legendre.legvander(x[:, 2], degree)
    for col, idx in enumerate(idxs):
        v = np.ones(len(x))
        prev = 0
        for axis, k in enumerate(idx[:sdim]):
            v *= cache[axis, prev][k]
            prev += k
            v *= math.sqrt(2*prev+axis+1)
        if domain == 'prism':
            k = idx[2]
            v *= z[:, k]*math.sqrt((2*k+1)/2)
        B[:, col] = v
    return B


def solid_harmonics(degree, x):
    """Real homogeneous solid harmonics, L2-orthonormal on the unit sphere.

    The d-dimensional harmonics of degree l are obtained from lower-dimensional
    harmonics of degree m and a normalized homogeneous Gegenbauer of degree l-m.
    Polynomial forms avoid division at poles and at the origin.
    """
    n, d = x.shape
    if d == 2:
        out = [[np.full(n, 1/math.sqrt(2*math.pi))]]
        z = x[:, 0] + 1j*x[:, 1]
        power = np.ones(n, dtype=complex)
        for l in range(1, degree+1):
            power *= z
            out.append([power.real.copy()/math.sqrt(math.pi),
                        power.imag.copy()/math.sqrt(math.pi)])
        return out
    lower = solid_harmonics(degree, x[:, :-1])
    radius2 = np.sum(x*x, axis=1)
    t = x[:, -1]
    out = [[] for _ in range(degree+1)]
    for m in range(degree+1):
        alpha = m+(d-2)/2
        # The normalization integral is the Gegenbauer square norm
        # with weight (1-t^2)^(alpha-1/2), times the lower sphere norm.
        c0 = np.ones(n)
        c1 = 2*alpha*t
        for k in range(degree-m+1):
            if k == 0:
                c = c0
            elif k == 1:
                c = c1
            else:
                c = (2*(k-1+alpha)*t*c1 -
                     (k+2*alpha-2)*radius2*c0)/k
                c0, c1 = c1, c
            log_norm = (math.log(math.pi)+(1-2*alpha)*math.log(2)
                        +special.gammaln(k+2*alpha)-special.gammaln(k+1)
                        -math.log(k+alpha)-2*special.gammaln(alpha))
            c = c*math.exp(-0.5*log_norm)
            out[m+k].extend([c*h for h in lower[m]])
    return out


def radial_basis(domain, degree, x, columns=None):
    # The surface domains are intrinsic polynomial restrictions. Published
    # Cartesian coordinates are rounded; normalize to the sphere itself.
    if domain in SURFACE:
        r = np.linalg.norm(x, axis=1)
        if np.any(np.abs(r-1) > 1e-8):
            raise ValueError('surface node is not on the unit sphere')
        harmonics = solid_harmonics(degree, x/r[:, None])
        flat = list(itertools.chain.from_iterable(harmonics))
        if columns is not None:
            flat = [flat[col] for col in columns]
        return np.asfortranarray(np.column_stack(flat))
    harmonics = solid_harmonics(degree, x)
    r2 = np.sum(x*x, axis=1)
    d = x.shape[1]
    wanted = None if columns is None else set(columns)
    B = np.empty((len(x), space_dimension(domain, degree) if wanted is None else len(wanted)), order='F')
    col = out = 0
    for total in range(degree+1):
        for k in range(total//2+1):
            l = total-2*k
            radial = special.eval_jacobi(k, 0, l+d/2-1, 2*r2-1)
            radial *= math.sqrt(2*(2*k+l+d/2))
            for h in harmonics[l]:
                if wanted is None or col in wanted:
                    B[:, out] = radial*h
                    out += 1
                col += 1
    return B


def cone_basis(degree, x):
    """Homogenized disk basis times the correctly weighted vertical Jacobi.

    In the cone (x,y) = z*(u,v). A degree-l disk basis polynomial is
    homogenized by z^l, including at the apex. The volume Jacobian z^2
    then leaves the vertical Jacobi weight z^(2*l+2).
    """
    z = x[:,2]
    z2 = z*z
    r2 = np.sum(x[:,:2]**2,axis=1)
    harmonics = solid_harmonics(degree,x[:,:2])
    B = np.empty((len(x),space_dimension('cone',degree)),order='F')
    col = 0
    for l in range(degree+1):
        nv = degree-l+1
        vertical = np.column_stack([
            special.eval_jacobi(j,0,2*l+2,2*z-1)*math.sqrt(2*j+2*l+3)
            for j in range(nv)
        ])
        for k in range(l//2+1):
            h = l-2*k
            # z^(2*k) P_k^(0,h)(2*r^2/z^2-1), with no division by z.
            radial = hom_jacobi(k,h,z2-2*r2,z2)[-1]
            radial *= (-1)**k*math.sqrt(2*(2*k+h+1))
            for harmonic in harmonics[h]:
                B[:,col:col+nv] = (radial*harmonic)[:,None]*vertical
                col += nv
    assert col == B.shape[1]
    return B


def cylinder_basis(degree, x):
    """Product of normalized disk and interval polynomials; total degree."""
    disk = radial_basis('disk',degree,x[:,:2])
    vertical = np.polynomial.legendre.legvander(x[:,2],degree)
    vertical *= np.sqrt((2*np.arange(degree+1)+1)/2)
    B = np.empty((len(x),space_dimension('cylinder',degree)),order='F')
    col = j = 0
    for l in range(degree+1):
        nv = degree-l+1
        for _ in range(l+1):
            B[:,col:col+nv] = disk[:,j,None]*vertical[:,:nv]
            j += 1
            col += nv
    assert col == B.shape[1] and j == disk.shape[1]
    return B


@lru_cache(maxsize=8)
def shell_radial_factors(degree):
    """Orthogonal radial polynomials on the shell 1/2 <= r <= 1.

    Factor a small weighted Legendre-Vandermonde for each angular degree
    l. The Legendre coordinate ranges over [-1,1] in r^2; its degree-k
    polynomial has degree 2*k in r. Gauss-Legendre with degree+2 radial
    nodes exactly integrates products of total degree <= 2*degree plus
    the r^2 Jacobian. QR avoids monomials and squared-conditioning.
    """
    t, w = special.roots_legendre(degree+2)
    radius = (3+t)/4
    s = (8*radius**2-5)/3
    factors = []
    for l in range(degree+1):
        k = (degree-l)//2
        B = np.polynomial.legendre.legvander(s,k)
        B *= (np.sqrt(w/4)*radius**(l+1))[:,None]
        R, = linalg.qr(B,mode='r',check_finite=False)
        R = np.asfortranarray(R[:k+1])
        if np.any(np.diag(R)==0) or not np.isfinite(R).all():
            raise Unavailable('invalid shell radial factor')
        # Choose the sign of the constant basis function consistently.
        R *= np.sign(np.diag(R))[:,None]
        factors.append(R)
    return factors


def shell_basis(degree,x):
    """Normalized solid harmonics times shell radial polynomials."""
    r2 = np.sum(x*x,axis=1)
    s = (8*r2-5)/3
    harmonics = solid_harmonics(degree,x)
    factors = shell_radial_factors(degree)
    B = np.empty((len(x),space_dimension('shell',degree)),order='F')
    col = 0
    for l,R in enumerate(factors):
        nv = len(R)
        radial = np.polynomial.legendre.legvander(s,nv-1)
        radial = linalg.solve_triangular(R.T,radial.T,lower=True,check_finite=False).T
        for harmonic in harmonics[l]:
            B[:,col:col+nv] = harmonic[:,None]*radial
            col += nv
    assert col == B.shape[1]
    return B


def general_reference_rule(domain, degree):
    """Positive product quadratures exact on products up to degree 2*degree.

    They give a discrete realization of the continuous L2 product, without
    forming a squared-condition monomial Gram matrix.
    """
    m = degree+1
    t, w = special.roots_legendre(m)
    phi = 2*np.pi*np.arange(2*m)/(2*m)
    if domain == 'torus':
        u,v = np.meshgrid(phi,phi)
        rho = 2+np.cos(v)
        x = np.c_[(rho*np.cos(u)).ravel(),(rho*np.sin(u)).ravel(),np.sin(v).ravel()]
        return x, rho.ravel()*(2*np.pi/(2*m))**2
    if domain == 'shell':
        # Gauss-Legendre in radius needs one additional node for the r^2 Jacobian.
        rt,rw = special.roots_legendre(m+1)
        rr = (3+rt)/4
        angular = np.array([[np.sqrt(1-z*z)*np.cos(a),
                             np.sqrt(1-z*z)*np.sin(a),z] for z in t for a in phi])
        aw = np.repeat(w,2*m)*2*np.pi/(2*m)
        return (np.vstack([r*angular for r in rr]),
                np.concatenate([aw*a*r*r/4 for r,a in zip(rr,rw)]))
    # Cylinder/cone: circular cross-section and z-dependent radius.
    radii = np.sqrt((t+1)/2)
    disk = np.array([[r*np.cos(a),r*np.sin(a)] for r in radii for a in phi])
    dw = np.repeat(w,2*m)*np.pi/(4*m)
    if domain == 'cylinder':
        return (np.vstack([np.c_[disk,np.full(len(disk),z)] for z in t]),
                np.concatenate([dw*a for a in w]))
    z,v = special.roots_jacobi(m,0,2)
    z = (z+1)/2
    return (np.vstack([np.c_[disk*a,np.full(len(disk),a)] for a in z]),
            np.concatenate([dw*a/8 for a in v]))


def general_monomials(domain, degree, x):
    idx = [a for a in indices(degree,3) if domain != 'torus' or a[2] < 4]
    B = np.empty((len(x),len(idx)),order='F')
    for j,a in enumerate(idx):
        B[:,j] = np.prod(x**a,axis=1)
    return B


@lru_cache(maxsize=2)
def general_basis_factor(domain, degree):
    m = degree+1
    M = space_dimension(domain,degree)
    N = 4*m*m if domain == 'torus' else 2*m*m*(m+1 if domain == 'shell' else m)
    needed = 8*(3*N*M+4*M*M)
    available = memory_budget()
    if available is not None and needed > available:
        raise Unavailable('orthogonal reference quadrature exceeds available workspace')
    x,w = general_reference_rule(domain,degree)
    B = general_monomials(domain,degree,x)
    B *= np.sqrt(w[:,None])
    scale = np.linalg.norm(B,axis=0)
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise Unavailable('invalid reference polynomial scale')
    B /= scale
    R, = linalg.qr(B,mode='r',overwrite_a=True,check_finite=False)
    R = np.asfortranarray(R[:M])
    sv = linalg.svdvals(R,check_finite=False)
    if sv[-1] <= 1e4*np.finfo(float).eps*sv[0]:
        raise Unavailable('reference basis too ill-conditioned for float64 orthonormalization')
    return scale,R


def general_basis(domain, degree, x):
    """L2-orthonormal basis for shell, torus, cylinder and cone.

    Use a weighted QR of an exact reference product rule, rather than a
    monomial Gram matrix (which squares the condition number).
    """
    scale,R = general_basis_factor(domain,degree)
    B = general_monomials(domain,degree,x)
    B /= scale
    return np.asfortranarray(linalg.solve_triangular(R.T,B.T,lower=True,check_finite=False).T)


def torus_basis(n,p):
    """Full restricted polynomial basis, using both meridional parity blocks.

    On angular frequency m and meridional parity p, the torus identity
    sin(v)^2 = -rho^2 + 4*rho - 3 gives the complete span
    rho^m sin(v)^p times polynomials in rho of degree 2*((n-m-p)//2).
    Use Chebyshev polynomials and weighted QR independently for each
    block. FFT recovers the finite meridional Fourier expansion.
    """
    u,v=p.T
    L=8*n+16
    t=2*np.pi*np.arange(L)/L
    rho=2+np.cos(t)
    w=rho/(2*L)
    cols=[]
    rhs=[]
    for m in range(n+1):
        for parity in (0,1):
            K=(n-m-parity)//2
            if K<0:
                continue
            count=2*K+1
            B=(rho/3)**m*np.sin(t)**parity
            B=B[:,None]*np.polynomial.chebyshev.chebvander(np.cos(t),count-1)
            Q,R=linalg.qr(B*np.sqrt(w[:,None]),mode='economic')
            V=Q/np.sqrt(w[:,None])
            F=np.fft.rfft(V,axis=0)[:n+1]/L
            a=np.arange(n+1)
            H=np.cos(v[:,None]*a)@np.vstack([F[0].real,2*F[1:].real])+np.sin(v[:,None]*a)@np.vstack([np.zeros(count),-2*F[1:].imag])
            if m==0:
                cols.append(H)
                rhs.extend(V.T@w)
            else:
                cols.extend([H*np.sqrt(2)*np.cos(m*u[:,None]),H*np.sqrt(2)*np.sin(m*u[:,None])])
                rhs.extend(np.zeros(2*count))
    return np.hstack(cols).T,np.array(rhs)


def evaluation_matrix(domain, degree, x, columns=None, swapped=False):
    if domain == "torus":
        if columns is not None:
            raise ValueError("torus basis does not use symmetry blocks")
        rho = np.hypot(x[:,0],x[:,1])
        p = np.c_[np.arctan2(x[:,1],x[:,0]),np.arctan2(x[:,2],rho-2)]
        values,_ = torus_basis(degree,p)
        # torus_basis is orthonormal for probability measure, and the
        # physical surface area of the ring torus R=2, r=1 is 8*pi^2.
        return np.asfortranarray(values.T/(np.sqrt(8)*np.pi))
    if domain in GENERAL:
        if columns is not None:
            raise ValueError('general basis does not use symmetry blocks')
        if domain == 'cone':
            return cone_basis(degree,x)
        if domain == 'cylinder':
            return cylinder_basis(degree,x)
        if domain == 'shell':
            return shell_basis(degree,x)
        return general_basis(domain, degree, x)
    if domain in HERMITE:
        return hermite_basis(domain, degree, x, columns)
    if domain in BOX:
        return box_basis(domain, degree, x, columns)
    if domain in RADIAL:
        return radial_basis(domain, degree, x, columns)
    return collapsed_basis(domain, degree, x, columns, swapped)


def memory_budget():
    """Conservative half of available physical RAM, including cgroups."""
    free = []
    try:
        import psutil
        free.append(int(psutil.virtual_memory().available))
    except ImportError:
        pass
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                free.append(int(line.split()[1])*1024)
        limit = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if limit != 'max':
            free.append(int(limit)-int(Path('/sys/fs/cgroup/memory.current').read_text()))
    except (OSError, ValueError):
        pass
    if not free and os.name == 'nt':
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (key, ctypes.c_ulonglong) for key in ('total','available','page_total',
                 'page_available','virtual_total','virtual_available','extended')]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            free.append(status.available)
    return max(0, min(free)//2) if free else None


def harmonic_parities(degree, d):
    """Reflection characters in the exact same order as solid_harmonics."""
    if d == 2:
        return [[(0,0)]] + [[(l%2,0),((l-1)%2,1)] for l in range(1,degree+1)]
    lower = harmonic_parities(degree,d-1)
    out = [[] for _ in range(degree+1)]
    for m in range(degree+1):
        for k in range(degree-m+1):
            out[m+k].extend([h+(k%2,) for h in lower[m]])
    return out


def polynomial_parities(domain, degree):
    if domain not in RADIAL:
        yield from indices(degree,DIM[domain])
    else:
        H = harmonic_parities(degree,DIM[domain])
        if domain in SURFACE:
            yield from itertools.chain.from_iterable(H)
        else:
            for total in range(degree+1):
                for k in range(total//2+1):
                    yield from H[total-2*k]


def sign_reduction(domain, x):
    """Exact (not tolerance based) closure under coordinate sign changes.

    Test every sign pattern permitted by the domain (including central
    inversion without mirror symmetry). Character blocks are orthogonal,
    and orbit rows in each block differ only by a sign. They collapse with
    sqrt(multiplicity) factors without altering its singular values.
    """
    if domain in BOX or domain in RADIAL or domain in HERMITE:
        candidates = tuple(range(x.shape[1]))
    elif domain == 'pyramid':
        candidates = (0,1)
    elif domain == 'prism':
        candidates = (2,)
    else:
        return x, None, ()
    ordered = np.unique(x,axis=0)
    group = [0]
    masks = [sum(1<<a for a in c) for count in range(1,len(candidates)+1)
             for c in itertools.combinations(candidates,count)]
    for mask in masks:
        reflected = x.copy()
        changed = [a for a in candidates if mask & (1<<a)]
        reflected[:,changed] *= -1
        if np.array_equal(ordered,np.unique(reflected,axis=0)):
            group.append(mask)
    if len(group) == 1:
        return x,None,()
    signs = np.zeros(len(x),dtype=np.int32)
    nonzero = signs.copy()
    for a in candidates:
        signs |= (x[:,a]<0).astype(np.int32)<<a
        nonzero |= (x[:,a]!=0).astype(np.int32)<<a
    canonical = signs.copy()
    for g in group:
        canonical = np.minimum(canonical,(signs^g)&nonzero)
    reps = x.copy()
    for a in candidates:
        reps[:,a] = np.where(canonical&(1<<a),-np.abs(x[:,a]),np.abs(x[:,a]))
    reps, counts = np.unique(reps,axis=0,return_counts=True)
    return reps,np.sqrt(counts),tuple(group)


def character_groups(domain, degree, group):
    groups = {}
    for col, idx in enumerate(polynomial_parities(domain,degree)):
        parity = sum((v%2)<<a for a,v in enumerate(idx))
        key = tuple((parity&g).bit_count()%2 for g in group)
        groups.setdefault(key,[]).append(col)
    return list(groups.values())


def simplex_reduction(domain,x):
    if domain not in SIMPLEX and domain != 'prism':
        return None
    other = x.copy()
    other[:,0],other[:,1] = x[:,1],x[:,0]
    if not np.array_equal(np.unique(x,axis=0),np.unique(other,axis=0)):
        return None
    reps = x.copy()
    reps[:,0],reps[:,1] = np.maximum(x[:,0],x[:,1]),np.minimum(x[:,0],x[:,1])
    reps,counts=np.unique(reps,axis=0,return_counts=True)
    return reps,np.sqrt(counts),(0,1)


def _singular_values(domain, degree, x, budget, columns=None, factors=None,
                     swapped=False):
    """Dense SVD, or row-block QR then SVD of R (no squared condition number)."""
    N, M = len(x), space_dimension(domain, degree) if columns is None else len(columns)
    # Reserve generous space for basis intermediate arrays and LAPACK
    # work/copies. R and SVD must fit independently of the block size.
    reserve = 8*8*M*M
    if budget <= reserve:
        raise Unavailable(f'degree {degree}: {M} columns, QR/SVD needs >{reserve/1024**2:.0f} MiB workspace; {budget/1024**2:.0f} MiB available (retry on a larger-RAM computer)')
    rows = (budget-reserve)//(8*12*M)
    if rows < 1:
        raise Unavailable(f'degree {degree}: no room for one evaluation row')
    if rows >= N:
        A = evaluation_matrix(domain, degree, x, columns, swapped)
        if factors is not None:
            A *= factors[:,None]
        if not np.all(np.isfinite(A)):
            raise Unavailable('nonfinite polynomial evaluation')
        sv = linalg.svdvals(A, overwrite_a=True, check_finite=False)
        return np.pad(sv, (0,max(0,M-len(sv))))
    R = np.empty((0,M), order='F')
    for start in range(0,N,rows):
        A = evaluation_matrix(domain, degree, x[start:start+rows], columns, swapped)
        if factors is not None:
            A *= factors[start:start+rows,None]
        if not np.all(np.isfinite(A)):
            raise Unavailable('nonfinite polynomial evaluation')
        if len(R):
            A = np.asfortranarray(np.vstack((R,A)))
        R, = linalg.qr(A, mode='r', overwrite_a=True, check_finite=False)
        R = np.asfortranarray(R[:M])
    sv = linalg.svdvals(R, overwrite_a=True, check_finite=False)
    return np.pad(sv, (0,max(0,M-len(sv))))


def preferred_reduction(domain,x):
    signs = sign_reduction(domain,x)
    swapped = simplex_reduction(domain,x)
    if swapped is not None and len(swapped[0]) < len(signs[0]):
        return swapped,True
    return signs,False


def singular_values(domain, degree, x, budget, reduction=None):
    if reduction is None:
        reduction = preferred_reduction(domain,x)
    (reps, factors, axes), swapped = reduction
    if not axes:
        return _singular_values(domain,degree,x,budget)
    groups=character_groups(domain,degree,axes)
    spectra=[_singular_values(domain,degree,reps,budget,columns,factors,swapped)
             for columns in groups]
    return np.sort(np.concatenate(spectra))[::-1]


def tensor_cap(domain, x):
    """Exact cartesian-product geometry implies a polynomial vanishes at cap+1."""
    if (domain not in BOX and domain not in HERMITE) or x.shape[1] == 1:
        return None
    counts = [len(np.unique(v)) for v in x.T]
    if math.prod(counts) != len(x) or len(np.unique(x,axis=0)) != len(x):
        return None
    return min(counts)-1


def interpolation_metrics(domain, x, budget, max_work=None):
    domain = str(domain)
    x = np.asarray(x, dtype=np.float64)
    if domain not in DIM or x.ndim != 2 or x.shape[1] != DIM[domain] or not len(x):
        raise ValueError('invalid domain or shape')
    if not np.all(np.isfinite(x)):
        raise ValueError('nonfinite nodes')
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError('duplicate nodes')
    upper = dimension_cap(domain, len(x))
    cap = tensor_cap(domain, x)
    if cap is not None:
        upper = min(upper, cap)
    # Degree zero is always a single nonzero constant column.
    if upper == 0:
        return {'degree': 0, 'condition': 1.0}

    reduction = preferred_reduction(domain,x)

    def evaluate(degree):
        M = space_dimension(domain, degree)
        if max_work is not None and len(x)*M*M > max_work:
            raise Unavailable(f'degree {degree}: requested work limit exceeded')
        s = singular_values(domain, degree, x, budget,reduction)
        if not np.all(np.isfinite(s)) or s[0] <= 0:
            raise Unavailable('nonfinite or zero singular values')
        # A scale-invariant, conservative float64 numerical rank threshold.
        # With N>=M it is constant in N, so interlacing gives monotonic rank.
        if s[-1] <= len(x)*np.finfo(float).eps*s[0]:
            return None
        return float(s[0]/s[-1])

    cond = evaluate(upper)
    if cond is not None:
        return {'degree': upper, 'condition': cond}
    low, high, cond = 0, upper, 1.0
    while high-low > 1:
        mid = (low+high)//2
        result = evaluate(mid)
        if result is None:
            high = mid
        else:
            low, cond = mid, result
    return {'degree': low, 'condition': cond}


def replace_interpolation(raw, metrics):
    """Alter only interpolation, leaving other JSON bytes exactly intact."""
    start = end = None
    decoder = json.JSONDecoder()
    i = 0
    def ws(i):
        while i < len(raw) and raw[i].isspace():
            i += 1
        return i
    i = ws(i)
    if raw[i] != '{':
        raise ValueError('rule must be a JSON object')
    i = ws(i+1)
    while raw[i] != '}':
        key, i = decoder.raw_decode(raw, i)
        i = ws(i)
        if raw[i] != ':':
            raise ValueError('invalid JSON key')
        first = ws(i+1)
        _, i = decoder.raw_decode(raw, first)
        if key == 'interpolation':
            if start is not None:
                raise ValueError('duplicate interpolation keys')
            start, end = first, i
        i = ws(i)
        if raw[i] == '}':
            break
        if raw[i] != ',':
            raise ValueError('invalid JSON separator')
        i = ws(i+1)
    payload = json.dumps(metrics, allow_nan=False)
    if start is not None:
        return raw[:start]+payload+raw[end:]
    insertion = i
    while insertion and raw[insertion-1].isspace():
        insertion -= 1
    newline = '\r\n' if '\r\n' in raw else '\n'
    return raw[:insertion]+','+newline+' "interpolation": '+payload+raw[insertion:]


def valid_metrics(meta):
    return (isinstance(meta, dict) and type(meta.get('degree')) is int
            and meta['degree'] >= 0 and type(meta.get('condition')) in (int,float)
            and math.isfinite(meta['condition']) and meta['condition'] >= 1)


def atomic_write(path, original, updated):
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, temp = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp, mode)
        if path.read_bytes() != original:
            raise ValueError('rule changed during calculation, retry')
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def proved_rule(path, raw):
    data = json.loads(raw)
    proof = json.loads(path.with_suffix('.proof').read_text(encoding='utf-8'))
    if not isinstance(data,dict) or not isinstance(proof,dict):
        raise ValueError('rule and proof must be JSON objects')
    if (proof.get('sha') != content_sha(raw) or proof.get('id') != data.get('id')
            or proof.get('ok_stored') is not True or proof.get('ok_exist') is not True):
        raise ValueError('missing/mismatched/unsuccessful strict proof')
    dom = data['domain']
    arr = np.asarray(data['nodes'], dtype=float)
    if (dom not in DIM or arr.ndim != 2 or arr.shape[1] != DIM[dom]+1
            or len(arr) != data.get('points') or int(data['dimension']) != DIM[dom]
            or not np.all(np.isfinite(arr))):
        raise ValueError('invalid rule nodes')
    return data, arr[:, :-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='*', type=Path, help='optional explicit rule JSON files')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1],
                        help='repository root (default: script repository)')
    parser.add_argument('--domain', nargs='+', choices=sorted(DIM))
    parser.add_argument('--dry-run', action='store_true', help='compute and print; no writes')
    parser.add_argument('--force', action='store_true', help='recompute existing metadata')
    parser.add_argument('--limit', type=int, help='stop after this many attempted new rules')
    parser.add_argument('--memory-mib', type=float, help='optional smaller workspace limit in MiB')
    parser.add_argument('--max-work',type=float,help='optional N*M^2 work limit; skipped rules retry later')
    parser.add_argument('--report',type=Path,help='append per-rule results and unavailable reasons to JSONL')
    parser.add_argument('--retry-report',type=Path,help='only retry unavailable/invalid files from a previous JSONL report')
    parser.add_argument('--known-metrics', type=Path, help='reuse measured metrics only for matching proof core and exact node hash')
    parser.add_argument('--known-only', action='store_true', help='apply matching known metrics without new computations')
    parser.add_argument('--seconds', type=float, help='soft time budget, checked between rules')
    args = parser.parse_args(argv)
    if (args.limit is not None and args.limit < 1 or args.memory_mib is not None and args.memory_mib <= 0
            or args.max_work is not None and args.max_work <= 0
            or args.seconds is not None and args.seconds <= 0):
        parser.error('limits must be positive')
    if args.known_only and not args.known_metrics:
        parser.error('--known-only requires --known-metrics')
    known = json.loads(args.known_metrics.read_text(encoding='utf-8')) if args.known_metrics else {}
    deadline = time.monotonic() + args.seconds if args.seconds else math.inf
    if args.retry_report and args.files:
        parser.error('use either explicit files or --retry-report')
    if args.report and args.report.suffix != '.jsonl':
        parser.error('--report must have a .jsonl extension (never a rule JSON file)')
    if args.report:
        args.report.touch(exist_ok=True)
    if args.retry_report:
        latest = {}
        for line in args.retry_report.read_text(encoding='utf-8').splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                # A partial final line from an interruption is safe to ignore.
                continue
            if isinstance(entry,dict) and isinstance(entry.get('path'),str):
                latest[entry['path']] = entry.get('status')
        files = [args.root/Path(path) for path,status in latest.items()
                 if status in ('unavailable','invalid')]
    else:
        files = args.files or list((args.root/'rules').rglob('CA-*.json'))
    files = sorted(set(files),key=lambda p:(points_of(p),str(p)))
    count = attempted = unchanged = skipped = errors = 0
    cache = {}

    def record(path, status, **fields):
        if args.report:
            with args.report.open('a', encoding='utf-8') as stream:
                try:
                    rel = path.resolve().relative_to(args.root.resolve())
                except ValueError:
                    rel = path.resolve()
                json.dump({'path':rel.as_posix(),'status':status,**fields},stream,allow_nan=False)
                stream.write('\n')

    try:
        for path in files:
            if time.monotonic() >= deadline:
                print('Time budget reached; rerun to resume.', flush=True)
                break
            info = {}
            try:
                if path.is_symlink() or not path.is_file() or not path.name.startswith('CA-'):
                    raise ValueError('not a regular rule file')
                original = path.read_bytes()
                raw = original.decode('utf-8')
                data = json.loads(raw)
                if not isinstance(data,dict):
                    raise ValueError('rule must be a JSON object')
                info = {'domain':data.get('domain'),'points':data.get('points')}
                if args.domain and data.get('domain') not in args.domain:
                    continue
                if valid_metrics(data.get('interpolation')) and not args.force:
                    unchanged += 1
                    record(path,'existing',interpolation=data['interpolation'])
                    continue
                if args.limit is not None and attempted >= args.limit:
                    break
                rel = path.resolve().relative_to(args.root.resolve()).as_posix() if path.resolve().is_relative_to(args.root.resolve()) else str(path)
                cached = known.get(rel)
                if args.known_only and not cached:
                    continue
                attempted += 1
                data, x = proved_rule(path, raw)
                measured = cached.get('interpolation') if cached else None
                if (cached and cached.get('id') == data['id'] and cached.get('core_sha') == content_sha(raw)
                        and cached.get('node_sha256') == hashlib.sha256(np.ascontiguousarray(x,dtype='<f8')).hexdigest()
                        and valid_metrics(measured) and measured['degree'] <= dimension_cap(data['domain'],len(x))):
                    metrics = measured
                else:
                    metrics = None
                    if args.known_only:
                        record(path,'unavailable',reason='known measurement does not match current proven nodes',**info)
                        skipped += 1
                        continue
                budget = memory_budget()
                if args.memory_mib is not None:
                    manual = int(args.memory_mib*1024**2)
                    budget = manual if budget is None else min(budget,manual)
                if budget is None and metrics is None:
                    raise Unavailable('available RAM unknown; specify --memory-mib')
                if budget is not None:
                    info['budget_mib'] = round(budget/1024**2,1)
                info['dimension_cap'] = dimension_cap(data['domain'],len(x))
                key = (data['domain'], x.shape,hashlib.sha256(np.ascontiguousarray(x)).digest())
                t = time.monotonic()
                if metrics is None:
                    metrics = cache.get(key)
                if metrics is None:
                    metrics = interpolation_metrics(data['domain'],x,budget,args.max_work)
                    cache[key] = metrics
                updated = replace_interpolation(raw,metrics)
                if content_sha(raw) != content_sha(updated):
                    raise ValueError('proof hash changed')
                if json.loads(updated).get('interpolation') != metrics:
                    raise ValueError('metadata roundtrip failed')
                if not args.dry_run and updated != raw:
                    atomic_write(path,original,updated.encode('utf-8'))
                print(f"{path.name}: degree={metrics['degree']} condition={metrics['condition']:.8g} ({time.monotonic()-t:.2f}s)",flush=True)
                count += 1
                record(path,'dry-run' if args.dry_run else 'computed',interpolation=metrics,
                       seconds=time.monotonic()-t,**info)
            except (Unavailable, MemoryError, linalg.LinAlgError) as e:
                print(f'{path.name}: unavailable: {e}',flush=True)
                skipped += 1
                record(path,'unavailable',reason=str(e),**info)
            except (ValueError, KeyError, TypeError, OverflowError, OSError) as e:
                print(f'{path.name}: untouched: {e}',flush=True)
                errors += 1
                record(path,'invalid',reason=str(e),**info)
    except KeyboardInterrupt:
        print('Interrupted; completed rules are saved; rerun to resume.',flush=True)
        return 130
    print(f'{count} computed, {unchanged} already present, {skipped} unavailable, {errors} invalid/missing proof',flush=True)
    if skipped:
        print('Unavailable rules were not assigned measurements; retry with more available RAM or a dedicated larger computer. Use --report and --retry-report to target them.',flush=True)
    return 1 if errors or skipped else 0


if __name__ == '__main__':
    raise SystemExit(main())
