"""Rigorous fixed-normalized-node weights-only certificate on S².

For N=(p+1)^2, real spherical harmonics through p give a complete square
system A w=(4*pi,0,...). Exact normalized decimal directions are fixed;
a rigorously certified inverse proposal proves nearby positive weights
and full interpolation rank, without a coordinate Jacobian or refitting.

Related interpolatory cubature system: R. S. Womersley, MaxDet archive,
https://web.maths.unsw.edu.au/~rsw/Sphere/MaxDet/MaxDet1.html#CubW
(the equivalent reproducing kernel Gram system). No source-specific
metadata or condition-number assumption is used by this proof.
"""
from fractions import Fraction
import math
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import inv
from flint import arb, fmpq, ctx
from sphere_block_proof import centre_rows, row_sums_abs, outward_radius32


class Unavailable(Exception):
    """No certificate by this method; preserve the existing proof fallback."""


def require(condition, reason):
    if not condition:
        raise Unavailable(reason)


def ar(v):
    q = Fraction(v)
    return arb(fmpq(q.numerator,q.denominator))


def upper_float(x):
    return float(np.nextafter(float(x.upper()),np.inf))


def primitive(x):
    """Canonical oriented integer direction of an exact rational node."""
    d = math.lcm(*(a.denominator for a in x))
    g = [int(a*d) for a in x]
    k = math.gcd(*g)
    require(k > 0, "zero coordinate vector")
    return tuple(a//k for a in g)


def setup_rows(p):
    rows = []
    coeff = []
    for m in range(p+1):
        df = math.prod(range(1,2*m,2))
        for l in range(m,p+1):
            # Real mean-normalized harmonics, including Condon-Shortley sign.
            c = ar(Fraction((-1)**m*df,math.factorial(l-m)))
            c *= ar(Fraction((2*l+1)*math.factorial(l-m)*(2 if m else 1),
                             math.factorial(l+m))).sqrt()
            rows.append((l,m,False))
            coeff.append(c)
            if m:
                rows.append((l,m,True))
                coeff.append(c)
    return rows,coeff


def values(p,v,rows,coeff):
    """Point-only Arb enclosure using exact integer homogeneous recurrence.

    With v=(X,Y,Z), x=v/sqrt(R2). The harmonic numerator consists of
    (X+iY)^m and the exact degree l-m polynomial T_l; use
    T_m=1,T_(m+1)=(2m+1)Z,
    T_(l+1)=(2l+1)Z T_l-(l+m)(l-m)R2 T_(l-1).
    The normalization includes (l-m)! and R2^(-l/2).
    No interval recurrence dependency is incurred on the integer values.
    """
    X,Y,Z = v
    R2 = X*X+Y*Y+Z*Z
    invr = 1/arb(R2).sqrt()
    ip = [arb(1)]
    for _ in range(p):
        ip.append(ip[-1]*invr)
    re,im = 1,0
    idx = 0
    out = []
    for m in range(p+1):
        last,T = 0,1
        for l in range(m,p+1):
            scale = arb(T)*ip[l]*coeff[idx]
            out.append(arb(re)*scale)
            idx += 1
            if m:
                out.append(arb(im)*scale)
                idx += 1
            last,T = T,(2*l+1)*Z*T-(l+m)*(l-m)*R2*last
        re,im = re*X-im*Y,re*Y+im*X
    require(idx == len(rows), "harmonic dimension mismatch")
    return out


def enclosure(vals,vr):
    """Outward binary64 endpoints before midpoint/radius conversion."""
    lo = np.nextafter(np.fromiter((float(v.lower()) for v in vals),dtype=float,count=len(vals)),-np.inf)
    hi = np.nextafter(np.fromiter((float(v.upper()) for v in vals),dtype=float,count=len(vals)),np.inf)
    return vr.to_midrad(lo,hi)


def memory_needed(N):
    # Midpoint, outward binary32 radius, inverse/LU copies and BLAS
    # temporary products. One node's Arb harmonic values live at a time.
    return 36*N*N + 256*2**20


def memory_fits(N):
    code_dir = str(Path(__file__).resolve().parents[1]/"code")
    if code_dir not in sys.path:
        sys.path.insert(0,code_dir)
    try:
        from search_memory import available_ram_bytes
        free = available_ram_bytes()
    except ImportError:
        return False
    return free is not None and memory_needed(N) <= free//2


def _prove(p,Xq,Wq,vr,res_tol,inside_tol,precision):
    N = (p+1)**2
    require(N == len(Xq) == len(Wq) and N > 0, "not square sphere interpolation")
    require(all(len(x)==3 for x in Xq), "not ambient dimension three")
    require(all(w > 0 for w in Wq), "nonpositive stored weights")
    require(memory_fits(N), "workspace exceeds half available RAM")
    X = [tuple(map(Fraction,x)) for x in Xq]
    W = list(map(Fraction,Wq))
    keys = [primitive(x) for x in X]
    require(len(set(keys)) == N, "duplicate normalized directions")
    norms = [sum(v*v for v in x) for x in X]
    require(all(abs(s-1)<=Fraction(str(inside_tol)) for s in norms), "stored geometry outside tolerance")
    rows,coeff = setup_rows(p)
    require(len(rows) == N, "incomplete harmonic basis")
    A = np.empty((N,N),order='F')
    Ar = np.empty((N,N),np.float32,order='F')
    F = [arb(0) for _ in rows]
    area = 4*arb.pi()
    F[0] = area
    for j,key in enumerate(keys):
        vals = values(p,key,rows,coeff)
        w = ar(W[j])
        A[:,j],rad = enclosure(vals,vr)
        Ar[:,j] = outward_radius32(rad)
        # Exact source-decimal weights with Arb-accumulated residual.
        for i,v in enumerate(vals):
            F[i] -= v*w
    require(np.isfinite(A).all(), "nonfinite harmonic midpoint")
    # Numeric inverse proposal; its dyadic entries are treated exactly.
    R = inv(A,overwrite_a=False,check_finite=False)
    require(np.isfinite(R).all(), "nonfinite inverse proposal")
    s = row_sums_abs(R,vr)
    # Rigorous blockwise row bound of I-A R, including BLAS rounding,
    # input interval radii and outward summation. No coordinate variables.
    Q = centre_rows(A,Ar,np.arange(N),R,s,vr)
    q = float(Q.max())
    require(math.isfinite(q) and 0 <= q < 1, "inverse interval rank test failed")
    del A,Ar
    Fm,Fr = enclosure(F,vr)
    eta = max(v.abs_upper() for v in F)
    # A R invertible by Neumann series. For f=b-Aw0 and v=(AR)^(-1)f,
    # ||v-f||_inf <= q eta/(1-q); exact solution is w0+R v.
    extra = upper_float(arb(q)*eta/(1-arb(q)))
    Rfm,Rfr = vr.mm_iv(Fm[None,:],Fr[None,:],R.T)
    Delta = vr.up(vr.up(np.abs(Rfm[0])+Rfr[0])+vr.up(s*extra))
    require(np.isfinite(Delta).all(), "nonfinite correction bound")
    Wlo = np.array([vr.frac_lo(w) for w in W])
    witness_min = float(np.min(vr.dn(Wlo-Delta)))
    require(witness_min > 0, "nearby positive weight not certified")
    D = max(arb(float(a)) for a in Delta)
    dr = [abs(ar(z).sqrt()-1).abs_upper() for z in norms]
    node_dist = max(dr)
    require(max(D,node_dist)<ar("1e-8"), "witness too far from stored rule")

    # Actual source monomial residual: for unit-normalized nodes, a
    # monomial has mean-L2 norm <=1, hence its moment residual <=||F||2.
    # An independent tighter alternative is the total weight displacement.
    # For unprojected original positions q_j=r_j*x_j, a monomial of degree
    # l<=p differs by r_j^l-1; maximum magnitude is |r_j^p-1|.
    radial = sum(ar(abs(w))*abs(ar(z).sqrt()**p-1).abs_upper()
                 for z,w in zip(norms,W))
    Fnorm = sum(v.abs_upper()**2 for v in F).sqrt().abs_upper()
    delt = sum(arb(float(a)) for a in Delta).abs_upper()
    mono = (min(Fnorm,delt)+radial)/area
    # Mean-normalized real harmonics also bound the stock complex
    # surface-normalized residual after dividing by the area.
    harm = eta/area
    residue = max(upper_float(mono),upper_float(harm))
    require(residue <= res_tol, "stored residual bound above tolerance")
    # ||A^-1||_2 <= sqrt(N)||R||_inf/(1-q); use a downward bound.
    sigma = (1-arb(q))/(arb(N).sqrt()*arb(float(s.max())))
    lower = max(0.0,float(np.nextafter(float(sigma.lower()),-np.inf)))
    return dict(proved=True,mode="fixed-normalized-sphere-weight-inverse",
                equations=N,unknowns=N,r=upper_float(eta/(1-arb(q))),
                dist=max(upper_float(D),upper_float(node_dist)),
                pos=True,neg=False,inside=True,outside=False,weights_proved="P",
                quality_proved="PI",res_bound=residue,rank_sigma_min_lower=lower,
                inverse_contraction=q,precision_bits=precision,
                min_witness_weight=witness_min)


def prove(p,Xq,Wq,vr,*,res_tol=1e-11,inside_tol=1e-12):
    """Strict generic certificate, or None without changing inputs."""
    if p < 0 or int(p)!=p or len(Wq)!=(p+1)**2:
        return None
    p = int(p)
    precision = max(128,p+64)
    old,old_threads = ctx.prec,ctx.threads
    try:
        ctx.prec = precision
        ctx.threads = 1
        return _prove(p,Xq,Wq,vr,res_tol,inside_tol,precision)
    except (Unavailable,ValueError,np.linalg.LinAlgError,ZeroDivisionError,OverflowError,MemoryError):
        return None
    finally:
        ctx.prec = old
        ctx.threads = old_threads
