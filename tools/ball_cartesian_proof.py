"""Rigorous Cartesian orthogonal-polynomial proofs for ball rules.

Let H_m^lambda(t,s) be the homogeneous Gegenbauer polynomial
s^(m/2) C_m^lambda(t/sqrt(s)), extended polynomially to s=0. We use T_m=m! H_m:
T_0=1, T_1=2 lambda t,
T_(m+1)=2(m+lambda)t T_m - m(m+2lambda-1)s T_(m-1).

The polynomials
 T_i^(1/2)(x,1-y^2-z^2) T_j^(i+1)(y,1-z^2)
 T_k^(i+j+3/2)(z,1)
span total degree <= n by triangularity (leading x^i y^j z^k).
Integrating successively in x, y, z gives orthogonality: for equal previous
indices, the next integration has Gegenbauer weight (1-t^2)^(lambda-1/2).
In particular all nonconstant rows integrate to zero. The degree parity of
each row is i+j+k, so exact antipodal pairs cancel the omitted odd rows.
For independent free-weight nodes all polynomial rows and weight variables
are retained. For independent equal-weight nodes all nonconstant rows are
retained, and normalized mass 1/N makes the constant moment exact without
a weight variable.

All values and first derivatives at a dyadic centre are exact integers before
rounding to binary64 intervals. Independent stored-number monomial bounds use
exact integers and rational rounding-error bounds. The Jacobian variation
follows from interval first and second derivatives on the physical box.
These are Cartesian polynomials, including where the stored nodes are
outside the unit ball: no square roots of radial factors are evaluated.
The stored residual uses a cube enclosing the exact dyadic and stored nodes;
the proof box certifies positive weights and the appropriate inside/outside
property.
A pivoted QR chooses a square subsystem of variables, not equations; the
unselected variables are fixed. The approximate inverse is arbitrary: the
strict Krawczyk inclusion is checked with outward-rounded matrix products.
"""
import math
from pathlib import Path
import sys
from fractions import Fraction

import numpy as np
from scipy.linalg import qr

import verify_rigorous as vr
from verify_sphere import PI_FR

EX = 60
EW = 90
MAX_SYSTEM = 4e6
MODE = "ball-cartesian-central"


def equal_system_fits(n, nodes, equations, variables_per_node=3):
    """Budget the fixed- or free-weight proof, including dense and exact-factor workspaces.

    Coordinate-only equations have a smaller working set than the central
    weighted solver. Keep a conservative allowance for simultaneous dense
    BLAS/interval temporaries and the two families of triangular factor
    tables (exact Python integers and interval jets). On platforms where
    available RAM cannot be queried, retain the previous fixed cap.
    """
    code_dir = str(Path(__file__).resolve().parents[1] / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from search_memory import available_ram_bytes
    available = available_ram_bytes()
    entries = equations * variables_per_node * nodes
    if available is None:
        return entries <= MAX_SYSTEM
    # Includes two centre systems during recentering, QR, inverse and
    # outward matrix products. Integer bit lengths grow with degree.
    dense_bytes = 24 * 8 * entries
    factor_bytes = 6 * (n + 1) * (n + 2) * nodes * (128 + 16 * n)
    return dense_bytes + factor_bytes <= available // 2


def exact_pairs(Xq, Wq):
    """One-to-one *exact* antipodes of equal weight, possibly one centre."""
    pts = {tuple(p): i for i, p in enumerate(Xq)}
    if len(pts) != len(Xq) or len(Xq) != len(Wq):
        return None
    used = set()
    out = []
    for i, p in enumerate(Xq):
        if i in used:
            continue
        j = pts.get(tuple(-v for v in p))
        if j is None or j in used or Wq[j] != Wq[i]:
            return None
        used.update((i, j))
        out.append((list(p), Wq[i], 1 if i == j else 2))
    return out


def rows(n):
    return [(i, j, k) for i in range(n+1) for j in range(n+1-i)
            for k in range(n+1-i-j) if (i+j+k) % 2 == 0]


def integer_table(t, s, n, lam2):
    """Exact numerators of T, T_t, T_s over D^m, D^(m-1), D^(m-2).
    t and s are integer numerators over D and D^2. lam2=2 lambda."""
    zero = np.zeros_like(t)
    one = zero + 1
    v = [one]
    dt = [zero]
    ds = [zero]
    if n:
        v.append(lam2*t)
        dt.append(lam2*one)
        ds.append(zero)
    for m in range(1, n):
        a = 2*m+lam2
        b = m*(m+lam2-1)
        v.append(a*t*v[m]-b*s*v[m-1])
        dt.append(a*(v[m]+t*dt[m])-b*s*dt[m-1])
        ds.append(a*t*ds[m]-b*(v[m-1]+s*ds[m-1]))
    return v, dt, ds


def integer_factors(X, n):
    x, y, z = X.T
    D = 1 << EX
    one = np.zeros_like(x)+D*D
    zero = np.zeros_like(x)
    a, at, ass = integer_table(x, one-y*y-z*z, n, 1)
    A = [(a[i], (at[i], -2*y*ass[i], -2*z*ass[i])) for i in range(n+1)]
    B, C = {}, {}
    for i in range(n+1):
        b, bt, bs = integer_table(y, one-z*z, n-i, 2*i+2)
        B[i] = [(b[j], (zero, bt[j], -2*z*bs[j])) for j in range(n+1-i)]
        # Third factor depends only on i+j. Reuse it across rows.
        c, ct, _ = integer_table(z, one, n-i, 2*i+3)
        C[i] = [(c[k], (zero, zero, ct[k])) for k in range(n+1-i)]
    return A, B, C


def row_value_gradient(factors, row):
    A, B, C = factors
    i, j, k = row
    a, ga = A[i]
    b, gb = B[i][j]
    c, gc = C[i+j][k]
    p = a*b*c
    g = [ga[t]*b*c+a*gb[t]*c+a*b*gc[t] for t in range(3)]
    return p, g


def stored_residual(n, X, W, sizes, devx, devw, central=True):
    """Rigorously bound normalized residuals of the *stored* exact decimals.

    Let B >= 1 enclose the absolute coordinates of both the stored and
    dyadic nodes. On this cube, |x^a| <= B^n and the sum of absolute
    partial derivatives is <= n*B^(n-1), including for exterior nodes.
    Only even-total-degree moments are required for exact antipodal pairs;
    for independent nodes every total degree is checked.
    """
    from ball_proof import moments
    vol_lo, vol_hi = (v*4/3 for v in PI_FR)
    R = len(W)
    D = 1 << EX
    wp = [int(sizes[r])*int(W[r]) for r in range(R)]
    # Power tables in exact integer arithmetic.
    powers = [[np.array([int(t)**e for t in X[:, a]], dtype=object)
               for e in range(n+1)] for a in range(3)]
    err = Fraction(0)
    for (i, j, k), target in moments(n):
        l = i+j+k
        if central and l % 2:
            continue
        v = powers[0][i]*powers[1][j]*powers[2][k]
        total = sum(wp[r]*v[r] for r in range(R))
        q = Fraction(total, 1 << (EW+EX*l))
        err = max(err, abs(q-target*vol_lo), abs(q-target*vol_hi))
    B = max(Fraction(1), max(Fraction(abs(int(t)),D) for t in X.flat)+devx)
    variation = (Fraction(sum(abs(w) for w in wp), 1 << EW)*n*B**max(n-1,0)*devx
                 + int(sum(sizes))*devw*B**n)
    return vr.frac_hi((err+variation)/vol_lo)


def iadd(a, b):
    return vr.dn(a[0]+b[0]), vr.up(a[1]+b[1])


def isub(a, b):
    return vr.dn(a[0]-b[1]), vr.up(a[1]-b[0])


def imul(a, b):
    return vr.iv_mul(*a, *b)


def iconst(a):
    x = float(a)
    return x, x


def iscale(a, c):
    return imul(a, iconst(c))


def imag(a):
    return np.maximum(np.abs(a[0]), np.abs(a[1]))


def interval_table(t, s, n, lam2):
    """Intervals of T and its t,s partial derivatives through order two.
    Index order: value, t, s, tt, ts, ss. Each operation is rounded out."""
    zero = np.zeros_like(t[0])
    Z = (zero, zero)
    O = (zero+1, zero+1)
    out = [(O, Z, Z, Z, Z, Z)]
    if n:
        out.append((iscale(t, lam2), iscale(O, lam2), Z, Z, Z, Z))
    # Derivative multiindices and positions of each predecessor.
    pred_t = (None, 0, None, 1, 2, None)
    pred_s = (None, None, 0, None, 1, 2)
    order_t = (0, 1, 0, 2, 1, 0)
    order_s = (0, 0, 1, 0, 1, 2)
    for m in range(1, n):
        a = 2*m+lam2
        b = m*(m+lam2-1)
        jet = []
        for h in range(6):
            tt = imul(t, out[m][h])
            ss = imul(s, out[m-1][h])
            if pred_t[h] is not None:
                tt = iadd(tt, iscale(out[m][pred_t[h]], order_t[h]))
            if pred_s[h] is not None:
                ss = iadd(ss, iscale(out[m-1][pred_s[h]], order_s[h]))
            jet.append(isub(iscale(tt, a), iscale(ss, b)))
        out.append(tuple(jet))
    return out


def chain_bounds(jets, t_axis, s_axes, box):
    """Magnitude bounds for the factor, Cartesian gradient and Hessian.
    s=1-sum(x_a^2) and t=x_t. Chain rule with nonnegative products."""
    up = vr.up
    R = len(box[0][0])
    t = np.zeros(3)
    t[t_axis] = 1
    sd = np.zeros((3, R))
    sdd = np.zeros((3, 3))
    for a in s_axes:
        sd[a] = up(2*imag(box[a]))
        sdd[a, a] = 2
    out = []
    for v, vt, vs, vtt, vts, vss in jets:
        av, at, ass, att, ats, asss = map(imag, (v, vt, vs, vtt, vts, vss))
        g = up(up(t[:, None]*at)+up(sd*ass))
        h = up(t[:, None, None]*t[None, :, None]*att)
        h = up(h+up(up(t[:, None, None]*sd[None, :, :]+sd[:, None, :]*t[None, :, None])*ats))
        h = up(h+up(up(sd[:, None, :]*sd[None, :, :])*asss))
        h = up(h+up(sdd[:, :, None]*ass))
        out.append((av, g, h))
    return out


def interval_factors(Xlo, Xhi, n):
    box = [(Xlo[:, i], Xhi[:, i]) for i in range(3)]
    x, y, z = box
    # General interval products are safe even if an interval crosses zero.
    sz = isub(iconst(1), imul(z, z))
    syz = isub(sz, imul(y, y))
    A = chain_bounds(interval_table(x, syz, n, 1), 0, (1, 2), box)
    B, C = {}, {}
    one = (np.ones_like(x[0]), np.ones_like(x[0]))
    for i in range(n+1):
        B[i] = chain_bounds(interval_table(y, sz, n-i, 2*i+2), 1, (2,), box)
        C[i] = chain_bounds(interval_table(z, one, n-i, 2*i+3), 2, (), box)
    return A, B, C


def product_bounds(a, b):
    """Magnitude bounds of a product using outward-rounded Leibniz rule."""
    up = vr.up
    v, g, h = a
    w, q, k = b
    vg = up(up(g*w)+up(v*q))
    vh = up(up(h*w)+up(v*k))
    vh = up(vh+up(g[:, None, :]*q[None, :, :]))
    vh = up(vh+up(q[:, None, :]*g[None, :, :]))
    return up(v*w), vg, vh


def row_bounds(factors, row, scale):
    A, B, C = factors
    i, j, k = row
    _, g, h = product_bounds(product_bounds(A[i], B[i][j]), C[i+j][k])
    return vr.up(np.ldexp(g, -scale)), vr.up(np.ldexp(h, -scale))


def sum_upper(x, axis):
    k = x.shape[axis]
    return vr.up(x.sum(axis=axis)*(1+vr.gamma(k+2))+k*vr.TINY)


def clearly_exterior(r2):
    """Use the existing stored-node location tolerance for PO dispatch."""
    return r2>(1+Fraction(str(vr.INSIDE_TOL)))**2


def prove(n, Xq, Wq, *, central=True):
    """Stored-number check and exact-solution enclosure. No stored data is changed."""
    mode = MODE if central else "ball-cartesian-free"
    minw = min(Wq)
    r2 = max(sum(t*t for t in p) for p in Xq)
    margin = 1-math.sqrt(float(r2))
    stored = dict(res_bound=float("inf"), res_ok=False, margin_exact=margin,
                  minw_exact=float(minw), quality_exact=("P" if minw>0 else "N")+("I" if r2<=1 else "O"))

    def bad(reason):
        return stored, dict(proved=False, mode=mode, reason=reason)

    orbits = exact_pairs(Xq, Wq) if central else [(list(p),w,1) for p,w in zip(Xq,Wq)]
    if orbits is None:
        return bad("not exact one-to-one antipodal pairs")
    exterior = clearly_exterior(r2)
    if minw<=0 or (r2>=1 and not exterior):
        return bad("requires positive strictly interior or clearly exterior stored support")
    X = np.array([[int(round(Fraction(t)*(1 << EX))) for t in p] for p, _, _ in orbits], dtype=object)
    W = np.array([int(round(Fraction(w)*(1 << EW))) for _, w, _ in orbits], dtype=object)
    sizes = np.array([s for _, _, s in orbits], dtype=int)
    devx = max(abs(Fraction(t)-Fraction(int(X[r,a]),1 << EX))
               for r,(p,_,_) in enumerate(orbits) for a,t in enumerate(p))
    devw = max(abs(Fraction(w)-Fraction(int(W[r]),1 << EW)) for r,(_,w,_) in enumerate(orbits))
    stored["res_bound"] = stored_residual(n, X, W, sizes, devx, devw, central=central)
    stored["res_ok"] = bool(stored["res_bound"] <= vr.RES_TOL)
    if not stored["res_ok"]:
        return bad("stored monomial residual too large")
    rr = rows(n) if central else [(i,j,k) for i in range(n+1) for j in range(n+1-i)
                                 for k in range(n+1-i-j)]
    M = len(rr)
    R = len(orbits)
    variables = [(r,a) for r in range(R) for a in (range(4) if not central or sizes[r]==2 else (3,))]
    U = len(variables)
    if M>U or (M*U>MAX_SYSTEM if central else not equal_system_fits(n,R,M,variables_per_node=4)):
        return bad("unsupported system size %d x %d" % (M,U))
    col = {(r,a): j for j,(r,a) in enumerate(variables)}
    Wsz = [int(w)*int(s) for w,s in zip(W,sizes)]
    ex = integer_factors(X,n)
    scale = []
    Flo, Fhi = np.zeros(M), np.zeros(M)
    Jlo, Jhi = np.zeros((M,U)), np.zeros((M,U))
    for j,row in enumerate(rr):
        l = sum(row)
        p,g = row_value_gradient(ex,row)
        # Exact power-of-two row scaling based on largest centre value; preserves equations.
        e = max(0,max(abs(int(v)).bit_length() for v in p)-EX*l) if l else 0
        scale.append(e)
        den = 1 << (EX*l+e)
        total = sum(int(v)*w for v,w in zip(p,Wsz))
        if l:
            Flo[j],Fhi[j] = vr.ratio_lo_hi(total,den << EW)
        else:
            q = Fraction(total,den << EW)
            Flo[j],Fhi[j] = vr.frac_lo(q-PI_FR[1]*4/3),vr.frac_hi(q-PI_FR[0]*4/3)
        for r in range(R):
            a = col[(r,3)]
            Jlo[j,a],Jhi[j,a] = vr.ratio_lo_hi(int(p[r])*int(sizes[r]),den)
            if l and (not central or sizes[r]==2):
                gd = 1 << (EX*(l-1)+e+EW)
                for t in range(3):
                    a = col[(r,t)]
                    Jlo[j,a],Jhi[j,a] = vr.ratio_lo_hi(int(g[t][r])*Wsz[r],gd)
    del ex
    Jm = vr.midpoint(Jlo,Jhi)
    # Choose well-conditioned coordinates. Scaling by powers of two is exact.
    norms = np.linalg.norm(Jm,axis=0)
    if not np.all(np.isfinite(norms)):
        return bad("nonfinite Jacobian")
    _, exponents = np.frexp(np.maximum(norms,2.0**-40))
    cs = np.exp2(-exponents.astype(float))
    if not np.all(np.isfinite(cs)):
        return bad("nonfinite column scaling")
    try:
        _, _, piv = qr(Jm*cs,mode="economic",pivoting=True)
        selected = piv[:M]
        c = cs[selected]
        jm,jr = vr.to_midrad(vr.dn(Jlo[:,selected]*c),vr.up(Jhi[:,selected]*c))
        C = np.linalg.inv(jm)
    except np.linalg.LinAlgError:
        return bad("singular Jacobian")
    # Krawczyk uses the exact float matrix C, not a purported exact inverse.
    fm,fr = vr.to_midrad(Flo,Fhi)
    CFm,CFr = vr.mm_iv(fm[None,:],fr[None,:],C.T)
    RF = vr.up(np.abs(CFm[0])+CFr[0])
    Qm,Qr = vr.mm_iv(jm.T,jr.T,C.T)
    Q = vr.up(vr.up(np.abs(np.eye(M)-Qm.T))+Qr.T)
    Qrows = sum_upper(Q,1)
    if not np.all(np.isfinite(Qrows)) or Qrows.max()>=1:
        return bad("cannot enclose inverse (row norm %.3g)" % Qrows.max())
    Xlo = np.array([[vr.frac_lo(Fraction(int(t),1 << EX)) for t in p] for p in X])
    Xhi = np.array([[vr.frac_hi(Fraction(int(t),1 << EX)) for t in p] for p in X])
    Wlo = np.array([vr.frac_lo(Fraction(int(t),1 << EW)) for t in W])
    Whi = np.array([vr.frac_hi(Fraction(int(t),1 << EW)) for t in W])
    Wabs = np.maximum(abs(Wlo),abs(Whi))
    rho = float(vr.up(max(float(RF.max())*2,1e-30)))
    for _ in range(6):
        # Box in physical coordinates. Unselected directions are exactly fixed.
        widths = np.zeros((R,4))
        for a,s in zip(selected,c):
            r,t = variables[a]
            widths[r,t] = vr.up(rho*s)
        dx,dw = widths[:,:3],widths[:,3]
        lo,hi = vr.dn(Xlo-dx),vr.up(Xhi+dx)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            return bad("nonfinite Cartesian box")
        radius2 = sum_upper(vr.up(np.maximum(abs(lo),abs(hi))**2),1)
        if np.any(vr.dn(Wlo-dw)<=0):
            return bad("Krawczyk box does not stay strictly positive")
        if exterior:
            # Exact lower bound for each Cartesian box radius; endpoints are
            # outward binary64 numbers, hence exact dyadic rationals here.
            lower_abs = np.maximum(0,np.maximum(lo,-hi))
            outside = any(sum(Fraction(float(x))**2 for x in row)>1 for row in lower_abs)
            if not outside:
                return bad("Krawczyk box does not certify an exterior node")
        elif np.any(radius2>=1):
            return bad("Krawczyk box does not stay strictly interior")
        factors = interval_factors(lo,hi,n)
        Vrows = np.zeros(M)
        # A nonnegative row sum bounds |(J(b)-J(0)) diag(c)| in the infinity norm.
        for j,row in enumerate(rr):
            g,h = row_bounds(factors,row,scale[j])
            dg = sum_upper(vr.up(g.T*dx),1)
            dh = sum_upper(vr.up(h*dx.T[None,:,:]),1)
            v = np.empty(M)
            for q,a in enumerate(selected):
                r,t = variables[a]
                if t==3:
                    b = dg[r]
                else:
                    b = vr.up(vr.up(dw[r]*g[t,r])+vr.up(Wabs[r]*dh[t,r]))
                v[q] = vr.up(vr.up(float(sizes[r])*b)*c[q])
            Vrows[j] = sum_upper(v,0)
        extra = vr.ab_bound(C,Vrows[:,None],M)[:,0]
        contraction = vr.up(Qrows+extra)
        need = vr.up(RF+vr.up(rho*contraction))
        if np.all(need<rho):
            # Euclidean node distance <= 3 times largest coordinate distance;
            # weight deviation separate, both include rounding of stored decimals.
            dist = max(vr.up(3*vr.up(float(dx.max())+vr.frac_hi(devx))),
                       vr.up(float(dw.max())+vr.frac_hi(devw)))
            exist = dict(proved=True, mode=mode, dist=float(dist), r=rho,
                         equations=M, unknowns=U, free=U-M, orbits=R,
                         contraction=float(contraction.max()), ratio=float(vr.up((need/rho).max())),
                         pos=True, neg=False, inside=not exterior, outside=exterior,
                         weights_proved="P", quality_proved="PO" if exterior else "PI")
            return stored,exist
        if not np.isfinite(contraction).all() or contraction.max()>=1:
            break
        rho=float(vr.up(rho*2))
    return bad("Krawczyk test failed (|CF| %.3g, contraction %.3g)" % (float(RF.max()),float(contraction.max())))


def prove_equal(n, Xq, Wq):
    """Fixed exact equal-weight proof for arbitrary positive interior ball nodes.

    All nonconstant orthogonal polynomial moments are equations. The
    constant equation holds identically for normalized masses 1/N; hence
    the exact physical weight of every node is 4*pi/(3*N). Only coordinate
    variables are selected by QR, so the resulting existence proof also
    preserves the exact equal-weight property.
    """
    mode = "ball-cartesian-equal"
    R = len(Wq)
    minw = min(Wq)
    r2 = max(sum(t*t for t in p) for p in Xq)
    stored = dict(res_bound=float("inf"), res_ok=False,
                  margin_exact=1-math.sqrt(float(r2)), minw_exact=float(minw),
                  quality_exact=("P" if minw>0 else "N")+("I" if r2<=1 else "O"))

    def bad(reason):
        return stored, dict(proved=False, mode=mode, reason=reason)

    if minw<=0 or r2>=1 or any(w != Wq[0] for w in Wq):
        return bad("requires identical positive stored weights and interior nodes")
    M = math.comb(n+3,3)-1
    U = 3*R
    if M<1 or M>U or not equal_system_fits(n, R, M):
        return bad("fixed-weight system exceeds workspace budget or has too few variables (%d x %d)" % (M,U))
    X = np.array([[int(round(Fraction(t)*(1 << EX))) for t in p] for p in Xq], dtype=object)
    W = np.array([int(round(Fraction(w)*(1 << EW))) for w in Wq], dtype=object)
    devx = max(abs(Fraction(t)-Fraction(int(X[r,a]),1 << EX))
               for r,p in enumerate(Xq) for a,t in enumerate(p))
    devw = max(abs(Fraction(w)-Fraction(int(W[r]),1 << EW)) for r,w in enumerate(Wq))
    if any(abs(t) > (1 << EX) for t in X.flat):
        return bad("dyadic centre outside coordinate bounds")
    stored["res_bound"] = stored_residual(n, X, W, np.ones(R,dtype=int), devx, devw, central=False)
    stored["res_ok"] = bool(stored["res_bound"] <= vr.RES_TOL)
    if not stored["res_ok"]:
        return bad("stored monomial residual too large")
    rr = [(i,j,k) for i in range(n+1) for j in range(n+1-i)
          for k in range(n+1-i-j) if i+j+k]
    assert len(rr)==M
    def centre_system(X):
        ex = integer_factors(X,n)
        scale = []
        Flo,Fhi = np.zeros(M),np.zeros(M)
        Jlo,Jhi = np.zeros((M,U)),np.zeros((M,U))
        # Normalized masses are exactly rational; no pi uncertainty in F or J.
        for j,row in enumerate(rr):
            l = sum(row)
            p,g = row_value_gradient(ex,row)
            e = max(0,max(abs(int(v)).bit_length() for v in p)-EX*l)
            scale.append(e)
            Flo[j],Fhi[j] = vr.ratio_lo_hi(sum(int(v) for v in p),R << (EX*l+e))
            gd = R << (EX*(l-1)+e)
            for r in range(R):
                for t in range(3):
                    Jlo[j,3*r+t],Jhi[j,3*r+t] = vr.ratio_lo_hi(int(g[t][r]),gd)
        del ex
        return scale,Flo,Fhi,Jlo,Jhi
    scale,Flo,Fhi,Jlo,Jhi=centre_system(X)
    # A numerical recentering is only a way of choosing the dyadic proof
    # centre; it is not assumed to be accurate. Re-evaluate the exact
    # interval equations at the new centre and include its displacement
    # from the original stored decimals in the final existence distance.
    try:
        dx0 = np.linalg.lstsq(vr.midpoint(Jlo,Jhi),
                              vr.midpoint(Flo,Fhi), rcond=None)[0]
        if np.all(np.isfinite(dx0)) and np.max(np.abs(dx0)) < 1e-8:
            delta = np.array([int(round(Fraction(float(t))*(1 << EX)))
                              for t in dx0],dtype=object).reshape(R,3)
            Xnew=X-delta
            if all(abs(t) <= (1 << EX) for t in Xnew.flat):
                sc1,fl1,fh1,jl1,jh1=centre_system(Xnew)
                if np.max(np.maximum(abs(fl1),abs(fh1))) < np.max(np.maximum(abs(Flo),abs(Fhi))):
                    X=Xnew
                    scale,Flo,Fhi,Jlo,Jhi=sc1,fl1,fh1,jl1,jh1
    except np.linalg.LinAlgError:
        pass
    devx = max(abs(Fraction(t)-Fraction(int(X[r,a]),1 << EX))
               for r,p in enumerate(Xq) for a,t in enumerate(p))
    Jm = vr.midpoint(Jlo,Jhi)
    norms = np.linalg.norm(Jm,axis=0)
    if not np.all(np.isfinite(norms)):
        return bad("nonfinite Jacobian")
    _,exponents = np.frexp(np.maximum(norms,2.0**-40))
    cs = np.exp2(-exponents.astype(float))
    if not np.all(np.isfinite(cs)):
        return bad("nonfinite column scaling")
    try:
        _,_,piv = qr(Jm*cs,mode="economic",pivoting=True)
        selected = piv[:M]
        c = cs[selected]
        jm,jr = vr.to_midrad(vr.dn(Jlo[:,selected]*c),vr.up(Jhi[:,selected]*c))
        C = np.linalg.inv(jm)
    except np.linalg.LinAlgError:
        return bad("singular coordinate Jacobian")
    fm,fr = vr.to_midrad(Flo,Fhi)
    CFm,CFr = vr.mm_iv(fm[None,:],fr[None,:],C.T)
    RF = vr.up(np.abs(CFm[0])+CFr[0])
    Qm,Qr = vr.mm_iv(jm.T,jr.T,C.T)
    Q = vr.up(vr.up(np.abs(np.eye(M)-Qm.T))+Qr.T)
    Qrows = sum_upper(Q,1)
    if not np.all(np.isfinite(Qrows)) or Qrows.max()>=1:
        return bad("cannot enclose inverse (row norm %.3g)" % Qrows.max())
    Xlo = np.array([[vr.frac_lo(Fraction(int(t),1 << EX)) for t in p] for p in X])
    Xhi = np.array([[vr.frac_hi(Fraction(int(t),1 << EX)) for t in p] for p in X])
    # Exact uniform physical weights are 4*pi/(3*N), enclosed by PI_FR.
    # Include the difference from every original stored decimal in dist.
    wlo,whi = [v*4/(3*R) for v in PI_FR]
    weight_dist = max(max(abs(Fraction(w)-wlo),abs(Fraction(w)-whi)) for w in Wq)
    rho = float(vr.up(max(float(RF.max())*2,1e-30)))
    for _ in range(6):
        dx = np.zeros(U)
        dx[selected] = vr.up(rho*c)
        dx = dx.reshape(R,3)
        lo,hi = vr.dn(Xlo-dx),vr.up(Xhi+dx)
        radius2 = sum_upper(vr.up(np.maximum(abs(lo),abs(hi))**2),1)
        if np.any(radius2>=1):
            return bad("Krawczyk box does not stay strictly interior")
        factors = interval_factors(lo,hi,n)
        Vrows = np.zeros(M)
        # Coordinate Hessian bounds from the existing outward interval recurrence.
        for j,row in enumerate(rr):
            _,h = row_bounds(factors,row,scale[j])
            dh = sum_upper(vr.up(h*dx.T[None,:,:]),1)
            v = vr.up(vr.up(dh.T.reshape(-1)[selected] / R)*c)
            Vrows[j] = sum_upper(v,0)
        extra = vr.ab_bound(C,Vrows[:,None],M)[:,0]
        contraction = vr.up(Qrows+extra)
        need = vr.up(RF+vr.up(rho*contraction))
        if np.all(need<rho):
            dist = max(vr.up(3*vr.up(float(dx.max())+vr.frac_hi(devx))),
                       vr.frac_hi(weight_dist))
            return stored, dict(proved=True, mode=mode, dist=float(dist), r=rho,
                                equations=M, unknowns=U, free=U-M, orbits=R,
                                contraction=float(contraction.max()),
                                ratio=float(vr.up((need/rho).max())),
                                pos=True, neg=False, inside=True, outside=False,
                                weights_proved="P", quality_proved="PI", equal_weights_proved=True)
        if not np.isfinite(contraction).all() or contraction.max()>=1:
            break
        rho=float(vr.up(rho*2))
    return bad("Krawczyk test failed (|CF| %.3g, contraction %.3g)" %
               (float(RF.max()),float(contraction.max())))
