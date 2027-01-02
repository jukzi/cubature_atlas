"""Rigorous positive S² cubature proof using an exact proper icosahedral group.

Only a complete union of exact orbits is accepted. A set of independent
averaged zonal harmonic moments spans the invariant moment space, whose
dimension follows from the rotation characters. The interval contraction
itself certifies the required row rank. Numerical matching and pivoted QR
only choose candidate orbit representatives and equation rows.
"""
from functools import lru_cache
from fractions import Fraction
import math
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import qr
from scipy.spatial import cKDTree
from scipy.special import eval_legendre, eval_jacobi
from flint import arb, arb_mat, fmpq, ctx
from sphere_icosahedral_proof import Q, group

MODE = "sphere-icosahedral-arb"


def A(x):
    x = Fraction(x)
    return arb(fmpq(x.numerator, x.denominator))


def dot(a,b):
    return sum((x*y for x,y in zip(a,b)), arb(0))


def unit(a):
    s = dot(a,a).sqrt()
    if not s > 0:
        raise ArithmeticError("nonpositive chart norm")
    return [x/s for x in a], s


def algebraic(q):
    return A(q.a)+A(q.b)*arb(5).sqrt()


@lru_cache(maxsize=32)
def dimensions(p):
    """Exact character sum for H-invariant homogeneous harmonics."""
    phi = (Q(1)+Q(0,1))/2
    counts = {Q(3):1,Q(-1):15,Q(0):20,phi:12,1-phi:12}
    total = [Q() for _ in range(p+1)]
    for tr,count in counts.items():
        t = tr-1
        prev,cur = Q(2),t
        chi = Q(1)
        total[0] += count*chi
        for l in range(1,p+1):
            chi += cur
            prev,cur = cur,t*cur-prev
            total[l] += count*chi
    ds = []
    for z in total:
        q = z/60
        if q.b != 0 or q.a.denominator != 1 or q.a < 0:
            raise ArithmeticError("invalid invariant dimension")
        ds.append(int(q.a))
    return tuple(ds)


def exact_apply(g,v):
    return tuple(sum((c*x for c,x in zip(row,v)),Q()) for row in g)


def exact_group(orientation):
    # group() has exhausted the exact oriented edges of the algebraic
    # icosahedron, proves orthogonality/determinant and vertex permutation,
    # and counts 60 rotations. Conjugation by a coordinate permutation keeps
    # every group relation and every character exactly.
    _,G,_ = group()
    return tuple(tuple(tuple(g[i][j] for j in orientation) for i in orientation) for g in G)


def float_group(G):
    return np.array([[[float(q.a)+float(q.b)*math.sqrt(5) for q in r] for r in g] for g in G])


def fixed_axis(G, S, p):
    # For a nontrivial stabilizer of a proper rotation group the fixed space
    # is a line. Its spanning vector is a nonzero column of the sum of S.
    columns = [tuple(sum((G[k][i][j] for k in S),Q()) for i in range(3)) for j in range(3)]
    axis = next((v for v in columns if any(x!=0 for x in v)),None)
    if axis is None or any(exact_apply(G[k],axis)!=axis for k in S):
        raise ArithmeticError("invalid stabilizer axis")
    a = np.array([float(q.a)+float(q.b)*math.sqrt(5) for q in axis])
    if a@p < 0:
        axis = tuple(-x for x in axis)
    return axis


def decompose(X,W,G):
    Gf = float_group(G)
    tree = cKDTree(X)
    used = set()
    reps = []
    for i,base in enumerate(X):
        if i in used:
            continue
        p = base/np.linalg.norm(base)
        images = Gf@p
        d,idx = tree.query(images)
        if max(d)>1e-8:
            return None
        members = set(map(int,idx))
        if used.intersection(members) or max(abs(W[j]-W[i]) for j in members)>1e-10:
            return None
        S = [k for k,j in enumerate(idx) if int(j)==i]
        if len(S)*len(members)!=60:
            return None
        if len(S)==1:
            if len(members)!=60:
                return None
            inds = list(range(60))
            axis = None
            chart = tuple(j for j in range(3) if j!=int(np.argmax(np.abs(p))))
        else:
            axis = fixed_axis(G,S,p)
            distinct = {}
            for k,g in enumerate(G):
                distinct[exact_apply(g,axis)] = k
            inds = list(distinct.values())
            if len(inds)!=len(members):
                return None
            chart = ()
        members_by_image = tuple(int(idx[k]) for k in inds)
        if set(members_by_image)!=members or len(set(members_by_image))!=len(inds):
            return None
        reps.append(dict(i=i,axis=axis,chart=chart,images=tuple(inds),members=members_by_image))
        used.update(members)
    return reps if len(used)==len(X) else None


def float_chart(rep,X,Gf):
    if rep['axis'] is not None:
        p = np.array([float(q.a)+float(q.b)*math.sqrt(5) for q in rep['axis']])
    else:
        p = X[rep['i']]
    norm = np.linalg.norm(p)
    p = p/norm
    ts = [(np.eye(3)[k]-p[k]*p)/norm for k in rep['chart']]
    mats = Gf[list(rep['images'])]
    return (mats@p, [mats@t for t in ts])


def select_rows(p, ds, reps, X, W, G):
    """Heuristic row choice; full rank will be proved by the contraction."""
    Gf = float_group(G)
    charts = [float_chart(rep,X,Gf) for rep in reps]
    directions = []
    rng = np.random.default_rng(42)
    for l,num in enumerate(ds):
        if not num:
            continue
        vs = [(1,0,0)] if l==0 else [tuple(int(t) for t in v) for v in rng.integers(-100,101,size=(max(12,5*num),3)) if np.any(v)]
        rows = []
        for v in vs:
            v = np.array(v)/np.linalg.norm(v)
            row = []
            for rep,(xs,ts) in zip(reps,charts):
                t = np.clip(xs@v,-1,1)
                row.append(float(np.sum(eval_legendre(l,t))))
                if ts:
                    dp = (l+1)/2*eval_jacobi(l-1,1,1,t) if l else np.zeros(len(t))
                    row.extend(float(W[rep['i']]*np.sum(dp*(z@v))) for z in ts)
            rows.append(row)
        _,_,piv = qr(np.array(rows).T,mode='economic',pivoting=True)
        directions.extend((l,vs[j]) for j in piv[:num])
    return directions


def chart(rep,Xq,Gb,u,return_norm=False):
    w = u[0]
    if rep['axis'] is not None:
        raw = [algebraic(q) for q in rep['axis']]
    else:
        raw = [A(q) for q in Xq[rep['i']]]
        for k,t in zip(rep['chart'],u[1:]):
            raw[k] += t
    p,r = unit(raw)
    ts = [[(arb(int(a==k))-p[a]*p[k])/r for a in range(3)] for k in rep['chart']]
    mats = [Gb[j] for j in rep['images']]
    geometry = (w, [[dot(row,p) for row in g] for g in mats],
                [[[dot(row,t) for row in g] for g in mats] for t in ts])
    return (*geometry, r) if return_norm else geometry


def legendre(t,l):
    if l==0:
        return arb(1),arb(0)
    a,b = arb(1),t
    da,db = arb(0),arb(1)
    for k in range(1,l):
        a,b = b,((2*k+1)*t*b-k*a)/(k+1)
        da,db = db,((2*k+1)*(a+t*db)-k*da)/(k+1)
    return b,db


def evaluate(rows,reps,Xq,Gb,u):
    charts = []
    j=0
    for rep in reps:
        q = 1+len(rep['chart'])
        charts.append(chart(rep,Xq,Gb,u[j:j+q]))
        j+=q
    F=[]
    J=[]
    for l,z in rows:
        v,_=unit([arb(k) for k in z])
        f=arb(-int(l==0))
        jac=[]
        for w,xs,ts in charts:
            val=arb(0)
            der=[arb(0) for _ in ts]
            for i,x in enumerate(xs):
                a,b=legendre(dot(v,x),l)
                val+=a
                for j,t in enumerate(ts):
                    der[j]+=b*dot(v,t[i])
            f+=w*val
            jac.extend([val]+[w*d for d in der])
        F.append(f);J.extend(jac)
    return arb_mat(len(F),1,F),arb_mat(len(F),len(u),J),charts


def jacobian_box(rows, reps, Xq, Gb, center_J, box, rho):
    """Rigorous derivative variation over the proposed supnorm chart box.

    Evaluating the Legendre recurrence over an interval amplifies dependency
    errors exponentially, even if the arithmetic precision is high. Each
    zonal polynomial P_l(v dot x) has absolute value at most one on S².
    Trigonometric Bernstein along great circles gives spherical gradient
    norm <=l and Hessian operator norm <=l² (symmetric Hessian, diagonal
    bounds). For x=raw/|raw|, chart derivatives satisfy |x_i|<=1/r and
    |x_ij|<=3/r²: differentiate (e_i-x*x_i_coordinate)/r, use |x|=1,
    |d_i r|<=1, and the derivative bound. Here r=|raw|. Rotations preserve
    these inequalities and tangential acceleration is no greater than the
    ambient acceleration. Thus on the full box, each chart derivative of
    the zonal polynomial is <=l/r and second derivative <=(l²+3l)/r².

    Use a rigorous lower bound for r via chart()'s Arb enclosure (which
    encloses the intended rho cube even if the Arb radius rounds up). The
    derivative bounds cover the entire segment from center to any point of
    that cube. The center Jacobian, not an approximate inverse, is widened
    by these exact mean-value bounds; the existing interval contraction
    independently decides proof success. No tolerances change.
    """
    J = arb_mat(center_J)
    charts = []
    col = 0
    for rep in reps:
        t = len(rep['chart'])
        w, xs, ts, r = chart(rep, Xq, Gb, box[col:col+t+1], return_norm=True)
        charts.append((w, xs, ts))
        if t:
            N = len(xs)
            inv_r = 1/r
            for i, (l, _) in enumerate(rows):
                d1 = l*inv_r
                d2 = l*(l+3)*inv_r**2
                dw = N*rho*t*d1
                dx = N*rho*(d1+abs(w)*t*d2)
                J[i,col] += arb(0,dw.abs_upper())
                for j in range(t):
                    J[i,col+1+j] += arb(0,dx.abs_upper())
        col += t+1
    return J, charts


def proof_errors(charts,reps,Xq,Wq,p):
    """Rigorous coordinate/weight closeness, support disjointness and residual.

    A certified nearby exact rule gives a direct bound for monomial and
    normalized spherical-harmonic errors of the original stored decimals.
    """
    area=4*arb.pi()
    err=arb(0)
    ew=arb(0)
    total_dw=arb(0)
    total_w=arb(0)
    for (w,xs,_),rep in zip(charts,reps):
        if not w>0:
            return None
        for x,j in zip(xs,rep['members']):
            diffs=[(a-A(b)).abs_upper() for a,b in zip(x,Xq[j])]
            delta=sum((d*d for d in diffs),arb(0)).sqrt().abs_upper()
            if delta>err:
                err=delta
            dw=(area*w-A(Wq[j])).abs_upper()
            if dw>ew:
                ew=dw
            total_dw+=dw
            total_w+=A(Wq[j])
    # Exact stored rational coordinates are enclosed in disjoint balls around
    # distinct source points. A floating nearest-neighbour candidate is not a
    # proof; prove separation using every pair of exact stored fractions.
    # Grid bins suffice if each coordinate error < 1e-8 and minimum exact
    # L-infinity distance > 1e-7: only adjacent cells could overlap.
    if not err<arb('1e-8'):
        return None
    scale=10**7
    bins={}
    for x in Xq:
        key=tuple(math.floor(a*scale) for a in x)
        for i in range(-1,2):
            for j in range(-1,2):
                for k in range(-1,2):
                    for y in bins.get((key[0]+i,key[1]+j,key[2]+k),()):
                        if max(abs(a-b) for a,b in zip(x,y))<=Fraction(1,scale):
                            return None
        bins.setdefault(key,[]).append(x)
    # Monomial |x^alpha| Lipschitz <= p*(1+err)^p in Euclidean norm.
    mono=(total_dw+total_w*p*err*(1+err)**p)/area
    # Normalizing the stored point to the sphere moves it by <= err; chord
    # length <=2err, great-circle distance <= 2*chord (err<1e-8).
    # Addition theorem gives sqrt(2l+1) for normalized harmonic magnitude
    # and sqrt(l(l+1)(2l+1)) for normalized tangential gradient.
    harmonic=(total_dw*(arb(2*p+1).sqrt())+total_w*4*err*(arb(p*(p+1)*(2*p+1)).sqrt()))/area
    bound=max(mono.abs_upper(),harmonic.abs_upper())
    if not bound<arb('1e-11'):
        return None
    # Round upwards conservatively (one nextafter beyond float rounding).
    up=lambda v:math.nextafter(float(v.abs_upper()),math.inf)
    return up(max(err,ew)),up(bound)


def memory_fits(p, k, N, precision):
    """Budget the dense Arb systems and orbit charts from available RAM.

    Leave half available memory to other work, including simultaneous
    searches. Degree changes runtime and conditioning, not proof validity.
    Count retained/temporary matrices, Python chart objects, exact character
    recurrence, stored coordinates, and the heuristic QR workspace.
    """
    code_dir = str(Path(__file__).resolve().parents[1] / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    try:
        from search_memory import available_ram_bytes
        free = available_ram_bytes()
    except ImportError:
        return False
    entry = precision//8 + 128
    need = (20*k*k*entry + 64*N*entry + 256*(p+1)
            + 32*(5*k+12)*k + 128*1024**2)
    return free is not None and need <= free//2


def prove(p,Xq,Wq,debug=False):
    """Try a deterministic exact interval proof for a complete Y orbit set.

    No required metadata; source identity and rule IDs do not affect proof.
    Resource-aware size check; large systems may still fail conditioning.
    """
    if p < 1 or int(p) != p or not Wq or len(Xq)!=len(Wq) or any(len(x)!=3 for x in Xq) or min(Wq)<=0:
        return None
    p = int(p)
    N = len(Wq)
    # The invariant harmonics contain one row of each degree 6a; at
    # most three variables per stored point. This rejects impossible
    # dimensions before allocating the exact character recurrence.
    if p//6+1 > 3*N:
        return None
    precision = max(256, 4*p+64)
    if not memory_fits(p, 0, N, precision):
        return None
    ds=dimensions(p)
    k=sum(ds)
    if k > 3*N or not memory_fits(p, k, N, precision):
        return None
    # Match the normal sphere-quality tolerance on the actual stored data.
    if any(abs(sum(v*v for v in x)-1)>Fraction(1,10**12) for x in Xq):
        return None
    old=ctx.prec
    try:
        X=np.array(Xq,dtype=float)
        W=np.array(Wq,dtype=float)/(4*math.pi)
        if not np.isfinite(X).all() or not np.isfinite(W).all():
            return None
        for orientation in ((0,1,2),(1,0,2)):
            G=exact_group(orientation)
            reps=decompose(X,W,G)
            if reps is not None:
                break
        else:
            return None
        if sum(1+len(r['chart']) for r in reps)!=k:
            return None
        rows=select_rows(p,ds,reps,X,W,G)
        if len(rows)!=k:
            return None
        ctx.prec=precision
        Gb=[[[algebraic(q) for q in row] for row in g] for g in G]
        # Center exactly dyadic by taking the Arb midpoint of normalized
        # weights, then certify around that point. Coordinates remain exact
        # rational bases; no numerical fitting.
        u=[]
        for rep in reps:
            w=(A(Wq[rep['i']])/(4*arb.pi())).mid()
            u.extend([w]+[arb(0) for _ in rep['chart']])
        F,J,_=evaluate(rows,reps,Xq,Gb,u)
        if debug: print('center residual', max(float(F[i,0].abs_upper()) for i in range(k)),flush=True)
        inv=J.inv()
        C=arb_mat(k,k,[inv[i,j].mid() for i in range(k) for j in range(k)])
        CF=C*F
        r=max(CF[i,0].abs_upper() for i in range(k))
        rho=max(arb((1,-180)),(4*r).abs_upper())
        for _ in range(5):
            if not rho < arb('1e-9'):
                return None
            box=[a+arb(0,rho) for a in u]
            Jb,charts=jacobian_box(rows,reps,Xq,Gb,J,box,rho)
            Iminus=arb_mat(k,k,[arb(int(i==j)) for i in range(k) for j in range(k)])-C*Jb
            q=max(sum((Iminus[i,j].abs_upper() for j in range(k)),arb(0)).abs_upper() for i in range(k))
            if debug: print('radius',float(rho),'CF',float(r),'q',float(q),flush=True)
            if q<1 and r+rho*q<rho:
                # The mean value theorem on the entire box gives a strict
                # self-map/contraction for u-C*F(u); q<1 also makes CJ
                # invertible. Therefore J has k independent rows. The
                # averaged zonal harmonics belong to the k-dimensional
                # invariant harmonic space, and their moment functionals are
                # independent (any relation would give dependent derivatives).
                # They thus span it; exact invariance of all orbit images
                # gives zero residual for every harmonic through p.
                bounds=proof_errors(charts,reps,Xq,Wq,p)
                if bounds is None:
                    return None
                dist,res=bounds
                return dict(proved=True,mode=MODE,r=float(rho),equations=k,unknowns=k,dist=dist,pos=True,neg=False,inside=True,outside=False,weights_proved='P',quality_proved='PI',contraction=math.nextafter(float(q),math.inf),res_bound=res)
            if not q<1:
                return None
            rho=(2*rho).abs_upper()
    except (ArithmeticError,ValueError,ZeroDivisionError,OverflowError,MemoryError):
        return None
    finally:
        ctx.prec=old
    return None
