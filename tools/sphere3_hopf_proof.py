"""Certify regular Hopf-fiber products by the ordinary S² interval proof.

For m>n all nonzero circle Fourier modes of a polynomial of degree n
cancel. The balanced monomials are products of at most floor(n/2)
complex bilinears, hence polynomials in the S² Hopf coordinates. The Haar
pushforward is the uniform sphere measure. Prove the projected base, then
rigorously enclose its regular fiber lift and match every stored point.
The candidate ordering only proposes groups; metadata is not trusted.
"""
from fractions import Fraction as F
import math

import numpy as np
from scipy.spatial import cKDTree

from verify_4d import CLASS_TOL, _aq, up


def _upper(x):
    m, e = x.abs_upper().man_exp()
    return F(int(m)) * F(2) ** int(e)


def _project_equal_fibers(n, X):
    """Propose equal-size Hopf fibers (order independent). No proof here."""
    norm = np.linalg.norm(X,axis=1)
    if np.any(norm<=0) or not np.isfinite(norm).all():
        return None
    a,b,c,d = (X/norm[:,None]).T
    H = np.column_stack((2*(a*c+b*d),2*(b*c-a*d),a*a+b*b-c*c-d*d))
    tree = cKDTree(H)
    groups = []
    base = []
    used = set()
    m = None
    for i,x in enumerate(H):
        if i in used:
            continue
        j = sorted(tree.query_ball_point(x,1e-8,p=np.inf))
        if m is None:
            m = len(j)
        if m<=n or len(j)!=m or any(k in used for k in j):
            return None
        used.update(j)
        groups.append(j)
        # Using a representative only proposes the center. All individual
        # projected nodes and phases are verified by the final match.
        base.append(x)
    if len(used)!=len(X) or not groups or len(base)<(n//4+1)**2:
        return None
    return m,groups,np.asarray(base)


def prove_equal_hopf_product(n,Xq,Wq):
    """Strictly uniform exact weights, with an independent fixed-EQW base proof.

    Equal stored weights alone are not a proof of exact equal weights.
    Recognition is only a proposal; a complete fixed-weight Krawczyk base
    witness and the rigorously reconstructed regular m-gon in each fiber
    must match every supplied node. A phase may be chosen independently per
    fiber; the circle average is independent of it. No source-specific data.
    """
    if n<4 or len(Xq)!=len(Wq) or not Wq or min(Wq)<=0 or len(set(Wq))!=1:
        return None
    count = len(Xq)
    X = np.array(Xq,dtype=float)
    if X.shape!=(count,4) or not np.isfinite(X).all():
        return None
    layout = _project_equal_fibers(n,X)
    if layout is None:
        return None
    m,groups,base = layout
    from sphere2_equal_orbit_proof import prove
    from flint import arb,ctx
    try:
        with ctx.workprec(160):
            stats,boxes = prove(base,n//2)
            trig = [(arb(2*j)/m).sin_cos_pi() for j in range(m)]
            bound = max(abs(w-F(1,count)) for w in Wq)
            for i,(p,indices) in enumerate(zip(boxes,groups)):
                x,y,z = p
                # The gauge is chosen from the proposed base, away from
                # the singular chart. Arb must certify positive root.
                seed = [_aq(v) for v in Xq[indices[0]]]
                if base[i,2]>=0:
                    ar = ((1+z)/2).sqrt()
                    ai = arb(0)
                    if not ar>0:
                        return None
                    br = x/(2*ar)
                    bi = -y/(2*ar)
                    pr,pi = seed[:2]
                else:
                    br = ((1-z)/2).sqrt()
                    bi = arb(0)
                    if not br>0:
                        return None
                    ar = x/(2*br)
                    ai = y/(2*br)
                    pr,pi = seed[2:]
                phase_norm = (pr*pr+pi*pi).sqrt()
                if not phase_norm>0:
                    return None
                pr,pi = pr/phase_norm,pi/phase_norm
                points = []
                for s,c in trig:
                    co,si = pr*c-pi*s,pr*s+pi*c
                    points.append((ar*co-ai*si,ar*si+ai*co,br*co-bi*si,br*si+bi*co))
                mids = np.array([[float(v.mid()) for v in row] for row in points])
                _,match = cKDTree(mids).query(X[indices],p=np.inf)
                if len(set(match))!=m:
                    return None
                for idx,j in zip(indices,match):
                    bound = max(bound,*(_upper(_aq(v)-u) for v,u in zip(Xq[idx],points[j])))
                if bound>F(CLASS_TOL):
                    return None
        # The exact base witness proves distinct projected nodes. Each
        # regular m-gon has unique unit-circle vertices and each Hopf
        # fiber is injective, so these m*nb exact points are distinct.
        return dict(proved=True,mode='exact-sphere3-equal-hopf-product',dist_exact=bound,dist=up(bound),pos=True,neg=False,equal_weights_proved=True,base_equations=stats['equations'],base_coordinate_variables=stats['coordinate_variables'],base_frozen_coordinates=stats['coordinate_variables']-stats['equations'],base_basis=stats['basis_kind'],base_group=stats['group'],base_contraction=stats['contraction'],fiber_size=m)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError,OverflowError):
        return None

def prove_hopf(n, Xq, Wq):
    try:
        equal = prove_equal_hopf_product(n,Xq,Wq)
    except (ArithmeticError,ValueError,MemoryError,np.linalg.LinAlgError):
        equal = None
    if equal is not None:
        return equal
    m = n + 1
    count = len(Xq)
    if n < 4 or not count or count != len(Wq) or count % m or min(Wq) <= 0:
        return None
    nb = count // m
    if nb < (n//4+1)**2:
        return None
    # Propose one base point per contiguous group. Exact rational Hopf
    # projection of a normalized stored quaternion, no floating-point fit.
    X = np.array(Xq, dtype=float)
    a, b, c, d = X.T
    H = np.column_stack((2*(a*c+b*d), 2*(b*c-a*d), a*a+b*b-c*c-d*d))
    if np.max(np.abs(H.reshape(nb, m, 3)-H[::m, None, :])) > 1e-8:
        return None
    from verify_sphere import check, PI_FR
    from flint import arb, ctx
    base = []
    weights = []
    for i in range(0, count, m):
        a, b, c, d = Xq[i]
        rr = a*a+b*b+c*c+d*d
        if not rr:
            return None
        base.append((2*(a*c+b*d)/rr, 2*(b*c-a*d)/rr, (a*a+b*b-c*c-d*d)/rr))
        weights.append(2*(PI_FR[0]+PI_FR[1])*sum(Wq[i:i+m]))
    try:
        stored, proof = check(n//2, base, weights)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return None
    if not stored['res_ok'] or not proof.get('proved') or not proof.get('pos'):
        return None
    delta = proof.get('dist')
    if delta is None or not math.isfinite(delta) or delta < 0 or delta > CLASS_TOL:
        return None
    # The ordinary sphere proof bounds distance from float inputs. Include conversion
    # error from exact projection/weight rational inputs separately.
    radius = F(delta) + max(abs(v-F(float(v))) for v in weights+[v for p in base for v in p])
    with ctx.workprec(180):
        A = arb
        ball = lambda v: _aq(v) + A(0, _aq(radius))
        trig = [(A(2*j)/m).sin_cos_pi() for j in range(m)]
        nodes, wts = [], []
        for p,w in zip(base,weights):
            x,y,z = map(ball,p)
            if p[2] >= 0:
                ar = ((1+z)/2).sqrt()
                ai = A(0)
                br = x/(2*ar)
                bi = -y/(2*ar)
            else:
                br = ((1-z)/2).sqrt()
                bi = A(0)
                ar = x/(2*br)
                ai = y/(2*br)
            weight = ball(w)/(4*A.pi()*m)
            if not weight > 0:
                return None
            for s,c in trig:
                nodes.append((ar*c-ai*s, ar*s+ai*c, br*c-bi*s, br*s+bi*c))
                wts.append(weight)
        mid = np.array([[float(v.mid()) for v in p] for p in nodes])
        _, match = cKDTree(mid).query(X,p=np.inf)
        if len(set(match)) != count:
            return None
        bound = max(max(_upper(_aq(v)-u) for v,u in zip(p,nodes[j])) for p,j in zip(Xq,match))
        bound = max(bound,max(_upper(_aq(w)-wts[j]) for w,j in zip(Wq,match)))
        if bound > F(CLASS_TOL):
            return None
        # All enclosures correspond to different exact nodes. Exact
        # coordinate comparisons; sorting merely avoids distant pairs.
        ordered = sorted(Xq)
        for i,p in enumerate(ordered):
            for k in range(i+1,count):
                q = ordered[k]
                if q[0]-p[0] > 2*bound:
                    break
                if max(abs(x-y) for x,y in zip(p,q)) <= 2*bound:
                    return None
        return dict(proved=True,mode='exact-sphere3-hopf-product',dist_exact=bound,dist=up(bound),pos=True,neg=False)
