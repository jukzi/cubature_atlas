#!/usr/bin/env python3
"""Certify a common exact node set for a d-2/d embedded cubature pair.

This is deliberately independent of the single-rule verifier. Two separate
existence proofs would not prove the nesting of the exact solutions. This
module either constructs one exact rational witness for both systems, proves
lower weight solvability for *every* upper witness in the upper proof's node
boxes, or proves a zero of a joint moment system on shared coordinates.

The lower stored moment residual is bounded with Arb. The usual Atlas
1e-11 relative moment tolerance and stored-node geometry convention apply;
positive/negative weight signs of both nearby exact rules are certified.
Failure means unavailable, not impossibility. No source rule is modified.
"""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.linalg import qr
from flint import arb, arb_mat, fmpq, ctx

from rule_io import _Number, exact_content_sha, unpack_rule
from add_interpolation import memory_budget

DIM = {
    'interval': 1, 'triangle': 2, 'square': 2, 'disk': 2, 'sphere': 3,
    'torus': 3, 'tetra': 3, 'cube': 3, 'pyramid': 3, 'prism': 3,
    'cone': 3, 'cylinder': 3, 'shell': 3, 'ball': 3, 'hypersphere': 4,
    'sphere3': 4, 'pentatope': 4, 'tesseract': 4, 'hyperball': 4,
    'line_gauss':1, 'plane_gauss':2, 'space_gauss':3, 'hyperspace_gauss':4,
}
BOX = {'interval', 'square', 'cube', 'tesseract'}
GAUSSIAN = {'line_gauss', 'plane_gauss', 'space_gauss', 'hyperspace_gauss'}
SIMPLEX = {'triangle', 'tetra', 'pentatope'}
SURFACE = {'sphere', 'sphere3', 'hypersphere', 'torus'}
RATIONAL = BOX | SIMPLEX | {'pyramid', 'prism'}
RES_TOL = Fraction(1, 10**11)
INSIDE_TOL = 1e-12


def indices(dom, n, independent=False):
    """Complete monomial basis; optionally quotient by the surface identity."""
    exps = [()]
    for _ in range(DIM[dom]):
        exps = [t+(k,) for t in exps for k in range(n-sum(t)+1)]
    if independent and dom in SURFACE:
        # On the sphere eliminate the square of the first coordinate, on
        # the torus its fourth power. Identities preserve total degree.
        cap = 4 if dom == 'torus' else 2
        exps = [t for t in exps if t[0] < cap]
    return exps


def dimension(dom, n, independent=False):
    d = DIM[dom]
    count = math.comb(n+d, d)
    if independent and dom in SURFACE:
        cap = 4 if dom == 'torus' else 2
        if n >= cap:
            count -= math.comb(n+d-cap, d)
    return count


def dfact(n):
    return math.prod(range(n, 0, -2))


def moment(dom, t):
    """Return exact coefficient and power of pi for the physical integral."""
    k = sum(t)
    d = len(t)
    if dom in BOX:
        return math.prod(Fraction(0) if a % 2 else Fraction(2, a+1) for a in t), 0
    if dom in SIMPLEX:
        return Fraction(math.prod(math.factorial(a) for a in t), math.factorial(k+d)), 0
    if dom == 'prism':
        a, b, c = t
        return (Fraction(0) if c % 2 else Fraction(2*math.factorial(a)*math.factorial(b),
                            (c+1)*math.factorial(a+b+2))), 0
    if dom == 'pyramid':
        from pyramid import moment as exact
        return exact(*t), 0
    if dom in {'cylinder', 'cone'}:
        from volume_proof import moment_over_pi
        return moment_over_pi(dom, *t), 1
    if dom == 'torus':
        from torus_proof import moment_over_pi2
        return moment_over_pi2(*t), 2
    # Surface of the sphere in R^d: the angular integral is the
    # area times prod((a_i-1)!!)/(d(d+2)...(d+sum(a)-2)).
    if dom in {'disk', 'ball', 'hyperball', 'sphere', 'sphere3', 'hypersphere', 'shell'}:
        area = {2: Fraction(2), 3: Fraction(4), 4: Fraction(2)}[d]
        pi_power = 1 if d <= 3 else 2
        if any(a % 2 for a in t):
            return Fraction(0), pi_power
        q = area * Fraction(math.prod(dfact(a-1) for a in t), math.prod(range(d, d+k, 2)))
        if dom not in SURFACE:
            q /= d+k
            if dom == 'shell':
                q *= 1-Fraction(1, 2)**(d+k)
        return q, pi_power
    raise ValueError(f'unknown domain {dom}')


def ball(q):
    q = Fraction(q)
    return arb(fmpq(q.numerator, q.denominator))


def target(dom, e):
    if dom in GAUSSIAN:
        if any(a%2 for a in e):
            return arb(0)
        return gaussian_abs(e)
    q, pi_power = moment(dom, e)
    return ball(q) * arb.pi()**pi_power


def gaussian_abs(e):
    # Exact absolute moments Gamma((a+1)/2); the coefficient is rational.
    p = arb(1)
    for a in e:
        if a%2:
            p *= math.factorial((a-1)//2)
        else:
            p *= ball(Fraction(dfact(a-1),2**(a//2)))*arb.pi().sqrt()
    return p


def upper_float(b):
    """Outward-rounded nonnegative Arb endpoint as a JSON-safe float."""
    f = float(b.upper())
    if not math.isfinite(f) or f < 0:
        raise ValueError('nonfinite interval bound')
    return 0.0 if b.upper() == 0 else float(np.nextafter(f, np.inf))


def powers(x, n):
    rows = []
    for v in x:
        row = [1]
        for _ in range(n):
            row.append(row[-1]*v)
        rows.append(row)
    return rows


def ev(tab, e):
    return math.prod(t[k] for t, k in zip(tab, e))


def derivative(tab, e, axis):
    if not e[axis]:
        return 0
    return e[axis]*math.prod(t[k-(i == axis)] for i, (t, k) in enumerate(zip(tab, e)))


def stored_residual(dom, n, X, W):
    """Certified maximum of all stored monomial residuals, as in the build.

    Torus rows are divided by 3^(a+b), the same scale used by the build.
    No quotient is used for rounded Cartesian surface coordinates.
    """
    tab = [powers([ball(v) for v in p], n) for p in X]
    wb = list(map(ball, W))
    volume = target(dom, (0,)*DIM[dom])
    bound = arb(0)
    for e in indices(dom, n):
        err = abs(sum(v*ev(t, e) for t, v in zip(tab, wb))-target(dom, e)) / volume
        if dom == 'torus':
            err /= 3**(e[0]+e[1])
        if dom in GAUSSIAN:
            err /= gaussian_abs(e)
        if err.upper() > bound:
            bound = err.upper()
    return bound


def exact_lower_degree(dom, degree, X, W, threshold=0):
    """Exhibit a next-degree residual interval bounded away from zero."""
    tabs = [powers(p, degree+1) for p in X]
    volume = target(dom,(0,)*DIM[dom])
    for e in indices(dom, degree+1):
        if sum(e) == degree+1:
            r = (sum(v*ev(t,e) for v,t in zip(W,tabs))-target(dom,e))/volume
            if dom=='torus':
                r /= 3**(e[0]+e[1])
            if dom in GAUSSIAN:
                r /= gaussian_abs(e)
            if r > threshold or r < -threshold:
                return True
    if dom in SIMPLEX and degree >= 18:
        # Absolute monomial moments at high degree can be tiny even for a
        # distinctly inexact next degree. A normalized Jacobi marginal
        # polynomial gives the same kind of witness as the stock numerical
        # L2 basis, enclosed here by Arb rather than floating point.
        # Uniform d-simplex probability has marginal d*(1-t)^(d-1) dt.
        # P_m^(d-1,0)(2t-1) is orthogonal to lower degrees and has
        # squared probability norm d/(2*m+d).
        return simplex_marginal_defect(dom, degree+1, X, W, threshold)

    if degree >= 18 and dom in {'square', 'cube', 'tesseract', 'sphere', 'sphere3', 'disk'}:
        return symmetric_marginal_defect(dom, degree+1, X, W, threshold)
    return False


def symmetric_marginal_defect(dom, m, X, W, threshold):
    """Test a degree-m polynomial of zero mean and unit RMS under the marginal."""
    # The box and S² coordinates are uniform on [-1,1]. Disk and S³
    # coordinates have density 2 sqrt(1-x²)/pi. Their orthonormal bases
    # are sqrt(2m+1) P_m and U_m, respectively. Keep the recurrence in Arb.
    uniform = dom in {'square', 'cube', 'tesseract', 'sphere'}
    if not uniform and dom not in {'disk', 'sphere3'}:
        raise ValueError('unsupported marginal')
    volume = target(dom, (0,)*DIM[dom])
    scale = (arb(2*m+1).sqrt() if uniform else arb(1)) / volume
    for axis in range(DIM[dom]):
        residual = arb(0)
        for point, weight in zip(X, W):
            x = point[axis]
            prev = arb(1)
            cur = x if uniform else 2*x
            for k in range(2, m+1):
                if uniform:
                    prev, cur = cur, ((2*k-1)*x*cur - (k-1)*prev)/k
                else:
                    prev, cur = cur, 2*x*cur - prev
            residual += weight*cur
        residual *= scale
        if residual > threshold or residual < -threshold:
            return True
    return False


def simplex_marginal_defect(dom, m, X, W, threshold):
    d = DIM[dom]
    volume = target(dom, (0,)*d)
    coefficients = [math.comb(m+d-1, k)*math.comb(m, m-k) for k in range(m+1)]
    scale = (arb(2*m+d)/d).sqrt()/volume
    for axis in range(d):
        r = arb(0)
        for p, w in zip(X, W):
            t = p[axis]
            v = sum(c*(t-1)**(m-k)*t**k for k, c in enumerate(coefficients))
            r += w*v
        r *= scale
        if r > threshold or r < -threshold:
            return True
    return False


def read_input(rule_path):
    raw = Path(rule_path).read_text(encoding='utf8')
    # Number tokens must be read exactly, including the embedded weights.
    r = unpack_rule(json.loads(raw, parse_float=_Number, parse_int=_Number))
    return raw, r


def digest(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def proof_input_sha(rule):
    """Binding of exact decimal upper coordinates, weights, both degrees and signs."""
    e = rule['embedding']
    core = [rule.get(k) for k in ('domain','degree','quality','nodes','weights')]
    lower = [e.get(key) for key in ('degree', 'points', 'quality', 'weights', 'status')]
    if e.get('extra_nodes'):
        lower.append(e['extra_nodes']) # preserve the original fully embedded digest
    return digest(json.dumps([core, lower], ensure_ascii=True, separators=(',', ':')))


def upper_proof_digest(proof):
    # Exclude timestamps and path names; include all mathematical data.
    data = {k: proof.get(k) for k in ('sha', 'domain', 'degree', 'points', 'quality',
                                     'stored', 'exist', 'ok_stored', 'ok_exist')}
    return digest(json.dumps(data, sort_keys=True, separators=(',', ':')))


def read_upper_proof(rule_path, upper_proof=None):
    if upper_proof is None:
        try:
            upper_proof = json.loads(Path(rule_path).with_suffix('.proof').read_text(encoding='utf8'))
        except (OSError, ValueError):
            return None
    elif isinstance(upper_proof, (str, Path)):
        upper_proof = json.loads(Path(upper_proof).read_text(encoding='utf8'))
    return upper_proof


def checked_upper(rule, proof):
    """The standard strict high sidecar must match exact stored core bytes."""
    if not isinstance(proof, dict) or not proof.get('ok_stored') or not proof.get('ok_exist'):
        return False
    try:
        ex = proof['exist']
        return (proof['sha'] == exact_content_sha(rule) and proof['domain'] == rule['domain']
                and int(proof['degree']) == int(rule['degree'])
                and int(proof['points']) == int(rule['points'])
                and proof['quality'] == rule['quality'] == ex['quality_proved']
                and ex['proved'] is True and math.isfinite(float(ex['dist']))
                and float(ex['dist']) >= 0
                and (ex.get('pos') is True if rule['quality'][0] == 'P' else ex.get('neg') is True))
    except (ValueError, KeyError, TypeError):
        return False


def valid_certificate(rule, path=None):
    """Check a cached certificate's exact input binding and upper proof dependency.

    Pass the path whenever the rule has been parsed as binary64 (otherwise
    the exact decimal input cannot be recovered). This checks cache identity,
    not the mathematical proof anew; CI must run certify on changed inputs.
    """
    try:
        if path is None:
            path = rule.get('_path')
        if path is not None:
            _, rule = read_input(path)
        if 'weights' not in rule:
            rule = unpack_rule(rule)
        e = rule['embedding']
        p = e['certificate']
        if (not isinstance(p, dict) or e['status'] != 'found' or p.get('status') != 'proven'
                or p.get('proved') is not True or 'reason' in p
                or p.get('sha') != proof_input_sha(rule)
                or not 0 <= Fraction(p['stored_res_bound']) <= RES_TOL or Fraction(p['dist']) < 0):
            return False
        if p['mode'] == 'joint-newton-cotes-rational':
            return rule.get('family')=='newton_cotes' and rule['domain']=='interval' and not e.get('extra_nodes') and not p.get('proof_sha')
        if p['mode'] in ('upper-box-lower-weights', 'joint-simplex-centroid'):
            proof = read_upper_proof(path) if path is not None else None
            if not checked_upper(rule, proof) or p.get('proof_sha') != upper_proof_digest(proof):
                return False
            if p['mode'] == 'joint-simplex-centroid':
                dom,n,X,W,ix,w,q,qlow = validate_input(rule)
                shared = [i for i in ix if i < len(W)]
                return (dom in {'triangle','tetra'} and q == qlow == 'PI'
                        and len(shared) == 1
                        and X[shared[0]] == (Fraction(1,DIM[dom]+1),)*DIM[dom])
            return True
        if p['mode']=='joint-torus-frozen-points':
            return rule['domain']=='torus' and rule['quality']==e['quality']=='PI' and not p.get('proof_sha')
        if p['mode']=='joint-axis-signed-permutation-krawczyk':
            return rule['domain'] in {'cone','cylinder'} and rule['quality'].endswith('I') and e['quality'].endswith('I') and not p.get('proof_sha')
        if p['mode']=='joint-d2-partial-krawczyk':
            return rule['domain']=='disk' and not p.get('proof_sha')
        if p['mode']=='joint-signed-permutation-krawczyk':
            return rule['domain'] in {'square','cube','tesseract','shell','hyperball','plane_gauss','space_gauss','hyperspace_gauss'} and not e.get('extra_nodes') and not p.get('proof_sha')
        if p['mode']=='joint-d4-pyramid-krawczyk':
            return rule['domain']=='pyramid' and not e.get('extra_nodes') and not p.get('proof_sha')
        if p['mode']=='joint-b4-sphere-krawczyk':
            return rule['domain']=='sphere3' and not e.get('extra_nodes') and not p.get('proof_sha')
        sphere_modes = {
            'joint-b3-sphere-krawczyk': ('sphere', False),
            'joint-partial-b3-sphere-krawczyk': ('sphere', True),
            'joint-partial-b4-sphere-krawczyk': ('sphere3', True),
        }
        if p['mode'] in sphere_modes:
            domain, partial = sphere_modes[p['mode']]
            return (rule['domain'] == domain and bool(e.get('extra_nodes')) == partial
                    and rule['quality'].endswith('I') and e['quality'].endswith('I')
                    and not p.get('proof_sha'))
        if p['mode']=='joint-partial-signed-permutation-krawczyk':
            return rule['domain'] in {'square','cube','tesseract','ball','hyperball','shell','plane_gauss','space_gauss','hyperspace_gauss'} and bool(e.get('extra_nodes')) and not p.get('proof_sha')
        if p['mode']=='joint-gaussian-algebraic-witness':
            return (rule.get('family')=='vanzandt_gaussian_2019' and rule['domain']=='hyperspace_gauss'
                    and (int(rule['degree']),int(rule['points']),int(e['points'])) in ((4,16,6),(5,23,11))
                    and not e.get('extra_nodes') and not p.get('proof_sha'))
        if p['mode']=='joint-surface-orbit-algebraic':
            layout = (rule['domain'], int(rule['degree']), int(rule['points']), int(e['points']), len(e.get('extra_nodes',[])))
            return layout in (('sphere3',5,24,8,0),('sphere',11,50,38,24)) and not p.get('proof_sha')
        if p['mode']=='joint-f4-sphere3-exact':
            return rule['domain']=='sphere3' and (int(rule['degree']),int(rule['points']),int(e['points']))==(7,48,24) and not e.get('extra_nodes') and not p.get('proof_sha')
        if p['mode']=='joint-published-rational-witness':
            return (rule.get('family')=='grundmann_moller_1978' and rule['domain'] in SIMPLEX
                    and not e.get('extra_nodes') and not p.get('proof_sha'))
        if p['mode']=='joint-published-quadratic-witness':
            return (rule.get('family')=='cools_haegemans_1988' and rule['domain']=='triangle'
                    and not e.get('extra_nodes') and not p.get('proof_sha'))
        return p['mode'] in ('joint-rational-witness', 'joint-krawczyk', 'joint-central-krawczyk', 'joint-surface-krawczyk', 'interpolatory-exact') and not p.get('proof_sha')
    except (ValueError, KeyError, TypeError, OSError, ZeroDivisionError, AttributeError):
        return False


def weight_signs(q, w):
    """Every chosen support weight remains nonzero, and the declared P/N matches."""
    lower = [v > 0 for v in w]
    upper = [v < 0 for v in w]
    return all(a or b for a, b in zip(lower, upper)) and (all(lower) if q[0] == 'P' else any(upper))


def support_disjoint(X, radius):
    """An exact test: no two closed coordinate boxes can represent the same node."""
    R = Fraction(radius)*2
    ordered = sorted(X)
    for i, p in enumerate(ordered):
        for j in range(i+1, len(ordered)):
            q = ordered[j]
            if q[0]-p[0] > R:
                break
            if max(abs(x-y) for x, y in zip(p, q)) <= R:
                return False
    return True


def validate_input(rule):
    dom = rule['domain']
    n = int(rule['degree'])
    low = rule['embedding']
    X = [tuple(Fraction(v) for v in p) for p in rule['nodes']]
    W = [Fraction(v) for v in rule['weights']]
    if any(len(p) != DIM[dom] for p in X) or len(X) != len(W) or len(W) != int(rule['points']):
        raise ValueError('invalid upper dimensions')
    if low['status'] != 'found' or n < 3 or int(low['degree']) != n-2:
        raise ValueError('expected a found pair of degrees d-2/d, d >= 3')
    if len(set(X)) != len(X):
        raise ValueError('upper nodes are not distinct')
    rows = low['weights']
    k = int(low['points'])
    ix = [int(i) for i, _ in rows]
    w = [Fraction(v) for _, v in rows]
    extra = low.get('extra_nodes',[])
    if not isinstance(extra,list) or any(not isinstance(p,list) or len(p)!=DIM[dom]+1 for p in extra):
        raise ValueError('invalid lower-only node rows')
    if not (k == len(ix)+len(extra) and len(ix)==len(set(ix)) and ix and min(ix)>=0 and max(ix)<len(X)):
        raise ValueError('expected distinct shared upper indices and the declared lower node count')
    if not 0<k<len(W):
        raise ValueError('lower rule must have fewer nodes than the upper rule')
    # No silently truncated index: JSON decimal 1.1 cannot name node 1.
    if any(Fraction(i) != j for (i, _), j in zip(rows, ix)):
        raise ValueError('noninteger node index')
    # One coordinate block for the union. Low-only nodes are appended and
    # their indices enter only the lower moment system; no upper zero weights.
    ix += list(range(len(X),len(X)+len(extra)))
    X += [tuple(Fraction(v) for v in p[:-1]) for p in extra]
    w += [Fraction(p[-1]) for p in extra]
    if len(set(X))!=len(X):
        raise ValueError('lower-only nodes must be distinct from all other nodes')
    q, qlow = rule['quality'], low['quality']
    if q not in ('PI', 'PO', 'NI', 'NO') or qlow not in ('PI', 'PO', 'NI', 'NO'):
        raise ValueError('missing or invalid weight quality')
    if not weight_signs(q, W) or not weight_signs(qlow, w):
        raise ValueError('weight quality disagrees with stored values')
    if rule.get('family')=='embedded' and (q!='PI' or qlow!='PI'):
        raise ValueError('the Atlas embedded family requires both rules to be PI')
    # Geometry is checked on the stored points, like the standard proof.
    from build_atlas import margin
    x = np.asarray(X, dtype=float)
    for xs, quality in ((x[:len(W)], q), (x[ix], qlow)):
        inside = margin('sphere3' if dom == 'hypersphere' else dom, xs) >= -INSIDE_TOL
        if inside != quality.endswith('I'):
            raise ValueError('stored node geometry disagrees with quality')
    return dom, n, X, W, ix, w, q, qlow


def rational_witness(dom, n, X, W, ix, w, q, qlow):
    if dom not in RATIONAL:
        return None
    # Reconstruct a single rational coordinate set (as in the ordinary
    # verifier's rational witness route). Never approximate the equations.
    xx = [tuple(v.limit_denominator(10**6) for v in p) for p in X]
    ww = [v.limit_denominator(10**6) for v in W]
    ll = [v.limit_denominator(10**6) for v in w]
    distance = max([abs(x-y) for p, r in zip(X, xx) for x, y in zip(p, r)]
                   + [abs(a-b) for a,b in zip(W, ww)] + [abs(a-b) for a,b in zip(w, ll)])
    if distance > Fraction(1, 10**12) or len(set(xx)) != len(xx) or not weight_signs(q, ww) or not weight_signs(qlow, ll):
        return None
    tabs = [powers(p, n) for p in xx]
    for e in indices(dom, n):
        if sum(v*ev(t,e) for v,t in zip(ww,tabs)) != moment(dom,e)[0]:
            return None
    for e in indices(dom, n-2):
        if sum(v*ev(tabs[i],e) for v,i in zip(ll,ix)) != moment(dom,e)[0]:
            return None
    if not any(sum(v*ev(tabs[i],e) for v,i in zip(ll,ix)) != moment(dom,e)[0]
               for e in indices(dom,n-1) if sum(e)==n-1):
        return None
    return dict(mode='joint-rational-witness', dist=upper_float(ball(distance)))


def workspace_ok(rows, cols, precision=128):
    # Arb matrices use multiple allocations per scalar. The estimate includes
    # several dense matrices plus pivoting; never allocate more than half of
    # the currently free RAM. No artificial maximum number of equations.
    budget = memory_budget()
    # Measured: about ten dense Arb matrices of rows x cols entries, each
    # entry a mantissa of precision/8 bytes plus ~48 bytes of header.
    return budget is None or 10*rows*cols*((precision+7)//8+48) <= budget


def joint_simplex_centroid(dom, n, X, W, ix, w, qlow, proof):
    """Combine two fully symmetric exact simplex witnesses sharing only the centroid.

    A full barycentric permutation orbit of a node near the centroid stays
    within d times the coordinate radius of that centroid. If the stored
    support is isolated on that scale, the orbit consists of one point,
    hence that point is the unique fixed point of the full group.
    """
    if dom not in {'triangle', 'tetra'} or qlow != 'PI':
        return None
    d = DIM[dom]
    group = 'sym%d' % math.factorial(d+1)
    if proof['exist']['mode'] not in (group, group+'+dw-centre'):
        return None
    shared = [i for i in ix if i < len(W)]
    centroid = (Fraction(1, d+1),)*d
    if len(shared) != 1 or tuple(X[shared[0]]) != centroid:
        return None
    import verify_rigorous as vr
    lower_X = [X[i] for i in ix]
    low = vr.prove(dom, n-2, [[float(v) for v in x] for x in lower_X],
                   list(map(float, w)), lower_X, 0.0)
    if (not low.get('proved') or not low.get('pos')
            or low.get('mode') not in (group, group+'+dw-centre')):
        return None
    raw = max(float(low['dist']), float(proof['exist']['dist']))
    if not math.isfinite(raw) or raw < 0:
        return None
    # Match the conservative coordinate/weight enclosure used in
    # interval_weights, with explicit scale for all stored values.
    scale = max(1, max(abs(v) for p in X for v in p), max(map(abs, W)), max(map(abs, w)))
    radius = Fraction(float(np.nextafter(raw, np.inf)))*(d+1)+Fraction(1, 10**15)*scale
    if not support_disjoint(X, (d+1)*radius):
        return None
    # Both isolated centroid orbits are exactly the same fixed point,
    # and disjoint boxes prevent coincident nodes elsewhere. Check the
    # lower next-degree defect throughout its certified witness box.
    def enclosure(v):
        return ball(v)+arb(0, ball(radius))
    lower_box = [[enclosure(v) for v in p] if tuple(p) != centroid
                 else list(map(ball, centroid)) for p in lower_X]
    if not exact_lower_degree(dom, n-2, lower_box, [enclosure(v) for v in w]):
        return None
    return dict(mode='joint-simplex-centroid', dist=upper_float(ball(radius)),
                equations=int(low['equations'])+int(proof['exist']['equations']),
                proof_sha=upper_proof_digest(proof))


def torus_frozen_points(X, W, indices):
    """Recover exact rational axis points from the orbit solver's frozen angles."""
    import torus_proof as tp
    xx, ww = np.asarray(X,dtype=float), np.asarray(W,dtype=float)
    structure = tp.orbit_structure(xx,ww,np.asarray([tp.angles(p) for p in xx]))
    if structure is None:
        return None
    m,reps,owner,frozen = structure
    points = []
    for i in indices:
        r,su,k,sv = owner[i]
        fu,fv = frozen[r]
        if fu is None or fv is None:
            return None
        # u=(su*fu+2*k)*pi/m, v=sv*fv*pi, exactly, in prove_orbits.
        # Only the Cartesian axis points are used by this shortcut.
        quarter, rem = divmod(2*(su*fu+2*k),m)
        if rem:
            return None
        radius = 2+(-1 if (sv*fv)%2 else 1)
        x,y = ((1,0),(0,1),(-1,0),(0,-1))[quarter%4]
        points.append((Fraction(radius*x),Fraction(radius*y),Fraction(0)))
    return points


def joint_torus_frozen(dom,n,X,W,ix,w,q,qlow):
    """Compose independent exact torus orbit proofs at identical frozen axes.

    Both orbit solvers use exact rational multiples of pi for frozen angles.
    Compare their induced exact Cartesian points, not nearby stored floats.
    The remaining supports are enclosed in disjoint boxes. Reprove both
    rules here; the certificate does not depend on a cached upper proof.
    """
    if dom != 'torus' or q != 'PI' or qlow != 'PI':
        return None
    shared = [(j,i) for j,i in enumerate(ix) if i<len(W)]
    if not shared:
        return None
    lower_X = [X[i] for i in ix]
    hi_fixed = torus_frozen_points(X[:len(W)],W,[i for j,i in shared])
    lo_fixed = torus_frozen_points(lower_X,w,[j for j,i in shared])
    if hi_fixed is None or hi_fixed != lo_fixed:
        return None
    import torus_proof as tp
    try:
        with ctx.workprec(200):
            high = tp.prove_orbits(n,X[:len(W)],W)
            low = tp.prove_orbits(n-2,lower_X,w)
    except (ArithmeticError,ValueError,TypeError):
        return None
    if not all(p.get('proved') and p.get('mode')=='torus-orbit-krawczyk'
               and p.get('quality_proved')=='PI' and p.get('pos') for p in (high,low)):
        return None
    raw = max(float(high['dist']),float(low['dist']))
    if not math.isfinite(raw) or raw<0:
        return None
    scale = max(1,max(abs(v) for p in X for v in p),max(map(abs,W)),max(map(abs,w)))
    radius = Fraction(float(np.nextafter(raw,np.inf)))*4 + Fraction(1,10**15)*scale
    if not support_disjoint(X,radius):
        return None
    for (_,i),p in zip(shared,hi_fixed):
        if any(abs(a-b)>radius for a,b in zip(X[i],p)):
            return None
    fixed = dict(zip((j for j,i in shared),lo_fixed))
    def enclosure(v):
        return ball(v)+arb(0,ball(radius))
    lower_box = [list(map(ball,fixed[j])) if j in fixed else list(map(enclosure,p))
                 for j,p in enumerate(lower_X)]
    if not exact_lower_degree(dom,n-2,lower_box,list(map(enclosure,w))):
        return None
    return dict(mode='joint-torus-frozen-points',dist=upper_float(ball(radius)),
                equations=int(high['equations'])+int(low['equations']))


def interval_weights(dom, n, X, ix, w, qlow, proof, upper_count=None):
    """Solve all independent lower moments on any exact upper witness.

    Pick a full row-rank square subsystem of the lower weights, freeze the
    other lower weights, and solve with Arb on all upper-coordinate boxes.
    Arb's interval linear solve encloses every solution, not just the centre.
    The existence of the upper solution comes from the matching strict proof.
    For surface rules the independent quotient basis suffices because the
    standard surface proof constructs exact surface nodes.
    """
    low = n-2
    if upper_count is None:
        upper_count = len(X)
    # Extra surface nodes may be frozen only when their exact decimal
    # coordinates satisfy the defining polynomial identically. Otherwise a
    # joint surface chart is needed, rather than an off-surface solution.
    if dom in SURFACE:
        for p in X[upper_count:]:
            r2 = sum(v*v for v in p)
            if dom=='torus':
                if (r2+3)**2 != 16*(p[0]**2+p[1]**2):
                    return None
            elif r2!=1:
                return None
    M = dimension(dom, low, independent=True)
    if len(ix) < M or not workspace_ok(M, max(M, len(ix))):
        return None
    # Existing upper certificates give a normwise bound on a matching set.
    # Widen it generously for affine-coordinate parameterisations and binary
    # conversion. Disjoint boxes make the correspondence unique.
    radius = Fraction(float(np.nextafter(float(proof['exist']['dist']), np.inf)))*(DIM[dom]+1)+Fraction(1, 10**15)*max(1,max(abs(v) for p in X for v in p))
    if not support_disjoint(X, radius):
        return None
    Xl = [X[i] for i in ix]
    exps = indices(dom, low, independent=True)
    x = np.asarray(Xl, dtype=float)
    ef = np.asarray(exps, dtype=int)
    if dom in BOX:
        # Exact tensor Legendre polynomials span the same total-degree space.
        # The normalized RHS is much better conditioned than raw monomials.
        from numpy.polynomial.legendre import legvander
        tables = [legvander(x[:,axis],low) for axis in range(x.shape[1])]
        A0 = np.prod([t[:,ef[:,axis]].T for axis,t in enumerate(tables)],axis=0)
    else:
        A0 = np.prod(x[None,:,:]**ef[:,None,:],axis=2)
    _, R, perm = qr(A0, mode='economic', pivoting=True, check_finite=False)
    if not np.all(np.isfinite(R)) or not np.all(np.diag(R[:M,:M]) != 0):
        return None
    selected = list(map(int,perm[:M]))
    fixed = list(map(int,perm[M:]))
    xb = [[ball(v)+arb(0,ball(radius).upper()) if i<upper_count else ball(v) for v in p]
          for i,p in zip(ix,Xl)]
    if dom in BOX:
        def legendre_table(p):
            result = []
            for v in p:
                t = [arb(1)]
                if low:
                    t.append(v)
                for k in range(1,low):
                    t.append(((2*k+1)*v*t[k]-k*t[k-1])/(k+1))
                result.append(t)
            return result
        tab = [legendre_table(p) for p in xb]
        def tgt(e):
            return arb(2)**DIM[dom] if sum(e)==0 else arb(0)
    else:
        tab = [powers(p,low) for p in xb]
        def tgt(e):
            return target(dom,e)
    A = arb_mat([[ev(tab[j],e) for j in selected] for e in exps])
    rhs = arb_mat([[tgt(e)-sum(ball(w[j])*ev(tab[j],e) for j in fixed)] for e in exps])
    try:
        sol = A.solve(rhs)
    except (ValueError, ZeroDivisionError):
        return None
    ww = list(map(ball,w))
    for a,j in enumerate(selected):
        ww[j] = sol[a,0]
    if not all(v.is_finite() for v in ww) or not weight_signs(qlow,ww):
        return None
    if not exact_lower_degree(dom,low,xb,ww):
        return None
    distance = max(upper_float(ball(radius)), max(upper_float(abs(a-ball(b))) for a,b in zip(ww,w)))
    return dict(mode='upper-box-lower-weights', dist=distance, equations=M,
                proof_sha=upper_proof_digest(proof))


def exact_interpolatory(dom, n, X, W, ix, w, q, qlow):
    """Pair of two interpolatory rules on the exact stored nodes.

    If the upper rule has exactly dim P_n nodes and the lower rule exactly
    dim P_(n-2), each weight vector is the unique solution of a square linear
    system at the stored decimal nodes, so no node can move: Arb encloses the
    solution of both systems, and positive weights are checked on the
    enclosures. Volume domains with the monomial moment basis only.
    """
    if dom in SURFACE or dom in BOX or dom in GAUSSIAN:
        return None
    N, k = len(W), len(ix)
    exps_up = indices(dom, n, independent=True)
    exps_lo = indices(dom, n-2, independent=True)
    if N != len(exps_up) or k != len(exps_lo) or not workspace_ok(N, N, 256):
        return None
    with ctx.workprec(256):
        sols = []
        for nodes, exps, signs in ((list(range(N)), exps_up, q), (list(ix), exps_lo, qlow)):
            tab = [powers([ball(v) for v in X[i]], n) for i in nodes]
            A = arb_mat([[ev(tab[j], e) for j in range(len(nodes))] for e in exps])
            rhs = arb_mat([[target(dom, e)] for e in exps])
            try:
                sol = A.solve(rhs)
            except (ValueError, ZeroDivisionError):
                return None
            ww = [sol[i, 0] for i in range(len(nodes))]
            if not all(v.is_finite() for v in ww) or not weight_signs(signs, ww):
                return None
            sols.append(ww)
        xb = [[ball(v) for v in X[i]] for i in ix]
        if not exact_lower_degree(dom, n-2, xb, sols[1], ball(RES_TOL)):
            return None
        stored = [ball(v) for v in W] + [ball(v) for v in w]
        dist = max(upper_float(abs(a-b)) for a, b in zip(sols[0]+sols[1], stored))
    return dict(mode='interpolatory-exact', dist=dist, equations=len(exps_up)+len(exps_lo))


def joint_krawczyk(dom, n, X, W, ix, w, q, qlow):
    """Unrestricted shared-coordinate joint Krawczyk test for volume domains.

    The centre and frozen unknowns are the exact stored decimals. Pivoting
    and approximate inversion are only heuristics; the Arb operator below
    proves the zero of *both complete systems* simultaneously. Surface
    domains use joint_surface instead, rather than proving a rule near
    but off the surface.
    """
    if dom in SURFACE:
        return None
    d = DIM[dom]
    N = len(W)
    P = len(X)
    k = len(ix)
    m = dimension(dom, n)+dimension(dom,n-2)
    unknowns = P*d+N+k
    if unknowns < m or not workspace_ok(m,m):
        return None
    exps = [(0,e) for e in indices(dom,n)] + [(1,e) for e in indices(dom,n-2)]
    centre = [v for p in X for v in p]+W+w
    wb = P*d
    lowb = wb+N
    Xf = np.asarray(X,dtype=float)
    Wf = np.asarray(W,dtype=float)
    wf = np.asarray(w,dtype=float)
    J = np.zeros((m,unknowns))
    for i,(side,e) in enumerate(exps):
        nodes = np.asarray(ix) if side else np.arange(N)
        wt = wf if side else Wf
        x = Xf[nodes]
        e = np.asarray(e)
        J[i,(lowb if side else wb)+np.arange(len(nodes))] = np.prod(x**e,axis=1)
        for j in range(d):
            if e[j]:
                ee = e.copy()
                ee[j] -= 1
                J[i,nodes*d+j] = wt*e[j]*np.prod(x**ee,axis=1)
    def tabulate(u):
        return [powers(u[j*d:(j+1)*d],n) for j in range(P)]

    def residual(u):
        # Targets are rebuilt at the working precision of the caller.
        target_values = [target(dom,e) for _,e in exps]
        tab = tabulate(u)
        f = []
        for i,(side,e) in enumerate(exps):
            ids = ix if side else range(N)
            offset = lowb if side else wb
            f.append([sum(u[offset+j]*ev(tab[point],e) for j,point in enumerate(ids))-target_values[i]])
        return arb_mat(f)

    low_index = {i:j for j,i in enumerate(ix)}

    def jacobian(u,sel,sb):
        tab = tabulate(u)
        rows = []
        for side,e in exps:
            row = []
            for k,j in enumerate(sel):
                if j < wb:
                    point,axis = divmod(j,d)
                    if (side and point not in low_index) or (not side and point>=N):
                        val = 0
                    else:
                        idx = lowb+low_index[point] if side else wb+point
                        val = u[idx]*derivative(tab[point],e,axis)
                elif j < lowb:
                    val = 0 if side else ev(tab[j-wb],e)
                else:
                    val = ev(tab[ix[j-lowb]],e) if side else 0
                row.append(val*sb[k])
            rows.append(row)
        return arb_mat(rows)

    box = krawczyk_box(centre,J,residual,jacobian)
    if box is None or not weight_signs(q,box[wb:lowb]) or not weight_signs(qlow,box[lowb:]):
        return None
    if not exact_lower_degree(dom,n-2,[box[j*d:(j+1)*d] for j in ix],box[lowb:]):
        return None
    distance = max(upper_float(abs(a-ball(b))) for a,b in zip(box,centre))
    if not support_disjoint(X,Fraction(distance)):
        return None
    return dict(mode='joint-krawczyk', dist=distance, equations=m)


def krawczyk_box(centre,J,residual,jacobian):
    """Common interval operator; return the enclosure of one joint root.

    The float64 approximate inverse is tried first. If it is too inaccurate
    (monomial moment systems of high degree have condition numbers beyond
    1e16), the centre is Newton-polished and inverted in high precision.
    """
    box = krawczyk_box_float(centre,J,residual,jacobian)
    if box is None:
        box = krawczyk_box_hp(centre,J,residual,jacobian)
    return box


def krawczyk_box_float(centre,J,residual,jacobian):
    m,unknowns = J.shape
    if unknowns<m or not workspace_ok(m,m):
        return None
    norms = np.linalg.norm(J,axis=0)
    sc = np.exp2(np.round(np.log2(np.clip(1/np.maximum(norms,1e-300),2.**-20,2.**40))))
    A0 = J*sc
    _, _, perm = qr(A0, mode='economic',pivoting=True,check_finite=False)
    sel = list(map(int,perm[:m]))
    try:
        Cf = np.linalg.inv(A0[:,sel])
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(Cf)):
        return None
    C = arb_mat([[arb(float(a)) for a in row] for row in Cf])
    sb = [arb(float(sc[j])) for j in sel]
    c = list(map(ball,centre))
    step = C*residual(c)
    delta = max(upper_float(abs(step[i,0])) for i in range(m))
    for factor in (2, 10, 100):
        rad = max(factor*delta, 1e-60)
        r = arb(rad)
        box = list(c)
        z = arb(0,r)
        for i,j in enumerate(sel):
            box[j] = c[j]+z*sb[i]
        B = C*jacobian(box,sel,sb)
        # Bound each row of |I-CJ|*r with outward rounding. Require strict
        # inclusion of Krawczyk operator; the approximate inverse is then
        # nonsingular, so the fixed point is a zero of the joint residual.
        inside = True
        for i in range(m):
            row = sum(abs((1 if i==j else 0)-B[i,j]).upper() for j in range(m))
            if not (abs(step[i,0])+r*row < r):
                inside = False
                break
        if inside:
            return box
    return None


def krawczyk_box_hp(centre,J,residual,jacobian,prec=384):
    """Krawczyk test about a high-precision Newton-polished centre.

    The stored 17-digit decimals only need to lie near an exact root: the
    centre is refined (square subsystem chosen by a pivoted float QR) with
    Arb at ``prec`` bits, the approximate inverse is computed in Arb as
    well, and the interval operator then encloses one root of the complete
    joint system near the stored nodes. A failure returns None.
    """
    m,unknowns = J.shape
    if unknowns<m or not workspace_ok(m,m,precision=prec):
        return None
    norms = np.linalg.norm(J,axis=0)
    sc = np.exp2(np.round(np.log2(np.clip(1/np.maximum(norms,1e-300),2.**-20,2.**40))))
    _, _, perm = qr(J*sc, mode='economic',pivoting=True,check_finite=False)
    sel = list(map(int,perm[:m]))
    with ctx.workprec(prec):
        sb = [arb(float(sc[j])) for j in sel]
        c = [ball(v) for v in centre]
        done = False
        for _ in range(40):
            F = residual(c)
            err = max(float(abs(F[i,0]).upper()) for i in range(m))
            if err < 10.0**(-prec//4):
                done = True
                break
            try:
                z = jacobian(c,sel,sb).solve(-F)
            except (ValueError,ZeroDivisionError):
                return None
            for i,j in enumerate(sel):
                c[j] = (c[j]+z[i,0]*sb[i]).mid()
        if not done:
            return None
        try:
            C = jacobian(c,sel,sb).inv()
        except (ValueError,ZeroDivisionError):
            return None
        step = C*residual(c)
        delta = max(float(abs(step[i,0]).upper()) for i in range(m))
        for rad in (max(1e3*delta,1e-100),1e-80,1e-60,1e-40):
            r = arb(rad)
            box = list(c)
            z = arb(0,r)
            for i,j in enumerate(sel):
                box[j] = c[j]+z*sb[i]
            B = C*jacobian(box,sel,sb)
            inside = True
            for i in range(m):
                row = sum(abs((1 if i==j else 0)-B[i,j]).upper() for j in range(m))
                if not (abs(step[i,0])+r*row < r):
                    inside = False
                    break
            if inside:
                return box
    return None


CENTRAL = BOX | GAUSSIAN | {'disk','ball','shell','hyperball','cylinder'}


def central_orbits(X,W,ix,w):
    """Reconstruct one exact central layout, shared by both formulas.

    This is only a possible centre: its numerical symmetry is not taken as
    a proof. Complete pairs and matching weights are required for both
    measures; a joint nonlinear proof then preserves the orbit structure.
    """
    from scipy.spatial import cKDTree
    x = np.asarray(X,dtype=float)
    _,mate = cKDTree(x).query(-x,p=np.inf)
    low = dict(zip(ix,w))
    orbits = []
    tol = Fraction(1,10**12)
    for i,j in enumerate(mate):
        j = int(j)
        if int(mate[j]) != i or any(abs(a+b)>tol for a,b in zip(X[i],X[j])):
            return None
        if abs(W[i]-W[j])>tol or ((i in low) != (j in low)):
            return None
        if i in low and abs(low[i]-low[j])>tol:
            return None
        if i<=j:
            orbits.append((i,j))
    return orbits


def joint_central(dom,n,X,W,ix,w,q,qlow):
    """Joint proof in centrally symmetric pair orbits (all odd moments vanish)."""
    if dom not in CENTRAL or len(X)!=len(W):
        return None
    orbits = central_orbits(X,W,ix,w)
    if orbits is None:
        return None
    d = DIM[dom]
    N = len(orbits)
    low = dict(zip(ix,w))
    lo = [k for k,(i,j) in enumerate(orbits) if i in low]
    loidx = {k:j for j,k in enumerate(lo)}
    cindex = []
    coord = []
    for i,j in orbits:
        if i==j:
            cindex.append(None)
        else:
            cindex.append(len(coord))
            coord.extend((a-b)/2 for a,b in zip(X[i],X[j]))
    weights = [(W[i]+W[j])/2 for i,j in orbits]
    lower = [(low[orbits[k][0]]+low[orbits[k][1]])/2 for k in lo]
    centre = coord+weights+lower
    wb = len(coord)
    lowb = wb+N
    degree_rows = [(0,e) for e in indices(dom,n) if sum(e)%2==0]
    degree_rows += [(1,e) for e in indices(dom,n-2) if sum(e)%2==0]
    m,u = len(degree_rows),len(centre)
    if u<m or not workspace_ok(m,m):
        return None
    coefficient = [1 if i==j else 2 for i,j in orbits]
    c_owner = [k for k,j in enumerate(cindex) if j is not None for _ in range(d)]

    def tabulate(u):
        return [powers([0]*d if j is None else u[j:j+d],n) for j in cindex]

    def residual(u):
        # Targets are rebuilt at the working precision of the caller.
        tgt = [target(dom,e) for _,e in degree_rows]
        tab = tabulate(u)
        out = []
        for a,(side,e) in enumerate(degree_rows):
            ids = lo if side else range(N)
            offset = lowb if side else wb
            out.append([sum(coefficient[k]*u[offset+j]*ev(tab[k],e) for j,k in enumerate(ids))-tgt[a]])
        return arb_mat(out)

    def jac_values(u,sel,sb):
        tab = tabulate(u)
        rows = []
        for side,e in degree_rows:
            row = []
            for k,j in enumerate(sel):
                if j<wb:
                    o = c_owner[j]
                    a = j-cindex[o]
                    if side and o not in loidx:
                        val = 0
                    else:
                        idx = lowb+loidx[o] if side else wb+o
                        val = coefficient[o]*u[idx]*derivative(tab[o],e,a)
                elif j<lowb:
                    o = j-wb
                    val = 0 if side else coefficient[o]*ev(tab[o],e)
                else:
                    o = lo[j-lowb]
                    val = coefficient[o]*ev(tab[o],e) if side else 0
                row.append(val*sb[k])
            rows.append(row)
        return rows

    def jacobian(u,sel,sb):
        return arb_mat(jac_values(u,sel,sb))

    J = np.asarray(jac_values(list(map(float,centre)),range(u),[1]*u),dtype=float)
    enclosure = krawczyk_box(centre,J,residual,jacobian)
    if enclosure is None or not weight_signs(q,enclosure[wb:lowb]) or not weight_signs(qlow,enclosure[lowb:]):
        return None
    # Expand the exact pair layout's certified box to compare it to each
    # original stored point and weight, with the original support indices.
    xp, wp, lp = [None]*len(X), [None]*len(X), {}
    for o,(i,j) in enumerate(orbits):
        ci = cindex[o]
        p = [arb(0)]*d if ci is None else enclosure[ci:ci+d]
        xp[i], xp[j] = p, [-v for v in p]
        wp[i] = wp[j] = enclosure[wb+o]
        if o in loidx:
            lp[i] = lp[j] = enclosure[lowb+loidx[o]]
    if not exact_lower_degree(dom,n-2,[xp[i] for i in ix],[lp[i] for i in ix]):
        return None
    distances = [upper_float(abs(a-ball(b))) for p,r in zip(xp,X) for a,b in zip(p,r)]
    distances += [upper_float(abs(a-ball(b))) for a,b in zip(wp,W)]
    distances += [upper_float(abs(lp[i]-ball(v))) for i,v in zip(ix,w)]
    distance = max(distances)
    if not support_disjoint(X,Fraction(distance)):
        return None
    return dict(mode='joint-central-krawczyk',dist=distance,equations=m)

def stereographic_chart(p):
    """An exact rational chart of S^(d-1), with a stable pivot at this node.

    Float values choose the chart and its starting centre only. Its image
    satisfies the sphere identity identically for every real parameter.
    """
    v = np.asarray(p,dtype=float)
    v /= np.linalg.norm(v)
    axis = int(np.argmax(abs(v)))
    sign = 1 if v[axis]>=0 else -1
    other = [i for i in range(len(v)) if i!=axis]
    t = [Fraction(float(v[i]/(1+sign*v[axis]))) for i in other]
    return (axis,sign,other),t


def stereo_eval(chart,t):
    axis,sign,other = chart
    s = sum(v*v for v in t)
    g = 1+s
    p = [0]*(len(t)+1)
    J = [[0]*len(t) for _ in p]
    p[axis] = sign*(1-s)/g
    for k,j in enumerate(other):
        p[j] = 2*t[k]/g
    g2 = g*g
    for k in range(len(t)):
        J[axis][k] = -4*sign*t[k]/g2
        for l,j in enumerate(other):
            J[j][k] = (2/g if l==k else 0)-4*t[k]*t[l]/g2
    return p,J


def surface_chart(dom,p):
    if dom!='torus':
        return stereographic_chart(p)
    rho = math.hypot(float(p[0]),float(p[1]))
    a,t = stereographic_chart((float(p[0])/rho,float(p[1])/rho))
    b,s = stereographic_chart((rho-2,float(p[2])))
    return (a,b),t+s


def surface_eval(dom,chart,t):
    if dom!='torus':
        return stereo_eval(chart,t)
    u,du = stereo_eval(chart[0],t[:1])
    v,dv = stereo_eval(chart[1],t[1:])
    rho = 2+v[0]
    return [rho*u[0],rho*u[1],v[1]], [[rho*du[0][0],dv[0][0]*u[0]],
            [rho*du[1][0],dv[0][0]*u[1]],[0,dv[1][0]]]


def joint_surface(dom,n,X,W,ix,w,q,qlow, *, polish=False, witness=False):
    """Joint proof on exact rational charts of spheres or the ring torus.

    Quotient monomials suffice because every chart point satisfies the
    appropriate algebraic identity. Use antipodal orbits if both rules
    admit the same pairing, otherwise keep all chart coordinates free.
    """
    if dom not in SURFACE:
        return None
    if dom=='torus' and any(p[0]==p[1]==0 for p in X):
        return None
    orbits = central_orbits(X,W,ix,w) if len(X)==len(W) else None
    central = orbits is not None and all(i!=j for i,j in orbits)
    if not central:
        orbits = [(i,i) for i in range(len(X))]
    d = DIM[dom]-1
    N = len(orbits)
    high = N if central else len(W)
    low = dict(zip(ix,w))
    lo = [k for k,(i,j) in enumerate(orbits) if i in low]
    loidx = {k:j for j,k in enumerate(lo)}
    coeff = 2 if central else 1
    coords = [(tuple((a-b)/2 for a,b in zip(X[i],X[j])) if central else X[i]) for i,j in orbits]
    chart_data = [surface_chart(dom,p) for p in coords]
    charts = [c for c,_ in chart_data]
    coord = [v for _,t in chart_data for v in t]
    weights = [(W[i]+W[j])/2 for i,j in orbits[:high]]
    lower = [(low[orbits[k][0]]+low[orbits[k][1]])/2 for k in lo]
    centre = coord+weights+lower
    wb = N*d
    lowb = wb+high
    degree_rows = [(side,e) for side,degree in ((0,n),(1,n-2))
                   for e in indices(dom,degree,independent=True) if not central or sum(e)%2==0]
    m,u = len(degree_rows),len(centre)
    if u<m or not workspace_ok(m,m):
        return None

    def tabulate(u):
        maps = [surface_eval(dom,c,u[j*d:(j+1)*d]) for j,c in enumerate(charts)]
        return [powers(p,n) for p,_ in maps],[D for _,D in maps]

    def residual(u):
        # Targets are rebuilt at the working precision of the caller.
        tgt = [target(dom,e) for _,e in degree_rows]
        tab,_ = tabulate(u)
        out = []
        for a,(side,e) in enumerate(degree_rows):
            ids = lo if side else range(high)
            offset = lowb if side else wb
            out.append([sum(coeff*u[offset+j]*ev(tab[k],e) for j,k in enumerate(ids))-tgt[a]])
        return arb_mat(out)

    def jac_values(u,sel,sb):
        tab,D = tabulate(u)
        rows = []
        for side,e in degree_rows:
            row = []
            for k,j in enumerate(sel):
                if j<wb:
                    o,a = divmod(j,d)
                    if (side and o not in loidx) or (not side and o>=high):
                        val = 0
                    else:
                        idx = lowb+loidx[o] if side else wb+o
                        val = coeff*u[idx]*sum(derivative(tab[o],e,l)*D[o][l][a]
                                               for l in range(d+1))
                elif j<lowb:
                    o = j-wb
                    val = 0 if side else coeff*ev(tab[o],e)
                else:
                    o = lo[j-lowb]
                    val = coeff*ev(tab[o],e) if side else 0
                row.append(val*sb[k])
            rows.append(row)
        return rows

    def jacobian(u,sel,sb):
        return arb_mat(jac_values(u,sel,sb))

    J = np.asarray(jac_values(list(map(float,centre)),range(u),[1]*u),dtype=float)
    operator = krawczyk_box_hp if polish else krawczyk_box
    enclosure = operator(centre,J,residual,jacobian)
    if enclosure is None or not weight_signs(q,enclosure[wb:lowb]) or not weight_signs(qlow,enclosure[lowb:]):
        return None
    xp, wp, lp = [None]*len(X), [None]*len(X), {}
    for o,(i,j) in enumerate(orbits):
        p,_ = surface_eval(dom,charts[o],enclosure[o*d:(o+1)*d])
        xp[i], xp[j] = p, [-v for v in p] if central else p
        if o<high:
            wp[i] = wp[j] = enclosure[wb+o]
        if o in loidx:
            lp[i] = lp[j] = enclosure[lowb+loidx[o]]
    if not exact_lower_degree(dom,n-2,[xp[i] for i in ix],[lp[i] for i in ix]):
        return None
    distances = [upper_float(abs(a-ball(b))) for p,r in zip(xp,X) for a,b in zip(p,r)]
    distances += [upper_float(abs(a-ball(b))) for a,b in zip(wp,W)]
    distances += [upper_float(abs(lp[i]-ball(v))) for i,v in zip(ix,w)]
    distance = max(distances)
    if not support_disjoint(X,Fraction(distance)):
        return None
    result = dict(mode='joint-surface-krawczyk', dist=distance,equations=m,
                  antipodal=central)
    if witness:
        # Rounded midpoints are proposed numbers, not the exact interval proof.
        result['witness_nodes'] = [[float(v.mid()) for v in p] for p in xp]
        result['witness_weights'] = [float(v.mid()) for v in wp]
        result['witness_lower_weights'] = [[i,float(lp[i].mid())] for i in ix]
    return result


def certify(rule_path, upper_proof=None, *, joint=None):
    """Return a JSON result, never write the rule or its proof.

    The joint fallback is also tried for affordable stock cases.
    Stock metadata scanning can opt into more expensive fits explicitly. A missing
    proof is unavailable, rather than a spurious certificate.
    """
    result = dict(status='unavailable', proved=False)
    try:
        _,rule = read_input(rule_path)
        result['sha'] = proof_input_sha(rule)
        dom,n,X,W,ix,w,q,qlow = validate_input(rule)
        if rule.get('family')=='newton_cotes' and dom=='interval' and len(X)==len(W):
            # The signed high-degree closed grid needs exact rational and
            # decimal arithmetic, not a 128-bit generic interval fit. Both
            # formulae have one common canonical grid witness; the lower
            # finite-difference defect certifies the exact degree gap.
            from newton_cotes_embedding import certify as certify_nc
            p = certify_nc(n,X,W,ix,w,q,qlow)
            result.update(p,status='proven',proved=True)
            return result
        proof = read_upper_proof(rule_path,upper_proof)
        good_upper = checked_upper(rule,proof)
        if joint is None:
            # Ordinary stock scans attempt affordable joint fits as well.
            # The caller can explicitly enable more costly fits with --joint.
            size = dimension(dom,n)+dimension(dom,n-2)
            joint = rule.get('family') == 'embedded' or size**3 <= 2e8
        M = dimension(dom,n-2,independent=True)
        if not workspace_ok(dimension(dom,n-2), max(M,len(ix))) and not good_upper:
            raise ValueError('lower moment system exceeds available free workspace')
        with ctx.workprec(128):
            # Exact stored lower moments checked before any existence proof.
            res = stored_residual(dom,n-2,[X[i] for i in ix],w)
            result['stored_res_bound'] = upper_float(res)
            if not res < ball(RES_TOL):
                raise ValueError('stored lower residual exceeds the Atlas tolerance')
            if not exact_lower_degree(dom,n-2,[[ball(v) for v in X[i]] for i in ix],
                                      list(map(ball,w)),ball(RES_TOL)):
                raise ValueError('stored lower formula also integrates degree d-1 within the Atlas tolerance')
            if not good_upper:
                upper_res = stored_residual(dom,n,X[:len(W)],W)
                if not upper_res < ball(RES_TOL):
                    raise ValueError('stored upper residual exceeds the Atlas tolerance')
            # Rational witness first only when the exact reconstruction is
            # close, then the interval weight extension of a proven upper.
            p = rational_witness(dom,n,X,W,ix,w,q,qlow) if dom in RATIONAL else None
            if p is None and dom in GAUSSIAN:
                from embedding_gaussian_witness import witness
                p = witness(rule.get('family'),dom,n,X,W,ix,w,q,qlow)
            if p is None and (dom,n) in (('sphere3',5),('sphere',11)):
                from embedding_surface_witness import witness
                p = witness(dom,n,X,W,ix,w,q,qlow)
            if p is None and dom == 'sphere3':
                from embedding_published_proof import f4_sphere3_witness
                p = f4_sphere3_witness(dom,n,X,W,ix,w,q,qlow)
            if p is None and joint and (dom in {'plane_gauss','space_gauss','hyperspace_gauss'}
                    or dom=='hyperball'
                    or (dom in {'square','cube','tesseract'} and len(X)>len(W))):
                # Full signed-permutation orbits need only the invariant moments.
                # Try this small system before the potentially dense extension.
                from embedding_published_proof import joint_signed_permutation
                p = joint_signed_permutation(dom,n,X,W,ix,w,q,qlow)
            if p is None and joint and dom in {'pyramid','sphere','sphere3'}:
                from embedding_symmetric_witness import certify as symmetric_witness
                p = symmetric_witness(dom,n,X,W,ix,w,q,qlow)
            if p is None and joint and dom=='torus':
                p = joint_torus_frozen(dom,n,X,W,ix,w,q,qlow)
            if p is None and good_upper and q == 'PI':
                p = joint_simplex_centroid(dom,n,X,W,ix,w,qlow,proof)
            if p is None and good_upper:
                p = interval_weights(dom,n,X,ix,w,qlow,proof,upper_count=len(W))
            if p is None:
                p = exact_interpolatory(dom,n,X,W,ix,w,q,qlow)
            if p is None and joint and (dom=='shell' or (dom=='ball' and len(X)>len(W))):
                from embedding_published_proof import joint_signed_permutation
                p = joint_signed_permutation(dom,n,X,W,ix,w,q,qlow)
            if p is None and joint:
                p = joint_central(dom,n,X,W,ix,w,q,qlow)
            if p is None and joint and dom in {'cone','cylinder'}:
                from embedding_axial_proof import joint_axial
                p = joint_axial(dom,n,X,W,ix,w,q,qlow)
            if p is None and joint and dom=='disk':
                from embedding_d2_proof import joint_d2
                p = joint_d2(dom,n,X,W,ix,w,q,qlow)
            if p is None and joint:
                p = joint_surface(dom,n,X,W,ix,w,q,qlow)
            if p is None and joint:
                p = joint_krawczyk(dom,n,X,W,ix,w,q,qlow)
            if p is None:
                from embedding_published_proof import published_witness
                p = published_witness(rule.get('family'),dom,n,X,W,ix,w,q,qlow)
            if p is None and joint:
                from embedding_published_proof import joint_signed_permutation
                p = joint_signed_permutation(dom,n,X,W,ix,w,q,qlow)
            if p is None:
                raise ValueError('shared-node existence could not be certified by the available tests')
            result.update(p,status='proven',proved=True)
    except (ArithmeticError, ValueError, KeyError, TypeError, OSError, MemoryError, IndexError) as exc:
        result['reason'] = str(exc)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('files', nargs='+')
    ap.add_argument('--joint',action='store_true',help='also try the joint nonlinear proof for volume pairs')
    ap.add_argument('--strict',action='store_true',help='fail if any pair cannot be certified')
    a = ap.parse_args()
    fail = False
    for path in a.files:
        p = certify(path,joint=True if a.joint else None)
        print(json.dumps({'file':path,**p},sort_keys=True),flush=True)
        fail |= not p.get('proved')
    return int(a.strict and fail)


if __name__ == '__main__':
    raise SystemExit(main())
