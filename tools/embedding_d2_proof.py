"""Joint partial sign-reflection Krawczyk proof for planar disk pairs."""
from collections import defaultdict
from fractions import Fraction
from itertools import product

import numpy as np
from flint import arb, arb_mat

from verify_embedding import (indices, target, ball, powers, upper_float, krawczyk_box,
    exact_lower_degree, weight_signs, support_disjoint, workspace_ok, ev, derivative)


def joint_d2(dom, degree, X, W, ix, w, q, qlow):
    """Prove both measures on one exact union of independent sign orbits."""
    if dom != 'disk' or len(X) != len(set(X)) or len(ix) != len(set(ix)):
        return None
    if len(w) != len(ix) or any(i < 0 or i >= len(X) for i in ix) or len(W) > len(X):
        return None
    # Group exact stored sign-reflection orbits of the entire union, including
    # lower-only nodes. No zeros are inserted into the upper formula.
    high = dict(enumerate(W))
    low = dict(zip(ix, w))
    groups = defaultdict(list)
    for i, p in enumerate(X):
        groups[tuple(map(abs, p))].append(i)
    orbits = []
    for p, members in groups.items():
        expected = set(product(*[(-v, v) if v else (v,) for v in p]))
        if {X[i] for i in members} != expected or len(members) != len(expected):
            return None

        def weight(mapping):
            vals = [mapping[i] for i in members if i in mapping]
            if not vals:
                return None
            if len(vals) != len(members) or any(v != vals[0] for v in vals):
                raise ValueError('incomplete or unequal sign-reflection orbit')
            return vals[0]

        try:
            hw = weight(high)
            lw = weight(low)
        except ValueError:
            return None
        if hw is None and lw is None:
            return None
        orbits.append(dict(p=p, ids=members, hw=hw, lw=lw))

    centre = []
    coords = []
    for o in orbits:
        slots = []
        for v in o['p']:
            if v:
                slots.append(len(centre))
                centre.append(v)
            else:
                slots.append(None)
        coords.append(tuple(slots))
    H = [j for j, o in enumerate(orbits) if o['hw'] is not None]
    L = [j for j, o in enumerate(orbits) if o['lw'] is not None]
    wb = len(centre)
    centre += [orbits[o]['hw'] for o in H]
    lb = len(centre)
    centre += [orbits[o]['lw'] for o in L]
    hidx = {j: wb + k for k, j in enumerate(H)}
    lidx = {j: lb + k for k, j in enumerate(L)}
    owner = {k: (o, a) for o, cs in enumerate(coords) for a, k in enumerate(cs) if k is not None}

    # Every monomial with an odd coordinate exponent vanishes by construction,
    # for each orbit of each rule separately. All even moments are enforced.
    rows = [(side, e) for side, p in ((0, degree), (1, degree - 2))
            for e in indices(dom, p) if all(a % 2 == 0 for a in e)]
    m, u = len(rows), len(centre)
    if u < m or not workspace_ok(m, u):
        return None

    def tabulate(v):
        return [powers([0 if j is None else v[j] for j in cs], degree) for cs in coords]

    def residual(v):
        tab = tabulate(v)
        out = []
        for side, e in rows:
            inds = lidx if side else hidx
            out.append([sum(len(orbits[o]['ids']) * v[k] * ev(tab[o], e)
                            for o, k in inds.items()) - target(dom, e)])
        return arb_mat(out)

    def jac_values(v, sel, scale):
        tab = tabulate(v)
        out = []
        for side, e in rows:
            inds = lidx if side else hidx
            row = []
            for j, s in zip(sel, scale):
                if j < wb:
                    o, a = owner[j]
                    z = (len(orbits[o]['ids']) * v[inds[o]] * derivative(tab[o], e, a)
                         if o in inds else 0)
                else:
                    o = H[j - wb] if j < lb else L[j - lb]
                    z = len(orbits[o]['ids']) * ev(tab[o], e) if inds.get(o) == j else 0
                row.append(s * z)
            out.append(row)
        return out

    J = np.asarray(jac_values(list(map(float, centre)), range(u), [1] * u), float)
    z = krawczyk_box(centre, J, residual, lambda v, s, S: arb_mat(jac_values(v, s, S)))
    if z is None or not weight_signs(q, z[wb:lb]) or not weight_signs(qlow, z[lb:]):
        return None

    xp = [None] * len(X)
    Wb = [None] * len(W)
    Lb = {}
    for o, rec in enumerate(orbits):
        for i in rec['ids']:
            xp[i] = [arb(0) if k is None else (z[k] if a > 0 else -z[k])
                     for a, k in zip(X[i], coords[o])]
            if o in hidx:
                Wb[i] = z[hidx[o]]
            if o in lidx:
                Lb[i] = z[lidx[o]]
    if set(Lb) != set(ix) or any(a is None for a in Wb):
        return None

    # Strictly bound all coordinates in the correct geometry, not only centres.
    for members, quality in ((range(len(W)), q), (ix, qlow)):
        if quality.endswith('I'):
            if not all(sum(v * v for v in xp[i]) < 1 for i in members):
                return None
        elif not any(sum(v * v for v in xp[i]) > 1 for i in members):
            return None
    if not exact_lower_degree(dom, degree - 2, [xp[i] for i in ix], [Lb[i] for i in ix]):
        return None

    distances = [upper_float(abs(a - ball(b))) for p, r in zip(xp, X) for a, b in zip(p, r)]
    distances += [upper_float(abs(a - ball(b))) for a, b in zip(Wb, W)]
    distances += [upper_float(abs(Lb[i] - ball(v))) for i, v in zip(ix, w)]
    distance = max(distances)
    if not support_disjoint(X, Fraction(distance)):
        return None
    return dict(mode='joint-d2-partial-krawczyk', dist=distance, equations=m, unknowns=u,
                high_orbits=len(H), lower_orbits=len(L))
