"""Krawczyk existence witness for unrestricted weighted rules on S³.

Use exact rational stereographic charts and all quotient monomials with
last exponent <= 1, including the constant. Every chart point satisfies
the unit-sphere identity, so these equations imply every moment through n.
The numerical inverse and pivot selection only propose the interval test.
"""
import math
from fractions import Fraction as F

import numpy as np
from verify_4d import radial_moment, up

# Algorithm crossover only, not a proof-size limit. The streamed harmonic
# backend uses its own available-memory estimate.
HARMONIC_CROSSOVER_ENTRIES = 2_000_000


def prove_free(n, Xq, Wq):
    mode = "free-weighted-sphere3-krawczyk"
    def fail(reason):
        return dict(proved=False, mode=mode, reason=reason)
    N = len(Xq)
    if n < 2 or not N or len(Wq) != N:
        return fail("not an unrestricted weighted candidate")
    # Leave equal fixed weights to the dedicated exact-weight witness.
    if all(abs(w-F(1,N)) <= F(1,10**12) for w in Wq):
        return fail("fixed equal weights require a dedicated witness")
    nmom = math.comb(n+4,4)-math.comb(n+2,4)
    if N == nmom:
        return fail("square interpolation system has its own rational witness")
    if nmom > 4*N:
        return fail("too few free variables for the complete weighted system")
    from verify_embedding import (arb_mat, ball, stereographic_chart, stereo_eval,
                                  powers, ev, derivative, krawczyk_box, upper_float,
                                  support_disjoint, workspace_ok)
    if (nmom*max(nmom,4*N) > HARMONIC_CROSSOVER_ENTRIES
            or not workspace_ok(nmom,4*N,precision=160)):
        from sphere3_harmonic_proof import prove as prove_harmonic
        return prove_harmonic(n, Xq, Wq)
    import flint
    exps = [(i,j,k,l) for l in range(2) for i in range(n-l+1)
            for j in range(n-l-i+1) for k in range(n-l-i-j+1)]
    if len(exps) != nmom:
        return fail("incorrect quotient dimension")
    charts = [stereographic_chart(p) for p in Xq]
    wb = 3*N
    centre = [v for _,t in charts for v in t]+list(Wq)

    def maps(u):
        tab = [stereo_eval(c,u[3*j:3*j+3]) for j,(c,_) in enumerate(charts)]
        return [powers(p,n) for p,_ in tab], [D for _,D in tab]

    def residual(u):
        P,_ = maps(u)
        return arb_mat([[sum(u[wb+j]*ev(P[j],e) for j in range(N))
                         -ball(radial_moment(e,True))] for e in exps])

    def jac_values(u,sel,sc):
        P,D = maps(u)
        rows = []
        for e in exps:
            row = []
            for k,idx in enumerate(sel):
                if idx < wb:
                    j,a = divmod(idx,3)
                    val = u[wb+j]*sum(derivative(P[j],e,l)*D[j][l][a]
                                      for l in range(4))
                else:
                    val = ev(P[idx-wb],e)
                row.append(val*sc[k])
            rows.append(row)
        return rows

    def jacobian(u,sel,sc):
        return arb_mat(jac_values(u,sel,sc))

    J = np.asarray(jac_values(list(map(float,centre)),range(4*N),[1]*(4*N)))
    with flint.ctx.workprec(160):
        enclosure = krawczyk_box(centre,J,residual,jacobian)
        if enclosure is None:
            return fail("Krawczyk operator does not map box into itself")
        weights = enclosure[wb:]
        pos = all(w>0 for w in weights)
        neg = any(w<0 for w in weights)
        if not pos and not neg:
            return fail("weight signs not certified")
        pts = [stereo_eval(c,enclosure[3*j:3*j+3])[0]
               for j,(c,_) in enumerate(charts)]
        distance = max([upper_float(abs(a-ball(b))) for p,r in zip(pts,Xq)
                        for a,b in zip(p,r)]+
                       [upper_float(abs(a-ball(b))) for a,b in zip(weights,Wq)])
        dist = F(distance)
        if not support_disjoint(Xq,dist):
            return fail("node separation not certified")
        return dict(proved=True, mode=mode, dist_exact=dist, dist=up(dist),
                    pos=pos, neg=neg, equations=nmom, unknowns=4*N)
