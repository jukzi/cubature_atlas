"""Streamed Arb Krawczyk certificate in an exact S³ solid-harmonic basis.

Each stereographic chart enforces the sphere identity. Real solid harmonics
of degrees 0..p restrict to a basis of ambient polynomials on the sphere.
Their nonconstant integrals are exactly zero. Nonzero dyadic normalization
factors merely improve the numerical preconditioner; exact orthonormality
is not assumed by the certificate. No full dense Arb matrix is allocated.
"""
from fractions import Fraction
import math
from functools import lru_cache

import numpy as np
from scipy.linalg import qr, inv
from scipy.special import gammaln


class Jet:
    """Value and first derivatives in three exact stereographic variables."""
    def __init__(self, value, gradient=(0, 0, 0)):
        self.v = value
        self.g = gradient

    def __add__(self, other):
        if isinstance(other, Jet):
            return Jet(self.v+other.v, tuple(a+b for a,b in zip(self.g, other.g)))
        return Jet(self.v+other, self.g)

    def __sub__(self, other):
        if isinstance(other, Jet):
            return Jet(self.v-other.v, tuple(a-b for a,b in zip(self.g, other.g)))
        return Jet(self.v-other, self.g)

    def __mul__(self, other):
        if isinstance(other, Jet):
            return Jet(self.v*other.v, tuple(a*other.v+self.v*b for a,b in zip(self.g, other.g)))
        return Jet(self.v*other, tuple(a*other for a in self.g))

    __rmul__ = __mul__

    def __truediv__(self, other):
        return Jet(self.v/other, tuple(a/other for a in self.g))


@lru_cache(maxsize=None)
def normalization(d, m, k):
    alpha = m+(d-2)/2
    log_norm = (math.log(math.pi)+(1-2*alpha)*math.log(2)
                +gammaln(k+2*alpha)-gammaln(k+1)
                -math.log(k+alpha)-2*gammaln(alpha))
    scale = math.exp(-.5*log_norm)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('invalid harmonic scale')
    return scale


def harmonics(p, x):
    """Homogeneous Gegenbauer lifting with analytic chart derivatives.

    The lifted d-dimensional degree-l polynomials are H_m times the
    homogeneous Gegenbauer of degree l-m with parameter m+(d-2)/2.
    Integers in the recurrence are exact; floating rescalings are used as
    exact nonzero dyadics. In d=4, the radius is identically 1 in the chart.
    """
    one = Jet(x[0].v*0+1)
    zero = Jet(x[0].v*0)
    base = [[one/math.sqrt(2*math.pi)]]
    re, im = one, zero
    for _ in range(1, p+1):
        re, im = re*x[0]-im*x[1], re*x[1]+im*x[0]
        base.append([re/math.sqrt(math.pi), im/math.sqrt(math.pi)])
    for d in (3, 4):
        out = [[] for _ in range(p+1)]
        t = x[d-1]
        r2 = one if d == 4 else x[0]*x[0]+x[1]*x[1]+x[2]*x[2]
        for m in range(p+1):
            a2 = 2*m+d-2
            c0, c1 = one, t*a2
            for k in range(p-m+1):
                if k == 0:
                    c = c0
                elif k == 1:
                    c = c1
                else:
                    c = (t*c1*(2*(k-1)+a2)-r2*c0*(k+a2-2))/k
                    c0,c1 = c1,c
                c = c*normalization(d,m,k)
                out[m+k].extend(c*h for h in base[m])
        base = out
    flat = [h*math.sqrt(2*math.pi**2) for row in base for h in row]
    flat[0] = one
    return flat


def chart_harmonics(p, chart, params):
    from verify_embedding import stereo_eval
    x, D = stereo_eval(chart, params)
    return harmonics(p, [Jet(v, tuple(g)) for v,g in zip(x,D)])


def enclosure(values):
    """Midpoints and outward radii of Arb endpoints rounded to binary64."""
    import verify_rigorous as vr
    lo = np.nextafter(np.fromiter((float(v.lower()) for v in values),float,count=len(values)),-np.inf)
    hi = np.nextafter(np.fromiter((float(v.upper()) for v in values),float,count=len(values)),np.inf)
    return vr.to_midrad(lo,hi)


def memory_needed(rows, columns):
    # Center midpoint/radius, QR copies, selected Jacobian and its radius,
    # inverse, outward BLAS products and temporary/absolute arrays. Arb jets
    # for only one node are live at a time (plus the accumulated residual).
    return 8*(20*rows*rows+8*rows*columns)+4096*rows


def prove(p, Xq, Wq):
    mode = 'free-weighted-sphere3-harmonic-krawczyk'
    def fail(reason):
        return dict(proved=False, mode=mode, reason=reason)
    from add_interpolation import memory_budget
    from verify_embedding import ball, upper_float, stereographic_chart, stereo_eval, support_disjoint
    from verify_4d import up
    import verify_rigorous as vr
    from flint import arb, ctx
    N = len(Wq)
    M = math.comb(p+4,4)-math.comb(p+2,4)
    if p < 2 or not N or len(Xq) != N or any(len(x)!=4 for x in Xq) or M > 4*N:
        return fail('not a complete free harmonic system')
    if len(set(map(tuple,Xq))) != N or any(w == 0 for w in Wq):
        return fail('requires distinct nonzero-weight nodes')
    budget = memory_budget()
    if budget is not None and memory_needed(M,4*N) > budget:
        return fail('harmonic proof exceeds available memory')
    charts = [stereographic_chart(x) for x in Xq]
    centre = [v for _,t in charts for v in t]+list(Wq)
    wb = 3*N

    def evaluate(box, selected, scales, residual=False):
        """One node at a time; all exact interval derivatives of selected columns."""
        J = np.empty((M,len(selected)))
        R = np.empty_like(J)
        F = [arb(0) for _ in range(M)] if residual else None
        if residual:
            F[0] = arb(-1)
        cols = {k:j for j,k in enumerate(selected)}
        for i,(chart,_) in enumerate(charts):
            H = chart_harmonics(p,chart,box[3*i:3*i+3])
            if len(H)!=M:
                raise ValueError('incorrect harmonic dimension')
            w = box[wb+i]
            if residual:
                for j,h in enumerate(H):
                    F[j] += w*h.v
            for a in range(4):
                k = 3*i+a if a<3 else wb+i
                if k not in cols:
                    continue
                j = cols[k]
                s = arb(float(scales[j]))
                values = [w*h.g[a]*s for h in H] if a<3 else [h.v*s for h in H]
                J[:,j],R[:,j] = enclosure(values)
        return J,R,enclosure(F) if residual else None

    with ctx.workprec(160):
        c = list(map(ball,centre))
        J,_,F = evaluate(c,list(range(4*N)),np.ones(4*N),True)
        sc = np.exp2(np.round(np.log2(np.clip(1/np.maximum(np.linalg.norm(J,axis=0),1e-300),2.**-20,2.**40))))
        try:
            _,_,perm = qr(J*sc, mode='economic',pivoting=True,check_finite=False)
            sel = list(map(int,perm[:M]))
            scales = sc[sel]
            C = inv(J[:,sel]*scales,check_finite=True)
        except (ValueError,np.linalg.LinAlgError):
            return fail('singular harmonic preconditioner')
        del J
        if not np.isfinite(C).all():
            return fail('nonfinite harmonic preconditioner')
        Fm,Fr=F
        cm,cr=vr.mm_iv(Fm[None,:],Fr[None,:],C.T)
        eta=float(np.max(vr.up(np.abs(cm)+cr)))
        if not math.isfinite(eta):
            return fail('nonfinite preconditioned residual')
        for factor in (2,10,100):
            rho=max(float(vr.up(factor*eta)),1e-60)
            box=list(c)
            for k,s in zip(sel,scales):
                box[k]=c[k]+arb(0,rho)*arb(float(s))
            J,R,_=evaluate(box,sel,scales)
            CJ,CR=vr.mm_iv(J.T,R.T,C.T)
            del J,R
            # Rows of I-CJ; transposed multiplication has columns as rows.
            q=vr.up(vr.up(np.abs(np.eye(M)-CJ))+CR)
            contraction=float(np.max(vr.up(q.sum(axis=0)*(1+vr.gamma(M+2)))))
            del CJ,CR,q
            bound=vr.up(eta+vr.up(rho*contraction))
            if not (math.isfinite(contraction) and bound<rho):
                if contraction>=1:
                    # A larger box cannot improve the actual enclosure.
                    break
                continue
            weights=box[wb:]
            pos = all(w>0 for w in weights)
            neg = any(w<0 for w in weights)
            if not pos and not neg:
                return fail('weight signs not certified')
            pts=[stereo_eval(chart,box[3*i:3*i+3])[0] for i,(chart,_) in enumerate(charts)]
            distance=max([upper_float(abs(a-ball(b))) for x,y in zip(pts,Xq) for a,b in zip(x,y)]+
                         [upper_float(abs(a-ball(b))) for a,b in zip(weights,Wq)])
            dist=Fraction(distance)
            if not support_disjoint(Xq,dist):
                return fail('node separation not certified')
            return dict(proved=True,mode=mode,dist_exact=dist,dist=up(dist),pos=pos,neg=neg,
                        equations=M,unknowns=4*N,contraction_bound=contraction,box=rho)
    return fail('harmonic Krawczyk operator does not map box into itself')
