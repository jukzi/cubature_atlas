"""Evaluate Stoyanova (1992), equation (9), on S² and S³.

Original: https://www.mathnet.ru/eng/zvmmf2787, pp. 1844–1851.
The printed tables are inaccurate (~2e-7 in the constant equation).
This independently evaluates the mathematical equations, not the table
digits and not a numerical refit. No original implementation is copied.

Use elementary symmetric polynomials e_j in the squared coordinates.
The four-coordinate orbit is determined first by e4, e2*e4, e3*e4.
Eliminating the all-equal orbit gives
  (4*t-1)^2*(16*t-3)=0, t=gamma^2;
the distinct orbit uses t=3/16 as in (5). This also fixes the printed
1/4 coordinates of the all-equal orbit to 1/2 by the unit-norm equation.

After subtracting these two orbit contributions (none for n=3),
let b1,b2,b3,b4 be the residual expectations of e3, e3^2, e2*e3,
e2^2*e3, respectively. If P=b3-b1/3 and R=b4-2*b3/3+b1/9,
the generic triple has e2=1/3+R/P, mass*e3=P^2/R,
and e3=1/27+(b2-b1/27)/(mass*e3). The equal triple gets the
remaining e3 mass. Solving x^3-x^2+e2*x-e3 gives all squared roots.
These elimination identities are equation (9) in elementary-symmetric
form. Subtract the triple contributions; for a_j the remaining e2^j,
the pair has e2=(a3-a2/4)/(a2-a1/4), exactly the source's quadratic;
solve for the two pair masses and use normalization for the axes.
The rational constants below are the resulting exact values.

The exact normalized moment identities are tested via Newton power
sums and rational distinct-index sums. Only the decimal serialization
uses floating point; CI must still verify the stored rule.
"""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import permutations, product
import math
def dec(q):
    return D(q.numerator)/D(q.denominator)
def bisect(poly, lo, hi):
    lo, hi = D(lo), D(hi)
    assert poly(lo)*poly(hi)<0
    for _ in range(260):
        mid=(lo+hi)/2
        if poly(lo)*poly(mid)<=0: hi=mid
        else: lo=mid
    return (lo+hi)/2
def orbits(n):
    with localcontext() as ctx:
        ctx.prec=80
        if n==3:
            pair=F(1,26)
            p=F(117,507)
            r=F(5,507)
            coeff=[F(-8,495), F(2704,190575), F(256,38115), F(2197,184800), F(81,6160)]
            intervals=[("0","0.1"),("0.1","0.5"),("0.5","1")]
        elif n==4:
            pair=F(117,560)
            p=F(273,1352)
            r=F(3,1352)
            coeff=[F(19421,4717440),F(-6125,145314),F(1307,77280),F(28561,2479680),F(21141,5143040)]
            intervals=[("0","0.1"),("0.1","0.5"),("0.5","1")]
        else: raise ValueError(n)
        poly=lambda z:z**3-z**2+dec(p)*z-dec(r)
        a=(1+(1-4*dec(pair)).sqrt())/2
        b=[bisect(poly,lo,hi) for lo,hi in intervals]
        gens=[(D(1),),(a,1-a),(D("0.5"),)*2,tuple(b),(D(1)/3,)*3]
        if n==4:
            gens += [(D(3)/16,)*3+(D(7)/16,), (D("0.25"),)*4]
            coeff += [F(128,19845), F(-3,280)]
        for gen,w in zip(gens,coeff):
            vals=tuple(x.sqrt() for x in gen)+(D(0),)*(n-len(gen))
            pts=sorted({tuple(x*s for x,s in zip(v,sign)) for v in set(permutations(vals)) for sign in product((-1,1),repeat=n)})
            yield pts,w
def nodes(n):
    volume=4*math.pi if n==3 else 2*math.pi**2
    orb=list(orbits(n))
    assert sum(len(points)*w for points,w in orb)==1
    return [[*(float(x) for x in v),float(w)*volume] for points,w in orb for v in points]

from functools import lru_cache

@lru_cache(None)
def root_power_sum(poly, k):
    """Newton power sums of the roots of a monic polynomial."""
    m = len(poly)
    if k == 0:
        return F(m)
    if k <= m:
        return -sum(poly[j - 1] * root_power_sum(poly, k - j)
                    for j in range(1, k)) - k * poly[k - 1]
    return -sum(poly[j - 1] * root_power_sum(poly, k - j)
                for j in range(1, m + 1))

def distinct_sum(exps, p):
    """Sum products over ordered distinct coordinate positions."""
    if not exps:
        return F(1)
    first, *rest = exps
    val = p(first) * distinct_sum(rest, p)
    for j in range(len(rest)):
        merged = list(rest)
        merged[j] += first
        val -= distinct_sum(merged, p)
    return val

def exact_moment(n, exps):
    num = math.prod(math.prod(range(1, 2 * a, 2)) for a in exps)
    den = math.prod(range(n, n + 2 * sum(exps), 2))
    return F(num, den)

def check_formula(n, degree):
    # The sign group makes all odd monomials vanish exactly.
    data = list(orbits(n))
    if n == 3:
        pair, p, r = F(1,26), F(117,507), F(5,507)
    else:
        pair, p, r = F(117,560), F(273,1352), F(3,1352)
    fixed = [(F(1),), None, (F(1,2),)*2, None, (F(1,3),)*3]
    if n == 4:
        fixed += [(F(3,16),)*3+(F(7,16),), (F(1,4),)*4]
    def power(i, k):
        if i == 1:
            return root_power_sum((F(-1), pair), k)
        if i == 3:
            return root_power_sum((F(-1), p, -r), k)
        return sum(x**k for x in fixed[i])
    for a in product(range(degree//2+1), repeat=n):
        if sum(a) > degree//2:
            continue
        nonzero = [e for e in a if e]
        count = math.prod(range(n-len(nonzero)+1, n+1))
        got = sum(len(pts)*w*distinct_sum(nonzero, lambda k:power(i,k))/count
                  for i,(pts,w) in enumerate(data))
        if got != exact_moment(n,a):
            return False
    return True

def rules():
    for n, domain, key in ((3,"sphere","S2"), (4,"sphere3","S3")):
        assert check_formula(n,15)
        assert not check_formula(n,16)
        pts = nodes(n)
        N = len(pts)
        yield {
            "id": f"CA-{key}-15-{N}-NI-ST92",
            "family": "stoyanova_1992",
            "domain": domain,
            "dimension": n,
            "degree": 15,
            "points": N,
            "quality": "NI",
            "origin": "literature",
            "author": "S. B. Stoyanova",
            "reference": 160,
            "source": "S. B. Stoyanova, Cubature formulae of the fifteenth degree of accuracy for a hypersphere, Comput. Math. Math. Phys. 32(12), 1675–1683 (1992), equation (9), https://www.mathnet.ru/eng/zvmmf2787",
            "license": "Original publication terms; independent evaluation of the mathematical equations, not copied source code or tables.",
            "method": "Exact rational elimination of the original equation (9), selecting the distinct roots indicated by the author's table; squared-coordinate roots evaluated from quadratic/cubic polynomials and expanded under signed permutations; weights scaled from surface mean to surface area. This is an evaluation of the published formula, not a transcription of its inaccurate decimal table or a numerical refit.",
            "symmetry": "full",
            "status": "proposed",
            "nodes": pts,
        }

def main():
    import argparse
    import json
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for r in rules():
        (args.out/(r["id"]+".json")).write_text(json.dumps(r,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        print(r["id"])

if __name__ == "__main__":
    main()
