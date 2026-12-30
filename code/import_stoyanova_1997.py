"""Evaluate Stoyanova's 1997 degree-nine hypercube formulas (n=3 and n=4).

S. B. Stoyanova, Comput. Math. Math. Phys. 37 (1997) 1007–1011,
original https://www.mathnet.ru/eng/zvmmf2016, equations (5)–(16), Tables 1–2.
For n=4 use the author's parameter q=0.6245; for n=3 no q orbit exists.
Evaluate the published block equations directly, with rational arithmetic
until the two quadratic equations; no fitting of rounded node tables.

    python code/import_stoyanova_1997.py --out DIR
"""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import permutations, product
from math import comb
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_atlas import moment_residual, margin, quality
from rule_io import dumps_rule

SOURCE = ("S. B. Stoyanova, A cubature formula of the ninth degree of accuracy for a hypercube, "
          "Comput. Math. Math. Phys. 37(9) (1997), 1007–1011; original "
          "https://www.mathnet.ru/eng/zvmmf2016, equations (5)–(16), Tables 1–2. "
          "Published mathematical formula independently evaluated (original authors' copyright).")


def dec(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def quadratic(s, p):
    s, p = dec(s), dec(p)
    root = (s*s - 4*p).sqrt()
    return (s + root)/2, (s - root)/2


def orbit(n, x):
    x = tuple(float(v) for v in x) + (0.0,)*(n-len(x))
    return sorted({tuple((s*v if v else 0.0) for v, s in zip(a, signs))
                   for a in set(permutations(x))
                   for signs in product((-1, 1), repeat=n)})


def formula(n):
    if n not in (3, 4):
        raise ValueError("This importer evaluates the published n=3 and n=4 choices only.")
    V = F(2**n)
    q = F(6245, 10000) if n == 4 else F(1)
    Q = V/(81*16*q**8) if n == 4 else F(0)
    # First eliminate the (q,q,q,q) orbit and solve the triple-orbit terms.
    c6 = (V/27 - 16*Q*q**6)/8
    c8 = (V/45 - 16*Q*q**8)/8
    m42 = V/15 - 8*(n-2)*c6 - 16*Q*q**6
    m62 = V/21 - 8*(n-2)*c8 - 16*Q*q**8
    m44 = V/25 - 8*(n-2)*c8 - 16*Q*q**8
    h = m42*m42/(m62+m44)
    u = m42/h
    v = m44/(2*h)
    B = h/(4*v)
    # The distinct pair of squared coordinates are the two roots of T²-uT+v.
    c4 = (V/9 - 8*B*v - 16*Q*q**4)/(8*(n-2))
    t = (c8-c6)/(c6-c4)
    C = (c6-c4)/(t**3-t**2)
    E = c4-C*t*t
    # Power sums of the two squared pair coordinates, computed exactly.
    powers = [F(2), u]
    for k in range(2, 5):
        powers.append(u*powers[-1]-v*powers[-2])
    moments = [V/(2*k+1)-4*(n-1)*B*powers[k]
               -8*comb(n-1, 2)*(C*t**k+E)-16*Q*q**(2*k)
               for k in range(1,5)]
    m0,m1,m2,m3 = moments
    delta = m0*m2-m1*m1
    s = (m0*m3-m1*m2)/delta
    p = (m1*m3-m2*m2)/delta
    with localcontext() as ctx:
        ctx.prec = 70
        a1,a2 = quadratic(s,p)
        b1,b2 = quadratic(u,v)
        A1 = (dec(m1)-dec(m0)*a2)/((a1-a2)*2*a1)
        A2 = (dec(m0)-2*A1*a1)/(2*a2)
        D = (dec(V)-2*n*(A1+A2)-8*comb(n,2)*dec(B)
             -8*comb(n,3)*dec(C+E)-16*dec(Q))
        specs = [((),D),((a1.sqrt(),),A1),((a2.sqrt(),),A2),
                 ((b1.sqrt(), b2.sqrt()),dec(B)),
                 ((dec(t).sqrt(),)*3,dec(C)),((1,)*3,dec(E))]
        if n == 4:
            specs.append(((dec(q),)*4,dec(Q)))
        X,W = [],[]
        for x,w in specs:
            for node in orbit(n,x):
                X.append(node)
                W.append(float(w))
    return np.array(X), np.array(W)


def rules():
    for n,domain,code,expected in ((3,"cube","C3","NO"),(4,"tesseract","C4","NI")):
        x,w = formula(n)
        residual = moment_residual(domain,9,x,w)
        assert residual < 1e-11
        assert quality(float(w.min()), margin(domain,x)) == expected
        assert len(w) == (53 if n==3 else 145)
        yield dict(id="CA-%s-09-%d-%s-STO" % (code,len(w),expected), family="stoyanova_1997",
                   domain=domain,dimension=n,degree=9,points=len(w),quality=expected,
                   symmetry="full",origin="literature",status="proposed",author="S. B. Stoyanova",
                   source=SOURCE, method="Evaluate the published orbit equations (5)–(16), "
                   "with q=0.6245 for n=4 as specified in Table 1, using exact rational block "
                   "elimination and 70-digit quadratic roots, then round to double precision. "
                   "No refitting of printed nodes or weights. code/import_stoyanova_1997.py",
                   nodes=x.tolist(),weights=w.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for rule in rules():
        dest=args.out/(rule["id"]+".json")
        dest.write_text(dumps_rule(rule),encoding="utf8")
        print(dest)


if __name__ == "__main__":
    main()
