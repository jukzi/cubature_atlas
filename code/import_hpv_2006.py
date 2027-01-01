"""Evaluate the lattice-shell formula in de la Harpe–Pache–Venkov (2006).

DOI 10.1090/S1061-0022-07-00946-6, Table 6, Lemma 9 and section 6.4.
Exact rational probability weights on the three prescribed shells, not a
numerical refit of published data. The physical mass is 2*pi**2.
"""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import math
from pathlib import Path
import json


def shells(m):
    r = math.isqrt(m)
    integer = [(v, m) for v in product(range(-r, r+1), repeat=4)
               if sum(x*x for x in v) == m and sum(v) % 2 == 0]
    r = math.isqrt(2*m)
    dual = [(v, 2*m) for v in product(range(-r, r+1), repeat=4)
            if sum(x*x for x in v) == 2*m and len(set(x % 2 for x in v)) == 1]
    return integer + dual


def shell_moment(shell, e):
    return sum(math.prod(Fraction(v[i]**(2*e[i]), n**e[i]) for i in range(4))
               for v, n in shell)


def moment(e):
    total = sum(e)
    return Fraction(math.prod(math.prod(range(1, 2*k, 2)) for k in e),
                    math.prod(4+2*i for i in range(total)))


def rule():
    layers = [shells(m) for m in (2, 6, 10)]
    mass = [Fraction(97, 46080), Fraction(81, 35840), Fraction(625, 387072)]
    assert list(map(len, layers)) == [48, 192, 288]
    # The weights are the unique solution of the source's invariant moment
    # identities. Check all independent even moments exactly; reflection
    # symmetry makes all remaining odd moments vanish.
    for e in product(range(8), repeat=4):
        if sum(e) <= 7:
            assert sum(w*shell_moment(layer, e) for w, layer in zip(mass, layers)) == moment(e)
    defect = sum(w*shell_moment(layer, (8,0,0,0)) for w, layer in zip(mass, layers))-moment((8,0,0,0))
    assert defect == Fraction(169,24576000)
    with localcontext() as ctx:
        ctx.prec = 75
        pi = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286")
        rows = []
        for w, layer in zip(mass, layers):
            weight = 2*pi*pi*Decimal(w.numerator)/Decimal(w.denominator)
            for v, m in layer:
                scale = Decimal(m).sqrt()
                rows.append([*[float(Decimal(x)/scale) for x in v], float(weight)])
    assert len({tuple(row[:4]) for row in rows}) == 528
    return {"id":"CA-S3-15-528-PI-HPV","family":"de_la_harpe_pache_venkov_2006",
            "domain":"sphere3","dimension":4,"degree":15,"points":528,"quality":"PI",
            "symmetry":"full","author":"Pierre de la Harpe; Claude Pache; Boris Venkov",
            "origin":"literature","reference":199,
            "source":"Algebra i Analiz 18(1), 162–186 (2006); DOI 10.1090/S1061-0022-07-00946-6; arXiv:math/0505510. Independent evaluation of the mathematical formula; no article or source code reproduced.",
            "method":"Lemma 9, section 6.4 and Table 6: normalized D4 and sqrt(2)D4* shells of squared norm 2,6,10, uniquely prescribed exact rational per-shell weights with total mass 2π². Table 6 specifies all three shells.",
            "nodes":rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = rule()
    (args.out/(result["id"]+".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
