"""Evaluate the positive 22-node S² formula in Kotelina (2013), Prop. 5.

https://dha.spb.ru/PDF/abstractKotelina.pdf, pp. 13–14, (13)–(15).
The squared radii and weights are given explicitly. This independently
evaluates the source formula (including Reznick's earlier Waring identity),
without changing nodes or weights. Exact rational monomial tests are
performed before rounding coordinates and scaling weights by 4*pi.
"""
import argparse
from fractions import Fraction as F
from itertools import product
import json
import math
from pathlib import Path


# Numerators of squared coordinates over 7 and normalized per-node weights.
GENERATORS = (
    ((7, 0, 0), F(1, 20)),
    ((0, 7, 0), F(1, 20)),
    ((0, 0, 7), F(1, 27)),
    ((3, 0, 4), F(49, 1080)),
    ((0, 3, 4), F(49, 1080)),
    ((3, 3, 1), F(49, 1080)),
)


def exact_check(degree):
    # All odd terms vanish by independent reflection of each coordinate.
    for a in product(range(degree // 2 + 1), repeat=3):
        if 2 * sum(a) > degree:
            continue
        actual = sum(w * 2**sum(v != 0 for v in x)
                     * math.prod(F(v, 7)**e for v, e in zip(x, a))
                     for x, w in GENERATORS)
        expected = F(math.prod(math.prod(range(1, 2*e, 2)) for e in a),
                     math.prod(range(3, 3 + 2*sum(a), 2)))
        if actual != expected:
            return False
    return True


def rule():
    assert exact_check(7) and not exact_check(8)
    nodes = []
    for x, w in GENERATORS:
        for signs in product(*[(-1, 1) if v else (1,) for v in x]):
            coordinates = [s * math.sqrt(v / 7) for s, v in zip(signs, x)]
            nodes.append([*coordinates, 4 * math.pi * float(w)])
    assert len(nodes) == 22
    return {
        "id": "CA-S2-07-22-PI-KOT",
        "family": "kotelina_2013",
        "domain": "sphere",
        "dimension": 3,
        "degree": 7,
        "points": 22,
        "quality": "PI",
        "status": "proposed",
        "origin": "literature",
        "author": "N. O. Kotelina",
        "reference": 161,
        "source": "N. O. Kotelina, Spherical semidesigns and cubature formulae for calculating integrals on a sphere, dissertation abstract, Saint Petersburg State University (2013), pp. 13–14, Proposition 5, equations (13)–(15), https://dha.spb.ru/PDF/abstractKotelina.pdf. Based on an earlier Waring identity of B. Reznick (1992).",
        "license": "Original publication terms; independently evaluated mathematical formula, not copied publication text or software.",
        "method": "Evaluate the exact squared coordinates and rational weights stated in Proposition 5 and its expanded formula (15); include all sign choices and multiply the normalized per-node weights by 4*pi. No fitted or altered values.",
        "nodes": nodes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    r = rule()
    (args.out / (r["id"] + ".json")).write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(r["id"])


if __name__ == "__main__":
    main()
