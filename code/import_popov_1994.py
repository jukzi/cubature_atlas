"""Evaluate Popov's 1994 degree-four and degree-six sphere formulas.

A. S. Popov, Russ. J. Numer. Anal. Math. Modelling 9(6), 535–546 (1994),
DOI 10.1515/rnam.1994.9.6.535.
Explicit formulas reproduced by D. V. Gorbachev, arXiv:2610.14287, p. 2.
The original publisher's article is not freely available; this implements
the explicitly reproduced algebraic formulas, not fitted table data.
"""
import argparse
import json
import math
from pathlib import Path


DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1),
              (-1, 0), (-1, -1), (0, -1), (1, -1))


def antiprism(height, phase, weight):
    radius = math.sqrt(1 - height**2)
    for k in range(8):
        x, y = DIRECTIONS[(k + phase) % 8]
        norm = math.hypot(x, y)
        yield [radius*x/norm, radius*y/norm, (-1)**k*height, 4*math.pi*weight]


def nodes(degree):
    w = 1/12 if degree == 4 else 2/45
    pts = [[0, 0, -1, 4*math.pi*w], [0, 0, 1, 4*math.pi*w]]
    if degree == 4:
        pts += list(antiprism(1/math.sqrt(5), 0, 5/48))
    elif degree == 6:
        t = math.sqrt(30)
        for sign, phase in ((1, 0), (-1, 1)):
            h = math.sqrt((13+sign*2*t)/49)
            w = (410+sign*t)/7200
            pts += list(antiprism(h, phase, w))
    else:
        raise ValueError("supported degrees are 4 and 6")
    return pts


def rules():
    for degree in (4, 6):
        pts = nodes(degree)
        yield {
            "id": f"CA-S2-{degree:02d}-{len(pts)}-PI-POP",
            "family": "popov_1994",
            "domain": "sphere",
            "dimension": 3,
            "degree": degree,
            "points": len(pts),
            "quality": "PI",
            "status": "proposed",
            "origin": "literature",
            "author": "A. S. Popov",
            "reference": 162,
            "source": "A. S. Popov, Cubature formulae for a sphere invariant under cyclic rotation groups, Russ. J. Numer. Anal. Math. Modelling 9(6) (1994) 535–546, DOI 10.1515/rnam.1994.9.6.535; exact formulas reproduced in D. V. Gorbachev, arXiv:2610.14287 (2026), p. 2, equation (2).",
            "license": "Original publication terms; independent evaluation of explicitly reproduced mathematical formulas.",
            "method": "Evaluate the published exact antiprism heights and weights and add the two poles. Expand the order-eight rotoreflection orbit; scale normalized weights by 4*pi. No fitting or alteration of formula.",
            "nodes": pts,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for rule in rules():
        (args.out/(rule["id"]+".json")).write_text(json.dumps(rule, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        print(rule["id"])


if __name__ == "__main__":
    main()
