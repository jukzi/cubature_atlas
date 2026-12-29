"""Expand the Genz–Malik 1980 embedded degree 7/5 orthotope formulas in 4D.
Formula reference: https://doi.org/10.1016/0771-050X(80)90039-X.
Independent MIT-licensed implementation:
https://github.com/zmoitier/HAdaptiveIntegration.jl/blob/a3eb3aea6a4f347b2f8d442b0052e3967e7be53f/src/Rule/orthotope.jl
No numerical refit.
"""
import argparse
import itertools
import json
import math
from pathlib import Path

SOURCE = "A. C. Genz, A. A. Malik, Remarks on algorithm 006: An adaptive algorithm for numerical integration over an N-dimensional rectangular region, Journal of Computational and Applied Mathematics 6(4) (1980), 295–302, https://doi.org/10.1016/0771-050X(80)90039-X. Exact orbit radii and rational per-node weights as implemented by Faria and Moitier (2026), MIT-licensed HAdaptiveIntegration.jl, https://github.com/zmoitier/HAdaptiveIntegration.jl/blob/a3eb3aea6a4f347b2f8d442b0052e3967e7be53f/src/Rule/orthotope.jl."
D = 4
FAMILY = "genz_malik_1980"
TAG = "GM80"


def rules():
    wh = [(12824 - 9120*D + 400*D*D)/19683, 980/6561,
          (1820-400*D)/19683, 200/19683, 6859/(19683*2**D)]
    wl = [(729-950*D+50*D*D)/729, 245/486, (265-100*D)/1458,
          25/729]
    rows = []

    def add(x, k):
        rows.append((x, 2**D*wh[k], 2**D*wl[k] if k < 4 else 0))

    add([0]*D, 0)
    for k, radius in [(1, math.sqrt(9/70)), (2, math.sqrt(9/10))]:
        for i in range(D):
            for s in (-1, 1):
                p = [0]*D
                p[i] = s*radius
                add(p, k)
    for i, j in itertools.combinations(range(D), 2):
        for s, t in itertools.product((-1, 1), repeat=2):
            p = [0]*D
            p[i], p[j] = s*math.sqrt(9/10), t*math.sqrt(9/10)
            add(p, 3)
    for mask in range(2**D):
        add([(1 if mask >> i & 1 else -1)*math.sqrt(9/19)
             for i in range(D)], 4)
    for degree in (5, 7):
        nodes = [x + [high if degree == 7 else low]
                 for x, high, low in rows if degree == 7 or low != 0]
        yield dict(id=f"CA-C4-{degree:02}-{len(nodes)}-NI-{TAG}",
                   family=FAMILY, domain="tesseract", dimension=D,
                   degree=degree, points=len(nodes), quality="NI",
                   origin="literature", status="proposed", symmetry="full",
                   author="A. C. Genz and A. A. Malik", source=SOURCE,
                   method=f"Published embedded {'higher' if degree == 7 else 'lower'}-degree orthotope formula in dimension 4, evaluated in binary64 with exact rational weights scaled to [-1,1]^4. Zero-weight corner nodes are excluded from the lower rule.",
                   nodes=nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "rules/literature/4d/tesseract/sym/genz_malik_1980")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for rule in rules():
        path = args.out / (rule["id"] + ".json")
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(rule, indent=2, ensure_ascii=False)+"\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
