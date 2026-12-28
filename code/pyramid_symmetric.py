"""Generate positive C4v pyramid rules of degrees 1 through 5.

Run python code/pyramid_symmetric.py --out results. Each orbit has one
height and one total weight. A noncentral orbit also has a radius parameter
r, the largest absolute horizontal coordinate. The rounded starts select
the desired roots without a random search.
"""

import argparse
import json
from itertools import product
from math import factorial
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


# c = centre line, a = axis cross, d = diagonals. Entries after the
# orbit string are heights, orbit masses, radii and an optional fixed
# (index, height) to close a system with one free parameter.
STARTS = {
    1: ("c", [.25], [4/3], [], None),
    2: ("cd", [.55, .125], [.4, .94], [.53], (1, .125)),
    3: ("ccd", [.55, .09, .17], [.38, .45, .5], [.73], (1, .09)),
    4: ("ccad", [.68, .13, .32, .04], [.15, .28, .57, .34], [.65, .66], None),
    5: ("cccaad", [.02, .23, .75, .004, .44, .125],
        [.09, .23, .07, .095, .37, .48], [.94, .52, .60], (3, .007)),
}


def moment(i, j, k):
    """Integral of x^(2i) y^(2j) z^k by horizontal square slices."""
    h = 2*i + 2*j + 2
    return 4*factorial(h)*factorial(k) / ((2*i+1)*(2*j+1)*factorial(h+k+1))


def generate(degree):
    kinds, heights, masses, radii, fixed = STARTS[degree]
    count = len(kinds)
    # Reflections kill odd horizontal powers. Swapping x and y leaves i >= j.
    indices = [(i, j, k) for i in range(degree//2 + 1) for j in range(i+1)
               for k in range(degree-2*i-2*j+1)]
    powers = np.array(indices)
    factors = []
    for i, j, k in indices:
        # Only half of an axis cross contributes to x^(2i) when i > 0.
        row = dict(c=float(i == 0), a=1 if i == 0 else .5*int(j == 0), d=1)
        factors.append([row[kind]/moment(i, j, k) for kind in kinds])

    def residual(v):
        z, w = v[:count], v[count:2*count]
        r = np.r_[np.zeros(kinds.count("c")), v[2*count:]]
        values = r**(2*(powers[:, 0:1]+powers[:, 1:2])) * z**powers[:, 2:3]
        errors = (factors * values) @ w - 1
        if fixed:
            errors = np.append(errors, z[fixed[0]]-fixed[1])
        return errors

    result = least_squares(residual, heights+masses+radii, method="lm",
                           ftol=1e-14, xtol=1e-14, gtol=1e-14)
    error = float(max(abs(result.fun)))
    if not result.success or error > 1e-13:
        raise ValueError(f"degree {degree} failed with relative residual {error}")
    v = result.x.tolist()
    radii = iter(v[2*count:])
    nodes = []
    for kind, z, mass in zip(kinds, v[:count], v[count:2*count]):
        r = 0 if kind == "c" else next(radii)
        if not (0 < z < 1 and 0 <= r < 1-z and mass > 0):
            raise ValueError("Expected positive weights and strictly interior nodes")
        if kind == "c":
            orbit = [(0, 0)]
        elif kind == "a":
            orbit = [(r, 0), (-r, 0), (0, r), (0, -r)]
        else:
            orbit = list(product([r, -r], repeat=2))
        nodes.extend([x, y, z, mass/len(orbit)] for x, y in orbit)
    script = "code/pyramid_symmetric.py"
    return dict(id=f"CA-P3-{degree:02d}-{len(nodes)}-PI-MSYM", family="minimal_fully_symmetric",
                domain="pyramid", dimension=3, degree=degree, points=len(nodes),
                quality="PI", symmetry="full", origin="found", author="OpenAI Codex (AI-assisted)",
                method=f"C4v orbits {kinds} (c centre line, a axis cross, d diagonals). "
                       "Levenberg-Marquardt solve of the independent monomial moments "
                       "scaled by their exact integrals from horizontal square slices.",
                reproduce=dict(script=script, seed=None, command=f"python {script} --out results"),
                residual_reported=error, nodes=nodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for degree in STARTS:
        rule = generate(degree)
        path = args.out / (rule["id"] + ".json")
        path.write_text(json.dumps(rule, indent=1) + "\n", encoding="utf8")
        print(path, rule["residual_reported"])
