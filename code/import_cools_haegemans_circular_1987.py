"""Evaluate the degree-nine rules of Cools–Haegemans, JCAM 20 (1987).

DOI 10.1016/0377-0427(87)90132-4, equations (3) and (7)–(8), k=5,A=3.
Evaluate the one-node Gaussian moment problem for the shifted upper ring,
then the two-node Gaussian problem for shifted residual moments (Radau at
zero). The quadratic roots and masses below are the resulting exact
radicals. This is independent evaluation, not numerical fitting.
"""
import argparse
from pathlib import Path
import sys

from flint import arb
from import_precision import precision, decimal, sqrt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from atlas_symmetry import rule_symmetry_key
from rule_io import _Number, write_rule
from rule_paths import new_literature_directory

FAMILY = "cools_haegemans_circular_1987"


def radial(domain):
    """Squared radii, ring masses and center mass, normalized by pi."""
    if domain == "disk":
        d = sqrt(111)
        t = [(96-4*d)/155, (96+4*d)/155, arb(4)/5]
        w = [arb(2981)/9216+5713*d/340992,
             arb(2981)/9216-5713*d/340992, arb(125)/512]
        center = arb(251)/2304
    else:
        d = sqrt(15)
        t = [(24-4*d)/7, (24+4*d)/7, arb(4)]
        w = [arb(121)/384+151*d/1920,
             arb(121)/384-151*d/1920, arb(3)/64]
        center = arb(31)/96
    return t, w, center


@precision(90)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rules")
    args = parser.parse_args()
    for domain, code in (("disk", "B2"), ("plane_gauss", "E2")):
        t, w, center = radial(domain)
        nodes = [(arb(0), arb(0))]
        mass = [center * arb.pi()]
        for squared, weight, phase in zip(t, w, (0, 0, 1)):
            radius = sqrt(squared)
            for j in range(6):
                theta = arb(2*j+phase)/6
                nodes.append((radius*theta.cos_pi(), radius*theta.sin_pi()))
                mass.append(weight*arb.pi()/6)
        coords = [[_Number(decimal(t, 60)) for t in node] for node in nodes]
        weights = [_Number(decimal(w, 60)) for w in mass]
        symmetry = rule_symmetry_key(dict(domain=domain, nodes=coords, weights=weights))
        rid = f"CA-{code}-09-19-PI-CHA87"
        record = dict(id=rid, family=FAMILY, domain=domain, dimension=2,
                      degree=9, points=19, quality="PI", symmetry=symmetry,
                      status="found", origin="literature", author="Ronald Cools, Ann Haegemans",
                      reference=208, license="Independent evaluation of mathematical formulas; original publication terms retained.",
                      source=("R. Cools and A. Haegemans, Automatic computation of knots and weights of cubature formulae for circular symmetric planar regions, JCAM 20 (1987) 153–158, doi:10.1016/0377-0427(87)90132-4, equations (3) and (7)–(8), §3.5, k=5,A=3. Mathematical construction evaluated independently; no numerical fitting."),
                      method=("Exact evaluation of the published sequential quadrature construction: normalized radial moments, one six-point ring at phase pi/6 from one-node Gaussian moment problem, two six-point rings at phase 0 from two-node Gaussian problem for shifted residual moments, and center from remaining mass. Exact symbolic polynomial and moment solution evaluated once to 60 digits."),
                      nodes=coords, weights=weights)
        dest = new_literature_directory(args.out, FAMILY, domain, symmetry)
        dest.mkdir(parents=True, exist_ok=True)
        write_rule(dest / (rid + ".json"), record)


if __name__ == "__main__":
    main()
