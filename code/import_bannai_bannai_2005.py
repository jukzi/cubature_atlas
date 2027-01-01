"""Evaluate the two regular triangles Gaussian 4-design from Bannai & Bannai (2005).
Theorem 1.4; also Bannai et al. (2012), pp. 110–111, case t=4.
For exp(-r^2) on R^2, radii sqrt(3 +/- sqrt(5)), normalized
per-node weights 1/6 -/+ sqrt(5)/15, relative phase pi/3.
Multiply normalized mass by pi. Exact evaluation, not a numerical fit.
"""
import argparse
from pathlib import Path
import sys
from flint import arb
from import_precision import precision, decimal, sqrt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from atlas_symmetry import rule_symmetry_key
from rule_io import _Number, write_rule
from rule_paths import new_literature_directory


@precision(90)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'rules')
    args = parser.parse_args()
    radii = [sqrt(3-sqrt(5)), sqrt(3+sqrt(5))]
    weights = [arb(1)/6+sqrt(5)/15, arb(1)/6-sqrt(5)/15]
    rows = []
    for radius, weight, phase in zip(radii, weights, (0,1)):
        for j in range(3):
            theta = arb(2*j+phase)/3
            rows.append(((radius*theta.cos_pi(), radius*theta.sin_pi()), weight))
    coords = [[_Number(decimal(t,65)) for t in x] for x,w in rows]
    mass = [_Number(decimal(w*arb.pi(),65)) for x,w in rows]
    family = 'bannai_bannai_2005'
    domain = 'plane_gauss'
    rid = 'CA-E2-04-6-PI-BB05'
    symmetry = rule_symmetry_key(dict(domain=domain, nodes=coords, weights=mass))
    record = dict(id=rid, family=family, domain=domain, dimension=2,
                  degree=4, points=6, quality='PI', symmetry=symmetry, reference=205,
                  status='proven', origin='literature', author='Eiichi Bannai, Etsuko Bannai',
                  source=('E. Bannai and E. Bannai, Tight Gaussian 4-Designs, Journal of Algebraic '
                          'Combinatorics 22 (2005), 39–63, DOI 10.1007/s10801-005-2505-3, '
                          'Theorem 1.4. Also explicit case t=4 in Bannai et al. (2012), pp. 110–111, '
                          'DOI 10.1007/s10801-011-0295-3. Mathematical formula only.'),
                  method=('The two concentric regular triangles are evaluated at 65 digits and '
                          'rotated by pi/3 relative to each other. Published normalized per-node '
                          'weights multiplied by pi, to match the unnormalized exp(-r^2) integral. No fitting.'),
                  nodes=coords, weights=mass)
    directory = new_literature_directory(args.out, family, domain, symmetry)
    directory.mkdir(parents=True, exist_ok=True)
    write_rule(directory / (rid + '.json'), record)


if __name__ == '__main__':
    main()
