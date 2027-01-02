"""Evaluate the published 16-node Gaussian degree-eight design from Bannai et al. (2010).

Journal Section 3.2, 'Almost tight Gaussian 8-design'; also Hirao thesis Appendix A.1, Figure A.4. The printed normalized weights
sum to one. Definition 2.19 uses exp(-alpha*r**2), alpha=1 here.
The three regular pentagons have relative phases (0, pi/5, 0), up to a
common rotation. This follows algebraically from the two required zero
harmonic moments of angular frequency 5: sum_i w_i r_i**5 exp(i*5*phi_i)
and sum_i w_i r_i**7 exp(i*5*phi_i). The middle terms have magnitude
equal to the other two combined, hence opposite phase. No fit is used.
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
    radii = [sqrt(6), (sqrt(78)+sqrt(6))/6, (sqrt(78)-sqrt(6))/6]
    weights = [arb(1)/540, arb(37)/540-53*sqrt(13)/3510,
               arb(37)/540+53*sqrt(13)/3510]
    rows = [((arb(0), arb(0)), arb(11)/36)]
    for radius, weight, phase in zip(radii, weights, (0,1,0)):
        for j in range(5):
            theta = arb(2*j+phase)/5
            rows.append(((radius*theta.cos_pi(), radius*theta.sin_pi()), weight))
    coords = [[_Number(decimal(t,65)) for t in x] for x,w in rows]
    mass = [_Number(decimal(w*arb.pi(),65)) for x,w in rows]
    family = 'bannai_et_al_2010'
    domain = 'plane_gauss'
    rid = 'CA-E2-08-16-PI-BBHS'
    symmetry = rule_symmetry_key(dict(domain=domain, nodes=coords, weights=mass))
    record = dict(id=rid, family=family, domain=domain, dimension=2,
                  degree=8, points=16, quality='PI', symmetry=symmetry,
                  status='proven', origin='literature', reference=204, author='Eiichi Bannai, Etsuko Bannai, Masatake Hirao, Masanori Sawa',
                  source=('E. Bannai, E. Bannai, M. Hirao and M. Sawa, Cubature formulas in numerical analysis '
                          'and Euclidean tight designs, European Journal of Combinatorics 31 (2010), 423–441, '
                          'DOI 10.1016/j.ejc.2009.03.035, Section 3.2, Almost tight Gaussian 8-design. '
                          'Also M. Hirao, doctoral thesis (Nagoya University, 2010), Appendix A.1 and Figure A.4, '
                          'https://hdl.handle.net/2237/13434. Mathematical formula only, no source text copied.'),
                  method=('The listed exact radii and per-node normalized weights are evaluated at 65 digits. '
                          'Three concentric regular pentagons at phases 0, pi/5, 0 follow from cancellation '
                          'of the angular-frequency-5 harmonics at degrees 5 and 7. '
                          'Weights multiplied by pi to match the unnormalized exp(-r^2) integral. No fitting.'),
                  nodes=coords, weights=mass)
    directory = new_literature_directory(args.out, family, domain, symmetry)
    directory.mkdir(parents=True, exist_ok=True)
    write_rule(directory / (rid + '.json'), record)


if __name__ == '__main__':
    main()
