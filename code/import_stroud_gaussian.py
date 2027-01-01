"""Evaluate published Stroud Gaussian formulas (1971), normalized for exp(-r^2).

Closed mathematical formulas, no fitting; 22-point tabulation from Burkardt's
independent Stroud formula transcription; Orive et al. (2020) confirm its count.
"""
import argparse
import itertools as it
from pathlib import Path
import sys

from flint import arb
from import_precision import precision, sqrt, decimal, unique_points

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from atlas_symmetry import rule_symmetry_key
from rule_io import _Number, write_rule
from rule_paths import new_literature_directory

D = {3: 'space_gauss', 4: 'hyperspace_gauss'}
ORIVE = 'Orive, Santos-León & Spalević (2020), doi:10.1553/etna_vol53s426'
BURKARDT = 'https://people.math.sc.edu/Burkardt/f77_src/stroud/stroud.f'


def orbit(d, v):
    return unique_points(tuple(a*s for a, s in zip(p, signs)) for p in unique_points(it.permutations(v))
                         for signs in it.product((-1, 1), repeat=d))


def record(out, d, q, rows, label, source=''):
    n = len(rows)
    W = [_Number(decimal(w * arb.pi()**(arb(d)/2), 65)) for p, w in rows]
    X = [[_Number(decimal(t, 65)) for t in p] for p, w in rows]
    symmetry = rule_symmetry_key(dict(domain=D[d], nodes=X, weights=W))
    if min(float(w) for w in W) <= 0:
        raise ValueError('Stroud rule must have positive weights')
    rid = f'CA-E{d}-{q:02}-{n}-PI-ST'
    rule = dict(id=rid, family='stroud_1971', domain=D[d], dimension=d, degree=q,
                points=n, quality='PI', symmetry=symmetry, origin='literature',
                author='A. H. Stroud', reference=2,
                source='A. H. Stroud, Approximate Calculation of Multiple Integrals, '
                       f'Prentice-Hall (1971), {label}. ' + source,
                method='Original published mathematical formula, evaluated without fitting. '
                       'Weights normalized to exp(-r^2) integral.', nodes=X, weights=W)
    path = new_literature_directory(out, 'stroud_1971', D[d], symmetry) / (rid + '.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    write_rule(path, rule)
    print(path, symmetry)


def full(out, d, q, orbits, label, source=''):
    record(out, d, q, [(p, w) for v, w in orbits if w != 0 for p in orbit(d, v)], label, source)


@precision(90)
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=ROOT / 'rules', type=Path)
    out = ap.parse_args().out
    for d in (3, 4):
        full(out, d, 3, [([sqrt(arb(d)/2)] + [0]*(d-1), arb(1)/(2*d))],
             'E_n^{r^2}:3-1, p.315', f'Reproduced also in {ORIVE}, eq.(2.1).')
        # The 4D 25-point degree-five formula has a valid numerical residual but
        # currently lacks the stock existence proof (rank deficiency); omit it.
        if d == 3:
            full(out, d, 5, [([0]*d, arb(2)/(d+2)),
                             ([sqrt(arb(d)/2+1)] + [0]*(d-1), arb(4-d)/(2*(d+2)**2)),
                             ([sqrt(arb(d)/4+arb(1)/2)]*2 + [0]*(d-2), arb(1)/(d+2)**2)],
                 'Stroud–Secrest degree-five radial formula, p.317', f'Reproduced in {ORIVE}, eq.(2.6).')
        root = sqrt(3*(8-d))
        r = sqrt((3*(8-d)-(d-2)*root)/(2*(5-d)))
        s = sqrt((3*d-2*root)/(2*(3*d-8)))
        t = sqrt((6+root)/2)
        b = arb(8-d)/(8*r**6)
        c = 1/(2**(d+3)*s**6)
        e = 1/(16*t**6)
        a = 1-2*d*b-2**d*c-2*d*(d-1)*e
        full(out, d, 7, [([0]*d, a), ([r] + [0]*(d-1), b), ([s]*d, c), ([t]*2 + [0]*(d-2), e)],
             'E_n^{r^2}:7-1 option 1', f'Closed constants also transcribed in J. Burkardt, {BURKARDT} (mathematical formula only).')

    # The published twenty-two point formula is stored at its printed precision.
    d = 4
    eta, lam, xi, mu, gamma, a, b, c = map(arb, [
        '.523945658287507', '1.19433782552719', '-.398112608509063',
        '-.318569372920112', '1.85675837424096', '.155502116982037',
        '.0777510584910183', '.00558227484231506'])
    rows = []
    for v, w in [([eta]*d, a), ([lam] + [xi]*(d-1), b), ([mu]*2 + [gamma]*(d-2), c)]:
        for p in unique_points(it.permutations(v)):
            rows += [(p, w), (tuple(-x for x in p), w)]
    record(out, d, 5, rows, 'E_4^{r^2}:5-1',
           f'Printed constants transcribed by J. Burkardt, {BURKARDT}, and count confirmed by '
           'Orive et al. (2020), Section 3 (doi:10.1553/etna_vol53s426). No adjustment of constants.')

    # The thirteen-point icosahedral E3^r2 fifth-degree rule.
    g = (1+sqrt(5))/2
    rad = sqrt(arb(5)/2/(1+g*g))
    rows = [((arb(0),)*3, arb(2)/5)]
    for i in range(3):
        for s, t in it.product((-1, 1), repeat=2):
            p = [0]*3
            p[(i+1)%3] = s*rad
            p[(i+2)%3] = t*g*rad
            rows.append((tuple(p), arb(1)/20))
    record(out, 3, 5, rows, 'E_3^{r^2} 13-point icosahedral formula, p.326',
           'Count confirmed by Orive et al. (2020), Section 3 (doi:10.1553/etna_vol53s426); '
           'the independently published Quadriceps.jl catalogue likewise identifies the same icosahedral Stroud closed form. '
           'Mathematical evaluation of the regular icosahedron, not a refit.')


if __name__ == '__main__':
    main()
