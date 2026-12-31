"""Import the published Gaussian nested intermediate rules, no numerical search."""
import argparse
from decimal import Decimal
import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from embedding import replace_embedding_certificate
from rule_io import _Number, write_rule
from rule_paths import new_literature_directory
from verify_embedding import certify

FAMILY = 'genz_keister_intermediates_2010'
SOURCE = 'https://people.math.sc.edu/Burkardt/m_src/quadrule/hermite_gk16_set.m'
SHA = '8c87ca6a99f8471eeb1d186dc2f693a17dec371e98ccfad0a1bf2563fb715eab'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', type=Path)
    parser.add_argument('--out', default=ROOT / 'rules', type=Path)
    args = parser.parse_args()
    raw = args.table.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('Unexpected table')
    rows = {}
    for match in re.finditer(r'(?:if|elseif) \( n == (\d+) \)(.*?)(?=\n  (?:elseif|else))', raw.decode('ascii'), re.S):
        n = int(match[1])
        x = list(map(_Number, re.findall(r' x\(\s*\d+\) =\s*([+-]?\d+\.\d+E[+-]\d+);', match[2])))
        w = list(map(_Number, re.findall(r' w\(\s*\d+\) =\s*([+-]?\d+\.\d+E[+-]\d+);', match[2])))
        assert len(x) == len(w) == n
        rows[n] = (x, w)
    for degree, n, lower in [(7, 7, 3), (17, 17, 9)]:
        x, w = rows[n]
        lx, lw = rows[lower]
        lookup = {Decimal(a): i for i, a in enumerate(x)}
        quality = 'PI' if all(Decimal(v) > 0 for v in w) else 'NI'
        lower_quality = 'PI' if all(Decimal(v) > 0 for v in lw) else 'NI'
        rid = f'CA-E1-{degree:02}-{n}-{quality}-GK16'
        rule = dict(id=rid, family=FAMILY, domain='line_gauss', dimension=1, degree=degree,
                    points=n, quality=quality, symmetry='full', origin='literature',
                    author='Genz, Keister; intermediate tables published by J. Burkardt',
                    source='Alan Genz, Bradley Keister (1996), JCAM 71 299–309; '
                           f'John Burkardt published intermediate exactness tables, 2010, {SOURCE}; SHA256 {SHA}.',
                    method='Original published numerical tables, no fitting.',
                    nodes=[[a] for a in x], weights=w,
                    embedding=dict(degree=degree-2, points=lower, status='found', quality=lower_quality,
                                   weights=[[lookup[Decimal(a)], b] for a, b in zip(lx, lw)]))
        folder = new_literature_directory(args.out, FAMILY, 'line_gauss', 'full')
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (rid + '.json')
        write_rule(path, rule)
        certificate = certify(path, joint=True)
        if not certificate.get('proved'):
            raise ValueError(f'Published embedding not certified: {path}')
        path.write_text(replace_embedding_certificate(path.read_text(encoding='utf8'), certificate), encoding='utf8')


if __name__ == '__main__':
    main()
