"""Import the original Zhang--Cui--Liu (2009) PHG numerical tables.

Use src/quad.c from author release phg-0.7.0-20090113.tar.bz2
(https://lsec.cc.ac.cn/phg/download/).  The code reads only the active
numerical tables, expands barycentric permutations and multiplies each
unit-normalized weight by the exact reference simplex volume.  No refit.
"""
import argparse
from decimal import Decimal as D, localcontext
import itertools
import json
from math import factorial
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from rule_io import _Number, write_rule, content_sha
from rule_paths import domain_rule_files

FAMILY = 'zhang_cui_liu_2009'
SOURCE = ('L. Zhang, T. Cui, H. Liu: A set of symmetric quadrature rules on triangles and tetrahedra. '
          'J. Comput. Math. 27(1) (2009), 89–96, DOI:10.4208/jcm.v27.n1.p89. '
          'Author PHG 0.7.0 (2009-01-13), src/quad.c revision 1.166 (2008-08-05); Tables 4.1 and 4.2.')
COUNTS = {2: [1,3,6,6,7,12,15,16,19,25,28,33,37,46,52,55,61,72,73,88,91],
          3: [1,4,8,14,14,24,36,46,61,81,109,140,171,236]}


def active_tables(text):
    start = text.index('/*--------------------------- 2D cubature rules')
    end = text.index('QUAD QUAD_3D_P14_', start)
    text = text[start:end]
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
    # The published release selects #else of disabled alternate rules.
    text = re.sub(r'^#if 0\b.*?^#else\b(.*?)^#endif\b[^\n]*', r'\1', text,
                  flags=re.M | re.S)
    if re.search(r'^\s*#(?:if|else|endif)', text, re.M):
        raise ValueError('unexpected preprocessor branch in source tables')
    return text


def read_orbits(text, dim, degree):
    arrays = []
    for suffix, macro in [('wts', 'Dup'), ('pts', 'Perm')]:
        body, = re.findall(rf'static FLOAT QUAD_{dim}D_P{degree}_{suffix}\[[^\]]*\]\s*=\s*\{{(.*?)\}};', text, re.S)
        entries = []
        for kind, args in re.findall(rf'{macro}(\d+)\(([^()]*)\)', body):
            args = [D(arg.strip().rstrip('Ll')) for arg in args.split(',')]
            entries.append((kind, args))
        arrays.append(entries)
    weights, points = arrays
    assert len(weights) == len(points)
    for (wk, (w,)), (pk, a) in zip(weights, points):
        assert wk == pk
        if pk in ('3','4'):
            # The exact rational barycenter is known; use 45-digit representation.
            b = [D(1) / (dim+1)] * (dim+1)
        elif pk == '21': b = [a[0], a[0], 1 - 2*a[0]]
        elif pk == '111': b = [*a, 1-sum(a)]
        elif pk == '31': b = [a[0]]*3 + [1-3*a[0]]
        elif pk == '22': b = [a[0]]*2 + [D('.5')-a[0]]*2
        elif pk == '211': b = [a[0], a[0], a[1], 1-2*a[0]-a[1]]
        elif pk == '1111': b = [*a, 1-sum(a)]
        else: raise ValueError(pk)
        assert len(b) == dim + 1 and min(b)>0 and w>0
        for p in sorted(set(itertools.permutations(b))):
            yield [*p[1:], w / factorial(dim)]


def validate(rows, dim, degree):
    r = np.array(rows, dtype=float)
    x, w = r[:, :-1], r[:, -1]
    assert len(set(map(tuple, x))) == len(x)
    margin = min(float(x.min()), float((1-x.sum(axis=1)).min()))
    assert margin > 0 and min(w)>0
    maxerr = 0.
    for e in itertools.product(range(degree+1), repeat=dim):
        if sum(e)>degree: continue
        exact = np.prod([factorial(k) for k in e], dtype=object)/factorial(sum(e)+dim)
        approx = np.sum(w*np.prod(x**e, axis=1))
        maxerr = max(maxerr, abs(float(exact)-approx)*factorial(dim))
    assert maxerr <= 1e-12, (dim, degree, maxerr)
    return dict(max_normalized_monomial_error=maxerr, min_weight=float(min(w)), inside_margin=margin)


def matching_existing(rows, previous, dim, degree):
    a = np.array(rows, dtype=float)
    for path in previous:
        data = json.loads(path.read_text(encoding='utf8'))
        if data['degree'] < degree or len(data['nodes'])!=len(a): continue
        b = np.array(data['nodes'], dtype=float)
        if b.shape != a.shape: continue
        # All rows include weight. Require a one-to-one pairing and sub-pm agreement.
        dist, idx = cKDTree(b).query(a, p=np.inf)
        if np.max(dist) <= 1e-12 and len(set(idx))==len(a):
            return str(path)
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quad_c', type=Path)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--reference', type=int, default=96)
    args=parser.parse_args()
    text=active_tables(args.quad_c.read_text())
    manifest=[]
    with localcontext() as ctx:
        ctx.prec=48
        for dim, counts in COUNTS.items():
            domain = 'triangle' if dim==2 else 'tetra'
            code = 'T2' if dim==2 else 'T3'
            # Target matching by the filename point count; avoid loading unrelated high-degree rules.
            previous_by_n={count: [p for p in domain_rule_files(args.root/'rules', domain, f'CA-*-*-{count}-*.json') if p.is_file() and p.parent.name != FAMILY] for count in set(counts)}
            for degree,count in enumerate(counts,1):
                rows=list(read_orbits(text,dim,degree))
                assert len(rows)==count, (dim,degree,count,len(rows))
                stats=validate(rows,dim,degree)
                match=matching_existing(rows,previous_by_n[count],dim,degree)
                record=dict(domain=domain,degree=degree,count=count,**stats)
                if match:
                    record['duplicate']=str(Path(match).relative_to(args.root)); manifest.append(record); continue
                rule_id=f'CA-{code}-{degree:02}-{count}-PI-ZCL'
                # Preserve raw decimal numbers exactly (including complementary barycentric
                # components); only the fixed volume and rational centroid need division.
                num=lambda x: _Number(str(x))
                data=dict(id=rule_id,family=FAMILY,domain=domain,dimension=dim,degree=degree,
                          points=count,quality='PI',origin='literature',method='Original PHG orbit coefficients, expanded in Cartesian coordinates; weights scaled by reference simplex volume, no refit.',
                          author='Zhang–Cui–Liu',source=SOURCE,reference=args.reference,
                          nodes=[[num(x) for x in p[:-1]] for p in rows],weights=[num(p[-1]) for p in rows])
                folder=args.root/'rules/literature'/f'{dim}d'/domain/'sym'/FAMILY
                folder.mkdir(parents=True,exist_ok=True)
                path=folder/(rule_id+'.json')
                write_rule(path,data)
                record.update(path=str(path.relative_to(args.root)),core=content_sha(path.read_text()))
                manifest.append(record)
                previous_by_n[count].append(path)
    args.manifest.write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'{len(manifest)} source tables validated; {sum("path" in r for r in manifest)} new, {sum("duplicate" in r for r in manifest)} duplicates')


if __name__=='__main__': main()
