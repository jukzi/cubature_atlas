"""Merge a light upper-only point of an embedded pair into its nearest neighbor.

Optionally average nearly centrally symmetric point/weight pairs before the
joint proof. This produces a numerical proposal; both rules must still pass
normal moment, geometry, and shared-node checks.
"""

import argparse
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.spatial import cKDTree

import embedded_search as emb
from rule_io import load_rule, write_rule


def merge_light(rule, central=False):
    p = np.asarray(rule['nodes'], dtype=float).copy()
    w = np.asarray(rule['weights'], dtype=float).copy()
    info = rule['embedding']
    support = dict(info['weights'])
    if info.get('extra_nodes') or len(support) >= len(w) - 1:
        raise ValueError('need a fully embedded pair with removable upper-only point')
    i = min((i for i in range(len(w)) if i not in support), key=lambda i: w[i])
    distances = np.linalg.norm(p-p[i], axis=1)
    distances[i] = np.inf
    j = int(np.argmin(distances))
    w[j] += w[i]
    p = np.delete(p, i, axis=0)
    w = np.delete(w, i)
    support = {k-(k>i): weight for k, weight in support.items()}
    if central:
        d, partner = cKDTree(p).query(-p)
        if max(d)>1e-8:
            raise ValueError('remaining nodes not nearly central')
        for a,b in enumerate(partner):
            if partner[b]!=a or ((a in support)!=(b in support)):
                raise ValueError('incompatible central support')
            if a<=b:
                p[a] = (p[a]-p[b])/2
                p[b] = -p[a]
                w[a] = w[b] = (w[a]+w[b])/2
                if a in support:
                    support[a] = support[b] = (support[a]+support[b])/2
    idx = sorted(support)
    order = idx + [i for i in range(len(w)) if i not in support]
    x, wh, wl = p[order], w[order], np.array([support[i] for i in idx])
    if not emb.valid_pair(rule['domain'], rule['degree'], x, wh, wl):
        raise ValueError('merged pair fails stock numerical checks')
    return x, wh, wl


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source')
    ap.add_argument('--central', action='store_true')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()
    r = load_rule(a.source)
    result = merge_light(r, a.central)
    cmd = shlex.join(['python', 'code/embedded_merge_light.py',
                      'results/' + Path(a.source).name,
                      *(['--central'] if a.central else []), '--out', 'results'])
    record = emb.candidate_record(r['domain'], r['degree'], result, (a.source,r), cmd, 0)
    record['method'] = ('Merge light upper-only point into nearest neighbor; '
                        + ('average central inversion pairs. ' if a.central else '')
                        + r['method'])
    record['reproduce']['script'] = 'code/embedded_merge_light.py'
    a.out.mkdir(parents=True, exist_ok=True)
    write_rule(a.out/(record['id']+'.json'), record)
    print(record['id'], record['embedding']['points'], flush=True)


if __name__ == '__main__':
    main()
