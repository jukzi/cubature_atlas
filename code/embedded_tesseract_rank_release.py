"""Release a rank-deficient embedded centrally symmetric tesseract rule.

Add two lower support orbits among existing high-rule nodes, with opposite
projection onto the missing left singular direction. The initial weights
cancel that direction to first order. Refit all joint equations afterward.
"""
import argparse
from pathlib import Path
import shlex
import sys
import time

import numpy as np

from embedded_tesseract_central_union import Pair
from rule_io import load_rule, write_rule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rule', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=80)
    args = parser.parse_args()
    rule = load_rule(args.rule)
    degree = rule['degree']
    nodes = np.array(rule['nodes'])
    weights = np.array(rule['weights'])
    lower = np.array(rule['embedding']['weights'])
    x = nodes[:-1:2]
    w = np.r_[weights[:-1:2] / 8, weights[-1] / 16]
    v = lower[::2, 1] / 8
    n = len(v)
    # This replay expects alternating antipodal pairs followed by the centre,
    # with the lower support occupying the first n pairs.
    if rule['domain'] != 'tesseract' or len(nodes) != 2 * len(x) + 1:
        raise ValueError('expected an odd centrally symmetric tesseract rule')
    if not np.allclose(nodes[:-1:2], -nodes[1:-1:2], rtol=0, atol=1e-12):
        raise ValueError('nodes must be consecutive antipodal pairs')
    if not np.array_equal(lower[:, 0], np.arange(len(lower))):
        raise ValueError('expected the first lower nodes to be shared')
    if not np.allclose(nodes[-1], 0, atol=1e-12):
        raise ValueError('expected the last node at the centre')
    end = time.monotonic() + args.seconds
    pair = Pair(degree, len(x), n, end)
    jacobian = pair.calc(pair.pack(x, w, v), True)
    u, s, _ = np.linalg.svd(jacobian, full_matrices=False)
    print('singular values', s[-4:], flush=True)
    values = pair.L.evaluate(x[n:], False)
    c = u[-len(values):, -1] @ values
    ranking = np.argsort(c)
    for index in range(min(4, len(c) // 2)):
        if time.monotonic() >= end:
            break
        ip = ranking[-1 - index]
        im = ranking[index]
        if c[ip] <= 0 or c[im] >= 0:
            continue
        additions = np.array([ip + n, im + n])
        order = np.r_[np.arange(n), additions,
                      [i for i in range(n, len(x)) if i not in additions]]
        xx = x[order]
        ww = np.r_[w[:-1][order], w[-1]]
        weight1 = .0005
        weight2 = -weight1 * c[ip] / c[im]
        if weight1 + weight2 >= 1:
            continue
        vv = np.r_[v * (1 - weight1 - weight2), weight1, weight2]
        model = Pair(degree, len(xx), len(vv), min(end, time.monotonic() + 20))
        fit = model.fit(xx, ww, vv, tol=2e-15)
        if fit is None:
            continue
        xx, ww, vv, raw = fit
        singular = np.linalg.svd(
            model.calc(model.pack(xx, ww, vv), True), compute_uv=False)
        print('new singular values', singular[-4:], flush=True)
        rule['nodes'] = raw[0].tolist()
        rule['weights'] = raw[1].tolist()
        rule['embedding']['points'] = len(raw[2])
        rule['embedding']['weights'] = [[i, float(weight)] for i, weight in enumerate(raw[2])]
        rule['method'] = ('Rank release by adding two balanced high-only antipodal '
                          'pairs to the lower support. ' + rule['method'])
        rule['reproduce']['command'] += (
            ' && python code/embedded_tesseract_rank_release.py ' + shlex.join(sys.argv[1:]))
        rule['reproduce']['script'] = 'code/embedded_tesseract_rank_release.py'
        args.out.mkdir(parents=True, exist_ok=True)
        write_rule(args.out / (rule['id'] + '.json'), rule)
        return


if __name__ == '__main__':
    main()
