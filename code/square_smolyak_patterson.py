"""Smolyak rule on the square built from the nested Patterson rules of the atlas (interval, 1..255 nodes).

A(q) = sum over level pairs (i, j) >= 1 with q - 1 <= i + j <= q of (-1)^(q - i - j) * Q_i x Q_j,
Q_i = Patterson rule with 1, 3, 7, 15, ... nodes (degrees 1, 5, 11, 23, ...). Nodes of equal position are merged.
Reported per q: node count, exact degree (largest d with all moments up to d within 1e-9), smallest weight,
number of negative weights. Compare with the atlas minimum for that degree and with the nested chains.

  python code/square_smolyak_patterson.py --out smolyak.json
"""
import argparse
import glob
import json

import numpy as np

from square_nested_d4_chain import legendre_orthonormal


def load_patterson():
    rules = []
    for n in (1, 3, 7, 15, 31, 63, 127, 255):
        f = glob.glob("rules/patterson_1968/interval/CA-C1-*-%d-PI-PA.json" % n)[0]
        rules.append(np.array(json.load(open(f))["nodes"]))
    return rules


def smolyak(rules, q):
    acc = {}
    for i in range(1, q + 1):
        for j in range(1, q + 1):
            s = i + j
            if not (q - 1 <= s <= q):
                continue
            sign = (-1) ** (q - s)
            A = rules[i - 1]
            B = rules[j - 1]
            for x, wx in A:
                for y, wy in B:
                    key = (round(float(x), 13), round(float(y), 13))
                    acc[key] = acc.get(key, 0.0) + sign * wx * wy
    keys = list(acc)
    return np.array([[k[0], k[1], acc[k]] for k in keys])


def exact_degree(nodes, tol=1e-9, maxdeg=250):
    x, y, w = nodes.T
    best = 0
    Px = legendre_orthonormal(maxdeg, x)
    Py = legendre_orthonormal(maxdeg, y)
    M = (Px * w) @ Py.T
    target = np.zeros_like(M)
    target[0, 0] = 2.0
    err = np.abs(M - target)
    for d in range(1, maxdeg + 1):
        e = max(err[a, d - a] for a in range(d + 1))
        if e < tol:
            best = d
        else:
            break
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qmax", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rules = load_patterson()
    out = []
    for q in range(2, args.qmax + 1):
        nodes = smolyak(rules, q)
        nodes = nodes[np.abs(nodes[:, 2]) > 1e-15]
        d = exact_degree(nodes)
        neg = int((nodes[:, 2] < 0).sum())
        print(f"q={q}: {len(nodes)} nodes, exact degree {d}, smallest weight {nodes[:, 2].min():.2e}, negative weights {neg}", flush=True)
        out.append({"q": q, "N": len(nodes), "degree": d, "negative": neg, "wmin": float(nodes[:, 2].min())})
    if args.out:
        json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()
