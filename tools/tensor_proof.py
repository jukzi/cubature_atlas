"""Existence proof for square and cube rules that are exact tensor products of one 1D rule.

If the nodes of a square (cube) rule are S x S (S x S x S) and the weight of every node is the product
u_i u_j (u_i u_j u_k) of the weights of a 1D rule, the rule is exact for every polynomial of degree <= n
as soon as the 1D rule is exact for degree n: every monomial x^a y^b with a + b <= n factorises and
a, b <= n. The large 2D (3D) Jacobian is therefore not needed; the interval proof of the 1D rule
(`prove("interval", ...)` of verify_rigorous, Krawczyk test) shows that an exact 1D rule exists near
(S, u). The product of that exact rule is an exact rule near the stored one, with the same signs.

The stored numbers are matched exactly: the coordinate sets must agree as sets of rationals, and the
weights must agree with the product of the 1D weights within REL_TOL (rounding of the stored products).
Returns None if the rule is not such a tensor product. The stored-number check of the whole rule is
done by the caller as for every rule; nothing here changes the rule or the proof tolerance.
"""
import time
from fractions import Fraction

import numpy as np

REL_TOL = 1e-12


def prove(dom, n, X, W, Xq, prove_1d):
    d = {"square": 2, "cube": 3}.get(dom)
    if d is None:
        return None
    t0 = time.time()
    N = len(W)
    S = sorted(set(p[0] for p in Xq))
    m = len(S)
    if m ** d != N or any(set(p[c] for p in Xq) != set(S) for c in range(d)):
        return None
    index = {x: i for i, x in enumerate(S)}
    idx = [tuple(index[v] for v in p) for p in Xq]
    if len(set(idx)) != N:
        return None
    # 1D weights from the diagonal nodes: u_i = W(i, ..., i) ** (1 / d)
    wd = {}
    for k, t in enumerate(idx):
        if len(set(t)) == 1:
            wd[t[0]] = W[k]
    if len(wd) != m:
        return None
    u = np.array([wd[i] ** (1.0 / d) for i in range(m)])
    if not np.all(u > 0):
        return None
    for k, t in enumerate(idx):
        prod = float(np.prod([u[i] for i in t]))
        if abs(W[k] - prod) > REL_TOL * prod:
            return None
    Sf = [[float(x)] for x in S]
    uq = [Fraction(float(v)) for v in u]
    res = prove_1d("interval", n, Sf, [float(v) for v in u], [[x] for x in S], 0.0)
    if not res.get("proved"):
        res = dict(res)
        res["mode"] = "tensor%d: %s" % (d, res.get("mode"))
        return res
    out = dict(res)
    out["mode"] = "tensor%d (1D rule with %d nodes, exact product structure)" % (d, m)
    out["dist"] = float(res.get("dist", 0.0)) * d + REL_TOL
    out["seconds"] = round(time.time() - t0, 2)
    return out
