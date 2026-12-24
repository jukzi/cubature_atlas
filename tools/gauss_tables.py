"""The stored one-dimensional Gauss-Legendre and Gauss-Jacobi tables and the product rules made from them.

reference_data/gauss_tables.json holds, for the weights (1 - t)^a, a = 0, 1, 2, on [-1, 1], the nodes and weights of the
m-point Gauss-Jacobi rule for m = 1 ... MAX_M (computed once by code/gauss_rules.py in ball arithmetic and rounded to double
precision; proof in reference_data/gauss_tables.proof, tools/verify_gauss_tables.py).  Every Gauss rule of the atlas on the
six domains is a product of these tables: product_rule(domain, m) only multiplies and maps the stored numbers, it never
computes a node or a weight.  The files of the square, the triangle and the interval are stored in rules/gauss_legendre/,
the three-dimensional products (cube, tetrahedron, pyramid, up to 132651 nodes) are made from the tables on demand.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(ROOT, "reference_data", "gauss_tables.json")
PROOF = os.path.join(ROOT, "reference_data", "gauss_tables.proof")
SYM = {"interval": "C1", "triangle": "T2", "square": "C2", "tetra": "T3", "cube": "C3", "pyramid": "P3"}
DIM = {"interval": 1, "triangle": 2, "square": 2, "tetra": 3, "cube": 3, "pyramid": 3}
MAX_M = 101
_cache = {}


def load_tables(path=TABLES):
    """{a: {m: (nodes, weights)}} with float lists, a in 0, 1, 2."""
    if path not in _cache:
        with open(path, encoding="utf8") as fh:
            raw = json.load(fh)
        _cache[path] = {int(a): {int(m): (v[0], v[1]) for m, v in t.items()} for a, t in raw["tables"].items()}
    return _cache[path]


def product_rule(domain, m, tables=None):
    """Nodes (list of lists) and weights of the m-point product rule of the domain, exact for the degree 2m - 1."""
    T = tables if tables is not None else load_tables()
    L, J1, J2 = T[0][m], T[1][m], T[2][m]
    P = []
    W = []
    r = range(m)
    if domain == "interval":
        for i in r:
            P.append([L[0][i]])
            W.append(L[1][i])
    elif domain == "square":
        for i in r:
            for j in r:
                P.append([L[0][i], L[0][j]])
                W.append(L[1][i] * L[1][j])
    elif domain == "cube":
        for i in r:
            for j in r:
                for k in r:
                    P.append([L[0][i], L[0][j], L[0][k]])
                    W.append(L[1][i] * L[1][j] * L[1][k])
    elif domain == "triangle":
        u = [(v + 1) / 2 for v in L[0]]
        wu = [v / 2 for v in L[1]]
        v1 = [(v + 1) / 2 for v in J1[0]]
        w1 = [v / 4 for v in J1[1]]
        for i in r:
            for j in r:
                P.append([u[i] * (1 - v1[j]), v1[j]])
                W.append(wu[i] * w1[j])
    elif domain == "tetra":
        u = [(v + 1) / 2 for v in L[0]]
        wu = [v / 2 for v in L[1]]
        v1 = [(v + 1) / 2 for v in J1[0]]
        w1 = [v / 4 for v in J1[1]]
        z2 = [(v + 1) / 2 for v in J2[0]]
        w2 = [v / 8 for v in J2[1]]
        for i in r:
            for j in r:
                for k in r:
                    P.append([u[i] * (1 - v1[j]) * (1 - z2[k]), v1[j] * (1 - z2[k]), z2[k]])
                    W.append(wu[i] * w1[j] * w2[k])
    elif domain == "pyramid":
        for k in r:
            z = (1 + J2[0][k]) / 2
            h = 1 - z
            for i in r:
                for j in r:
                    P.append([h * L[0][i], h * L[0][j], z])
                    W.append(L[1][i] * L[1][j] * J2[1][k] / 8)
    else:
        raise ValueError(domain)
    return P, W
