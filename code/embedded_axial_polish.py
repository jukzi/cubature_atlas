"""High precision joint Cartesian Newton polishing of an axial embedded pair."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from flint import arb, arb_mat, ctx
from scipy.linalg import qr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verify_embedding import indices, moment
from rule_io import unpack_rule, dumps_rule


def polish(d):
    domain = d["domain"]
    n = d["degree"]
    ctx.prec = 220
    nodes = d["nodes"]
    N = len(nodes)
    emb = d["embedding"]
    ix = [x[0] for x in emb["weights"]]
    w = [x[1] for x in emb["weights"]]
    for node in emb.get("extra_nodes", []):
        ix.append(len(nodes))
        w.append(node[-1])
        nodes = nodes + [node]
    P = len(nodes)
    K = len(w)
    wb = 3 * P
    lowb = wb + N
    E = [(side, e) for side, deg in ((0, n), (1, n - 2)) for e in indices(domain, deg)]
    v = (
        [arb(float(x)) for p in nodes for x in p[:3]]
        + [arb(float(x[3])) for x in nodes[:N]]
        + [arb(float(x)) for x in w]
    )
    targets = []
    for _, e in E:
        m, k = moment(domain, e)
        targets.append(arb(m.numerator) / m.denominator * arb.pi() ** k)

    def evaluate():
        f = []
        J = []
        for (side, e), t in zip(E, targets):
            val = -t
            row = [arb(0)] * len(v)
            ids = ix if side else list(range(N))
            offset = lowb if side else wb
            for j, i in enumerate(ids):
                x = v[3 * i : 3 * i + 3]
                wt = v[offset + j]
                m = mathprod([x[k] ** e[k] for k in range(3)])
                val += wt * m
                row[offset + j] = m
                for k in range(3):
                    if e[k]:
                        row[3 * i + k] = (
                            wt
                            * e[k]
                            * mathprod([x[l] ** (e[l] - (l == k)) for l in range(3)])
                        )
            f.append(val)
            J.append(row)
        return f, J

    for it in range(4):
        f, J = evaluate()
        if it == 0:
            a = np.array([[float(x.mid()) for x in row] for row in J])
            scale = np.max(abs(a), axis=0)
            scale[scale == 0] = 1
            _, _, piv = qr(a / scale, pivoting=True)
            free = sorted(map(int, piv[: len(E)]))
            print("condition", np.linalg.cond(a[:, free] / scale[free]), flush=True)
        delta = arb_mat([[row[j].mid() for j in free] for row in J]).solve(
            arb_mat(len(E), 1, f), algorithm="approx"
        )
        for i, j in enumerate(free):
            v[j] = (v[j] - delta[i, 0]).mid()
    d["nodes"] = [
        [float(v[3 * i + j]) for j in range(3)] + [float(v[wb + i])] for i in range(N)
    ]
    emb["weights"] = [[i, float(v[lowb + j])] for j, i in enumerate(ix) if i < N]
    if P > N:
        emb["extra_nodes"] = [
            [float(v[3 * i + j]) for j in range(3)] + [float(v[lowb + k])]
            for k, i in enumerate(ix)
            if i >= N
        ]
    return d


def mathprod(a):
    r = arb(1)
    for x in a:
        r *= x
    return r


def snap_central(d):
    """Average only nearly antipodal complete pairs, preserving low support."""
    from scipy.spatial.distance import cdist

    a = np.array(d["nodes"])
    low = dict(d["embedding"]["weights"])
    if d["embedding"].get("extra_nodes"):
        raise ValueError("central snap needs full embedding")
    D = cdist(a[:, :3], -a[:, :3])
    ii = D.argmin(1)
    if np.max(D.min(1)) > 1e-8:
        raise ValueError("not nearly central")
    for i, j in enumerate(ii):
        if ii[j] != i or ((i in low) != (j in low)):
            raise ValueError("nonpaired support")
        if i <= j:
            x = (a[i, :3] - a[j, :3]) / 2
            w = (a[i, 3] + a[j, 3]) / 2
            a[i] = [*x, w]
            a[j] = [*(-x), w]
            if i == j:
                a[i, :3] = 0
            if i in low:
                low[i] = low[j] = (low[i] + low[j]) / 2
    d["nodes"] = a.tolist()
    d["embedding"]["weights"] = [[i, w] for i, w in sorted(low.items())]
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rule")
    p.add_argument("--out", required=True)
    p.add_argument("--central", action="store_true")
    a = p.parse_args()
    d = json.loads(Path(a.rule).read_text())
    d = snap_central(d) if a.central else polish(d)
    d["method"] = (
        "Snap approximate central-inversion symmetry by antipodal pair averaging. "
        if a.central
        else "Joint Cartesian high precision Newton correction, QR-selected coordinates. "
    ) + d["method"]
    d["reproduce"]["command"] += (
        " && python code/embedded_axial_polish.py "
        + a.rule
        + " --out "
        + a.out
        + (" --central" if a.central else "")
    )
    Path(a.out).write_text(dumps_rule(unpack_rule(d)))
