"""Find positive B4 cubature with fixed proven degree-9 S3 boundary orbit directions."""

import itertools as it
import argparse, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tesseract_search import templates, basis, expansion
from verify_4d import radial_moment
from rule_io import load_rule, write_rule

T = templates()
E = basis(9) // 2
K = E.sum(axis=1)
target = np.array([float(radial_moment(tuple(map(int, 2 * a)), False)) for a in E])


def group_trace(path):
    d = load_rule(path)
    rep = {}
    for x, w in zip(d["nodes"], d["weights"]):
        key = tuple(np.round(np.sort(np.square(x)), 12))
        if key not in rep:
            rep[key] = [[], 0.0]
        rep[key][0].append(x)
        rep[key][1] += w / (2 * np.pi**2)
    B = []
    XX = []
    for key, (nodes, m) in rep.items():
        nodes = np.array(nodes)
        B.append(
            np.prod((nodes[:, None, :] ** 2) ** E[None, :, :], axis=2).mean(axis=0)
            / target
        )
        XX.append(nodes)
    return np.array(B).T, XX, np.array([x[1] for x in rep.values()])


# Fixed direction internal small orbits. Flexible directions use radius plus
# positive coordinate-square allocation; logistic-free direct fraction in [0,1].
def prepare(shapes):
    cfg = []
    for i in shapes:
        count, k, labels, p = T[i]
        powers = (
            np.stack(
                [
                    ((p == j)[:, None, :] * E[None, :, :]).sum(axis=2)
                    for j in range(1, k + 1)
                ],
                axis=2,
            )
            if k
            else np.zeros((len(p), len(E), 0), int)
        )
        counts = np.array([labels.count(j) for j in range(1, k + 1)])
        zero = ((p == 0)[:, None, :] * E[None, :, :]).sum(axis=2) > 0
        cfg.append((count, k, labels, p, powers, counts, zero))
    return cfg


def fit(B, XX, bmass, shapes, rng, tries=3, warm=None):
    cfg = prepare(shapes)
    nb = len(XX)
    offs = np.cumsum([nb] + [1 + k for _, k, *_ in cfg])

    def jacfun(v, jac=False):
        res = B @ v[:nb] - 1.0
        J = np.zeros((len(E), len(v)))
        J[:, :nb] = B
        for off, (count, k, labels, p, powers, c, zero) in zip(offs, cfg):
            m = v[off]
            if not k:
                z = (K == 0).astype(float)
                res += m * z
                J[:, off] = z
                continue
            if k == 1:
                t = v[off + 1]
                coeff = np.where(zero, 0.0, float(c[0]) ** (-K)).mean(axis=0) / target
                z = coeff * t**K
                res += m * z
                J[:, off] = z
                J[:, off + 1] = m * coeff * K * t ** np.maximum(K - 1, 0)
                continue
            t, a = v[off + 1 : off + 3]
            q = np.array([a / c[0], (1 - a) / c[1]])
            val = np.prod(q[None, None, :] ** powers, axis=2)
            coeff = np.where(zero, 0.0, val).mean(axis=0) / target
            z = coeff * t**K
            res += m * z
            J[:, off] = z
            J[:, off + 1] = m * coeff * K * t ** np.maximum(K - 1, 0)
            da = (
                np.where(
                    zero, 0.0, val * (powers[:, :, 0] / a - powers[:, :, 1] / (1 - a))
                ).mean(axis=0)
                / target
            )
            J[:, off + 2] = m * t**K * da
        return J if jac else res

    lo = [1e-8] * nb
    hi = [1.0] * nb
    for _, k, *_ in cfg:
        lo += [1e-8] + [1e-6] * k
        hi += [1.0] + [0.999999] * k
    best = 1e9
    for _ in range(tries):
        v = list(bmass * 0.12)
        for _, k, *_ in cfg:
            v += [0.88 / len(cfg)] + list(rng.uniform(0.08, 0.85, k))
        if warm is not None and _ == 0:
            v = warm
        sol = least_squares(
            jacfun,
            v,
            jac=lambda v: jacfun(v, True),
            bounds=(lo, hi),
            gtol=1e-12,
            ftol=1e-11,
            xtol=1e-11,
            max_nfev=300,
        )
        v = sol.x
        for polish in range(10):
            res = jacfun(v)
            if np.max(abs(res)) < 1e-14:
                break
            dx = np.linalg.lstsq(jacfun(v, True), -res, rcond=1e-13)[0]
            cand = v + dx
            if (
                np.any(cand <= lo)
                or np.any(cand >= hi)
                or np.max(abs(jacfun(cand))) >= np.max(abs(res))
            ):
                break
            v = cand
        sol.x = v
        sol.fun = jacfun(v)
        err = np.max(abs(sol.fun))
        best = min(best, err)
        if err < 1e-11:
            X = list(XX)
            W = [
                np.full(len(x), v)
                for x, v in zip(XX, sol.x[:nb] / np.array([len(x) for x in XX]))
            ]
            for off, i, (_, k, labels, p, _, c, _) in zip(offs, shapes, cfg):
                m = sol.x[off]
                t = sol.x[off + 1] if k else 0
                q = (
                    [t / c[0]]
                    if k == 1
                    else (
                        [t * sol.x[off + 2] / c[0], t * (1 - sol.x[off + 2]) / c[1]]
                        if k
                        else []
                    )
                )
                y, w = expansion([T[i]], np.array([m, *np.sqrt(q)]))
                X.append(y)
                W.append(w / 16)
            X = np.vstack(X)
            W = np.concatenate(W) * np.pi**2 / 2
            if (
                min(pdist(X)) > 1e-6
                and min(W) > 1e-8
                and np.max(np.sum(X**2, axis=1)) < 1 + 1e-12
            ):
                return (X, W, err), best
    return None, best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=128)
    ap.add_argument("--max-nodes", type=int, default=240)
    ap.add_argument("--seconds", type=int, default=150)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layouts", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    stop = time.monotonic() + a.seconds
    B, XX, bmass = group_trace(a.trace)
    nb = len(XX)
    bound = sum(map(len, XX))
    configs = []
    for L in range(1, 7):
        for shapes in it.combinations_with_replacement(range(11), L):
            if shapes.count(0) > 1:
                continue
            count = sum(T[i][0] for i in shapes) + bound
            q = sum(T[i][1] + 1 for i in shapes) + nb
            if count > a.max_nodes or q < len(E) - 1:
                continue
            configs.append((count, -q, shapes))
    configs.sort()
    if a.layouts:
        configs = [
            (sum(T[i][0] for i in shapes) + bound, 0, shapes)
            for shapes in [tuple(map(int, l.split(","))) for l in a.layouts.split(";")]
        ]
    best = (1e9, None)
    count_min = a.max_nodes + 1
    print("configs", len(configs), "boundary", bound, flush=True)
    for count, _, shapes in configs:
        if time.monotonic() > stop or count >= count_min:
            break
        candidate, res = fit(B, XX, bmass, shapes, rng, tries=30 if a.layouts else 3)
        if res < best[0]:
            best = (res, (count, shapes))
            print("best", best, flush=True)
        if candidate:
            X, W, res = candidate
            n = len(X)
            key = f"CA-B4-09-{n}-PI-SBP"
            script = "code/hyperball_bc_search.py"
            rule = dict(
                id=key,
                domain="hyperball",
                family="boundary_collocated",
                degree=9,
                dimension=4,
                points=n,
                quality="PI",
                status="proposed",
                origin="found",
                symmetry="full",
                nodes=X.tolist(),
                weights=W.tolist(),
                method="Use B4 orbit directions of an independent positive degree-nine hypersphere rule as fixed boundary nodes and fit positive independent volume masses and interior B4 orbit shells to exact radial moments. Boundary directions from "
                + a.trace.stem
                + ": "
                + load_rule(a.trace).get("method", ""),
                reproduce=dict(
                    script=script,
                    seed=a.seed,
                    command=f"python {script} --trace {a.trace} --seed {a.seed} --max-nodes {a.max_nodes} --seconds {a.seconds}"
                    + (f' --layouts "{a.layouts}"' if a.layouts else "")
                    + " --out results",
                ),
            )
            a.out.mkdir(exist_ok=True, parents=True)
            write_rule(a.out / (key + ".json"), rule)
            print("FOUND", n, shapes, res, flush=True)
            count_min = n


if __name__ == "__main__":
    main()
