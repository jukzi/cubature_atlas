#!/usr/bin/env python3
"""Iterative C4 orbit removal on the square using Jacobian nullspace ordering and weight continuation.

Given a C4-symmetric odd-degree PI cubature rule on [-1, 1]^2 with more
unknowns than C4-invariant moment equations, ranks all orbits (and the centre
node, if present) by the minimum-norm Jacobian nullspace step that drives the
orbit weight to zero while respecting domain and positivity bounds. Then
continues the top-ranked orbit's weight smoothly to zero along the exact
moment manifold, drops the orbit, polishes with Levenberg-Marquardt
(square_cheb_c4.solve_c4_lm), and repeats.
"""
import argparse
import json
from rule_io import unpack_rule, dumps_rule
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import LinAlgError
from scipy.linalg import cho_factor
from scipy.linalg import cho_solve
from scipy.linalg import qr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import square_cheb_c4 as sq


def extract_c4(rule):
    """Extract first-quadrant orbit representatives and optional centre node."""
    points = np.asarray(rule["nodes"], dtype=float)
    weights = np.asarray(rule["weights"], dtype=float)
    origin = np.max(np.abs(points), axis=1) < 1e-12
    centre = bool(origin.any())
    wc = float(weights[origin].sum()) if centre else 0.0
    quadrant = (points[:, 0] > 1e-12) & (points[:, 1] >= -1e-12)
    pts = points[quadrant]
    wts = weights[quadrant]
    if 4 * len(pts) + int(centre) != rule["points"]:
        raise ValueError(
            f"Not a clean C4 rule: 4*{len(pts)}+{int(centre)} != {rule['points']}"
        )
    return pts[:, 0].copy(), pts[:, 1].copy(), wts.copy(), centre, wc


def eval_res_jac(basis, x, y, w, centre, wc):
    """Evaluate C4-invariant moment residual and Jacobian."""
    k = len(x)
    V, Vx, Vy = basis.eval_and_grad(x, y)
    r = 4.0 * (V @ w) - basis.rhs
    if centre:
        v0 = basis.eval_values(np.array([0.0]), np.array([0.0]))[:, 0]
        r = r + wc * v0
    p = 3 * k + (1 if centre else 0)
    J = np.empty((basis.M, p))
    J[:, 0:k] = 4.0 * Vx * w[None, :]
    J[:, k:2 * k] = 4.0 * Vy * w[None, :]
    J[:, 2 * k:3 * k] = 4.0 * V
    if centre:
        J[:, 3 * k] = v0
    return r, J


def rank_orbits(basis, x, y, w, centre, wc, min_margin=1e-4):
    """Rank removable orbits by linearized nullspace elimination cost."""
    k = len(x)
    _, J = eval_res_jac(basis, x, y, w, centre, wc)
    p = J.shape[1]
    if p <= basis.M:
        return []
    sx = np.maximum(1.0 - np.abs(x), 0.02)
    sy = np.maximum(1.0 - np.abs(y), 0.02)
    scale = np.r_[sx, sy, np.maximum(w, 1e-12)]
    if centre:
        scale = np.r_[scale, max(wc, 1e-12)]
    Js = J * scale[None, :]
    Q, R, _ = qr(Js.T, mode="full", pivoting=True)
    diag = np.abs(np.diag(R))
    rank = int(np.count_nonzero(diag > diag[0] * 1e-10))
    null = Q[:, rank:]
    if null.shape[1] == 0:
        return []

    state = np.r_[x, y, w, wc] if centre else np.r_[x, y, w]
    max_c = 1.0 - min_margin
    candidates = []
    indices = []
    if 3 * (k - 1) + int(centre) >= basis.M:
        indices.extend(range(k))
    if centre and 3 * k >= basis.M:
        indices.append(-1)
    for idx in indices:
        wpos = (3 * k) if idx == -1 else (2 * k + idx)
        axis = null[wpos]
        freedom = float(axis @ axis)
        if freedom <= 1e-14:
            continue
        move_s = -(null @ axis) / freedom
        trial = state + move_s * scale
        viol = np.zeros(p)
        tx = trial[:k]
        ty = trial[k:2 * k]
        tw = trial[2 * k:3 * k]
        viol[:k] = np.maximum(np.abs(tx) - max_c, 0.0) / sx
        viol[k:2 * k] = np.maximum(np.abs(ty) - max_c, 0.0) / sy
        viol[2 * k:3 * k] = np.maximum(-tw, 0.0) / np.maximum(w, 1e-12)
        if idx >= 0:
            viol[idx] = 0.0
            viol[k + idx] = 0.0
            viol[2 * k + idx] = 0.0
        if centre:
            if idx != -1:
                viol[3 * k] = max(-trial[3 * k], 0.0) / max(wc, 1e-12)
            else:
                viol[3 * k] = 0.0
        gain = 1 if idx == -1 else 4
        score = (
            float(np.linalg.norm(move_s)) + 15.0 * float(np.linalg.norm(viol))
        ) / (gain ** 0.25)
        candidates.append((score, idx))
    candidates.sort(key=lambda item: item[0])
    return candidates


def continue_weight_to_zero(basis, x, y, w, centre, wc, idx, min_margin=5e-5):
    """Continue the weight of orbit idx (or -1 for centre) smoothly toward zero."""
    k = len(x)
    state = np.r_[x, y, w, wc] if centre else np.r_[x, y, w]
    wpos = (3 * k) if idx == -1 else (2 * k + idx)
    w0 = state[wpos]
    free = np.arange(len(state)) != wpos
    frac = 1.0
    stride = 0.25
    cur_margin = 1.0 - max(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    max_c = 1.0 - min(min_margin, 0.5 * cur_margin)
    while frac > 0.0 and stride >= 0.002:
        nxt = max(0.0, frac - stride)
        trial = state.copy()
        trial[wpos] = nxt * w0
        ok = False
        damp = 1e-12
        for _ in range(12):
            tx = trial[:k]
            ty = trial[k:2 * k]
            tw = trial[2 * k:3 * k]
            twc = trial[3 * k] if centre else 0.0
            r, J = eval_res_jac(basis, tx, ty, tw, centre, twc)
            err = float(np.linalg.norm(r))
            if err < 1e-12:
                ok = True
                break
            Jf = J[:, free]
            gram = Jf @ Jf.T
            stepped = False
            for _ in range(6):
                G = gram.copy()
                G.flat[::len(G) + 1] += damp
                try:
                    ds = Jf.T @ cho_solve(cho_factor(G, lower=True), -r)
                except LinAlgError:
                    damp *= 10.0
                    continue
                cand = trial.copy()
                cand[free] += ds
                cx = cand[:k]
                cy = cand[k:2 * k]
                cw = cand[2 * k:3 * k]
                cwc = cand[3 * k] if centre else 0.0
                keep_mask = np.ones(k, dtype=bool)
                if idx >= 0:
                    keep_mask[idx] = False
                inside_ok = (
                    np.max(np.abs(cx[keep_mask])) < max_c
                    and np.max(np.abs(cy[keep_mask])) < max_c
                    and np.min(cw[keep_mask]) > 0.0
                    and (not centre or idx == -1 or cwc > 0.0)
                )
                if inside_ok:
                    r2 = eval_res_jac(basis, cx, cy, cw, centre, cwc)[0]
                    if float(np.linalg.norm(r2)) < err:
                        trial = cand
                        damp = max(1e-14, damp / 5.0)
                        stepped = True
                        break
                damp *= 10.0
            if not stepped:
                break
        if ok:
            state = trial
            frac = nxt
            stride = min(0.4, stride * 1.5)
        else:
            stride *= 0.5
    return frac, state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--trials", type=int, default=6,
                    help="consider ranked candidates through this position on each step")
    ap.add_argument("--skip-first", type=int, default=0,
                    help="skip this many ranked candidates on the first step")
    ap.add_argument("--lm-iter", type=int, default=300)
    ap.add_argument("--min-margin", type=float, default=5e-5)
    ap.add_argument("--time-limit", type=float, default=500.0)
    args = ap.parse_args()
    if args.skip_first < 0:
        ap.error("--skip-first must be nonnegative")

    rule = unpack_rule(json.loads(args.source.read_text(encoding="utf-8")))
    degree = rule["degree"]
    x, y, w, centre, wc = extract_c4(rule)
    basis = sq.SquareC4Basis(degree)
    t0 = time.perf_counter()
    print(
        f"Start: deg={degree}, N={4 * len(x) + int(centre)}, "
        f"M={basis.M}, vars={3 * len(x) + int(centre)}",
        flush=True,
    )

    improved = False
    for step in range(1, args.max_steps + 1):
        if time.perf_counter() - t0 > args.time_limit:
            print("Time limit reached.", flush=True)
            break
        cands = rank_orbits(basis, x, y, w, centre, wc, args.min_margin)
        if not cands:
            print("No nullspace remaining.", flush=True)
            break
        top_str = [(idx, round(sc, 3)) for sc, idx in cands[:5]]
        print(
            f"Step {step}: N={4 * len(x) + int(centre)}, top scores={top_str}",
            flush=True,
        )
        found = False
        offset = args.skip_first if step == 1 else 0
        for t_i, (_, idx) in enumerate(cands[offset:args.trials], offset + 1):
            if time.perf_counter() - t0 > args.time_limit:
                break
            frac, st = continue_weight_to_zero(
                basis, x, y, w, centre, wc, idx, args.min_margin
            )
            k = len(x)
            if frac <= 0.25:
                tx = st[:k]
                ty = st[k:2 * k]
                tw = st[2 * k:3 * k]
                twc = st[3 * k] if centre else 0.0
                if idx == -1:
                    nx = tx
                    ny = ty
                    nw = tw
                    ncentre = False
                    nwc = 0.0
                else:
                    nx = np.delete(tx, idx)
                    ny = np.delete(ty, idx)
                    nw = np.delete(tw, idx)
                    ncentre = centre
                    nwc = twc
                _, res, _, rx, ry, rw, rwc = sq.solve_c4_lm(
                    basis, nx, ny, nw, ncentre, nwc, args.lm_iter, 80, 1e-6
                )
                nodes, wts = sq.expand_c4(rx, ry, rw, ncentre, rwc)
                margin = 1.0 - float(np.abs(nodes).max())
                if res < 1e-12 and wts.min() > 0 and margin > 0:
                    x = rx
                    y = ry
                    w = rw
                    centre = ncentre
                    wc = rwc
                    improved = True
                    found = True
                    npts = len(nodes)
                    print(
                        f"  -> SUCCESS trial {t_i} idx={idx} (cont frac={frac:.4f}, margin={margin:.2e}) "
                        f"-> N={npts}, res={res:.2e}, elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
                    out_rule = dict(rule)
                    out_rule.update(
                        id=f"CA-C2-{degree}-{npts}-PI-MPC",
                        points=npts,
                        symmetry="chiral",
                        origin="found",
                        author="Antigravity (AI-assisted)",
                        method=(
                            "Iterative C4 orbit removal by Jacobian nullspace ordering "
                            "and weight continuation, followed by C4 Levenberg-Marquardt "
                            "refinement (code/square_c4_elim.py)"
                        ),
                        status="candidate",
                        reproduce={
                            "script": "code/square_c4_elim.py",
                            "seed": 0,
                            "command": shlex.join(
                                ["python", "code/square_c4_elim.py", *sys.argv[1:]]
                            ),
                        },
                        nodes=nodes.tolist(),
                        weights=wts.tolist(),
                        residual_reported=float(
                            sq.monomial_residual(degree, nodes, wts)
                        ),
                    )
                    args.out.write_text(
                        dumps_rule(out_rule).rstrip("\n") + "\n", encoding="utf-8"
                    )
                    break
                print(
                    f"  trial {t_i} idx={idx} cont frac={frac:.4f}, polish res={res:.2e}, margin={margin:.2e}",
                    flush=True,
                )
            else:
                print(
                    f"  trial {t_i} idx={idx} cont stalled at frac={frac:.4f}",
                    flush=True,
                )
        if not found:
            print("No further removal converged.", flush=True)
            break
    if not improved:
        sys.exit(1)


if __name__ == "__main__":
    main()
