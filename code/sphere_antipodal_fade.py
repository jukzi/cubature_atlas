"""Reduce positive antipodal spherical rules by fading one pair's mass.

Use the stock, native analytic spherical harmonic system. Hold one positive
log weight fixed while continuing its mass toward zero, then remove the
pair and solve the original moment equations with no frozen variables.
The independent full spherical moment checks remain unchanged.
"""
import argparse
import math
import shlex
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

import sphere_grid_search as sg
from rule_io import load_rule, write_rule

FAMILY = "minimal_pointcount_for_degree_n_PI"


def solve_fixed(system, v, j, wlog, deadline, evals=40):
    """Same column-scaled, dual damped Newton as System.solve; freeze one column."""
    v = v.copy()
    v[j] = wlog
    keep = np.delete(np.arange(len(v)), j)
    f = system.residual(v)
    cost = f @ f
    lam = 1e-3
    for _ in range(evals):
        if np.max(abs(f)) <= 2e-13 or time.monotonic() > deadline:
            break
        f, J = system.residual(v, True)
        J = J[:, keep]
        sc = 1 / np.maximum(np.linalg.norm(J, axis=0), .02)
        A = J * sc
        H = A @ A.T
        diag = np.trace(H) / len(H)
        ok = False
        for _ in range(10):
            if time.monotonic() > deadline:
                break
            try:
                q = -sc * (A.T @ cho_solve(
                    cho_factor(H + lam * diag * np.eye(len(H)), lower=True), f))
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            v1 = v.copy()
            v1[keep] += q
            w, t, p = system.unpack(v1)
            if (not np.all(np.isfinite(w)) or np.min(w) <= 1e-16
                    or np.max(t) >= math.pi-1e-9 or np.min(t) <= 1e-9):
                lam *= 5
                continue
            f1 = system.residual(v1)
            c = f1 @ f1
            if np.isfinite(c) and c < cost:
                v, f, cost = v1, f1, c
                lam = max(lam / 4, 1e-13)
                ok = True
                break
            lam *= 5
        if not ok:
            break
    return v if np.max(abs(f)) <= 2e-13 else None


def delete_pair(system, v, j, deadline):
    w, t, p = system.unpack(v)
    w, t, p = np.delete(w, j), np.delete(t, j), np.delete(p, j)
    return system.solve(np.r_[np.log(w*sg.V/(2*w.sum())), t, p], deadline,
                        maxeval=150)


def fade_pair(system, v, j, deadline):
    w0 = v[j]
    fraction = 0.
    step = .25
    while fraction < .99999 and time.monotonic() < deadline:
        q = min(.99999, fraction + step)
        z = solve_fixed(system, v, j, w0 + math.log1p(-q), deadline)
        if z is None:
            step /= 2
            if step < .03:
                break
        else:
            v, fraction = z, q
            step = min(.4, step * 1.35)
    if fraction < .9:
        return None
    return delete_pair(system, v, j, deadline)


def candidate_order(system, v):
    w, t, p = system.unpack(v)
    P = np.c_[np.sin(t)*np.cos(p), np.sin(t)*np.sin(p), np.cos(t)]
    similarity = np.abs(P @ P.T)
    np.fill_diagonal(similarity, -1.)
    score = 1 - np.max(similarity, axis=1)
    return list(dict.fromkeys(list(np.argsort(w)[:12])
                             + list(np.argsort(score)[:12])
                             + list(np.argsort(w*score)[:12])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--from-rule", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=90.)
    ap.add_argument("--pair-seconds", type=float, default=16.)
    ap.add_argument("--max-removals", type=int, default=0,
                    help="stop after this many successful removals (0: no cap)")
    args = ap.parse_args(argv)
    if args.degree < 1 or args.seconds <= 0 or args.pair_seconds <= 0 or args.max_removals < 0:
        ap.error("positive degree and budgets, nonnegative removal cap required")
    source = load_rule(args.from_rule)
    if source["domain"] != "sphere" or source["quality"] != "PI" or source["degree"] < args.degree:
        ap.error("expected a sufficiently high-degree PI spherical warm rule")
    X, W = np.asarray(source["nodes"], float), np.asarray(source["weights"], float)
    if not sg.valid(args.degree, X, W, False):
        ap.error("warm rule fails independent moment validation")
    X, W = sg.representatives(X, W, True)
    system = sg.System(args.degree, True, False)
    v = system.pack(X, W)
    end = time.monotonic() + args.seconds
    args.out.mkdir(parents=True, exist_ok=True)
    source_label = sg.source_label(args.from_rule)
    previous_command = source.get("reproduce", {}).get("command")
    # Previous numeric searches write their candidates to the recorded DIR
    # placeholder. Keep a chained replay portable if that intermediate file
    # is in an external work directory rather than the repository rules tree.
    if previous_command and "--out DIR" in previous_command and not source_label.startswith("rules/"):
        source_label = "DIR/" + args.from_rule.name
    replay = shlex.join([
        "python", "code/sphere_antipodal_fade.py", "--degree", str(args.degree),
        "--from-rule", source_label, "--out", "DIR", "--seconds", str(args.seconds),
        "--pair-seconds", str(args.pair_seconds), "--max-removals", str(args.max_removals)])
    if previous_command:
        replay = previous_command + " && " + replay
    trials = removals = 0
    history = []
    while time.monotonic() < end and (not args.max_removals or removals < args.max_removals):
        w, _, _ = system.unpack(v)
        if 3 * (len(w) - 1) < system.K:
            break
        accepted = False
        for j in candidate_order(system, v):
            if time.monotonic() >= end:
                break
            print(args.degree, "fade try", trials, "pair", j, "N", 2*len(w), flush=True)
            trials += 1
            z = fade_pair(system, v, j, min(end, time.monotonic() + args.pair_seconds))
            if z is None:
                continue
            X, W = system.nodes(z)
            if not sg.valid(args.degree, X, W, False):
                continue
            rid = f"CA-S2-{args.degree:02d}-{len(W)}-PI-MPC"
            history.append(f"{2*len(w)}→{len(W)} (pair {j})")
            method = ("Warm start from " + source_label + "; gradual positive mass "
                      "continuation of one antipodal pair toward zero, actual deleted "
                      "pair and Newton reoptimization with positive log masses; "
                      "native analytic harmonic derivatives and independent full validation. "
                      "Reductions: " + "; ".join(history))
            rule = dict(id=rid, domain="sphere", family=FAMILY, dimension=3,
                        degree=args.degree, points=len(W), quality="PI", symmetry="central",
                        origin="found", status="proposed", author="Cubature Atlas numerical search",
                        method=method, reproduce=dict(script="code/sphere_antipodal_fade.py",
                            seed=source.get("reproduce", {}).get("seed"), command=replay),
                        nodes=X.tolist(), weights=W.tolist())
            if source.get("source"):
                rule["source"] = source["source"]
            write_rule(args.out/(rid+".json"), rule)
            print("Accepted", rid, flush=True)
            v, accepted = z, True
            removals += 1
            break
        if not accepted:
            break
    print("trials", trials, "successful pair removals", removals, flush=True)


if __name__ == "__main__":
    main()
