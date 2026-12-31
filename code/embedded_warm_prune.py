"""Refit a fully shared positive pair after deleting the weakest high-only point."""
import argparse
from pathlib import Path
import shlex
import time

import numpy as np
from scipy.spatial.distance import cdist

import embedded_search as es
from rule_io import load_rule, write_rule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--tries", type=int, default=8)
    parser.add_argument("--seed", type=int, default=482)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    source = load_rule(a.source)
    dom, degree = source["domain"], source["degree"]
    r = es.stored_start(dom, degree, source, 1)
    if r is None:
        raise ValueError("invalid input pair")
    x, w, v, s = es.pair_parts(r)
    if s != len(v):
        raise ValueError("fully shared pair required")
    end = time.monotonic() + a.seconds
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    command = shlex.join(["python", "code/embedded_warm_prune.py", "--source", "results/" + a.source.name,
                          "--seconds", str(a.seconds), "--tries", str(a.tries), "--seed", str(a.seed),
                          "--out", "results"])
    while time.monotonic() < end and len(w) > len(v) + 1:
        ids = np.arange(s, len(w))
        d = cdist(x[ids], x)
        d[np.arange(len(ids)), ids] = np.inf
        rank = ids[np.argsort(w[ids] * d.min(axis=1))]
        rank = np.r_[rank[:4], rng.permutation(rank[4:])]
        found = False
        for i in rank[:a.tries]:
            if time.monotonic() >= end:
                break
            xx = np.delete(x, i, axis=0)
            ww = np.delete(w, i)
            ww[np.argmin(np.linalg.norm(xx - x[i], axis=1))] += w[i]
            p = es.PairSystem(dom, degree, len(ww), len(v), min(end, time.monotonic() + 4))
            r = p.solve(es.chart(dom, xx), ww/ww.sum(), v/v.sum(), max_evaluations=350)
            if r is None:
                continue
            x, w, v, s = es.pair_parts(r)
            record = es.candidate_record(dom, degree, r, (a.source, source), command, a.seed)
            record["reproduce"]["script"] = "code/embedded_warm_prune.py"
            write_rule(a.out/(record["id"]+".json"), record)
            print("FOUND", record["id"], es.pair_cost(r), flush=True)
            found = True
            break
        if not found:
            break


if __name__ == "__main__":
    main()
