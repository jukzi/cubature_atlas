"""Search explicitly selected embedded high/low count layouts."""

import argparse
import shlex
import sys
import time
from pathlib import Path
import numpy as np
import embedded_search as emb
from rule_io import load_rule, write_rule
import build_atlas as atlas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--upper")
    p.add_argument("--lower")
    p.add_argument("--high", nargs="+", type=int, required=True)
    p.add_argument("--low", nargs="+", type=int, required=True)
    p.add_argument("--seconds", type=int, default=80)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    deadline = time.monotonic() + a.seconds
    vol = atlas.VOL[a.domain]
    a.out.mkdir(parents=True, exist_ok=True)

    def source(path):
        if not path:
            return None
        d = load_rule(path)
        return path, d, np.array(d["nodes"]), np.array(d["weights"]) / vol

    up, down = source(a.upper), source(a.lower)
    best = None

    def save(result):
        nonlocal best
        if best is not None and emb.pair_cost(result) >= emb.pair_cost(best):
            return False
        best = result
        r = emb.candidate_record(
            a.domain,
            a.degree,
            result,
            up[:2] if up else None,
            "python code/embedded_axial_layouts.py " + shlex.join(sys.argv[1:]),
            a.seed,
        )
        r["reproduce"]["script"] = "code/embedded_axial_layouts.py"
        write_rule(a.out / (r["id"] + ".json"), r)
        print(
            "accepted",
            r["id"],
            r["embedding"]["points"],
            emb.pair_cost(result),
            flush=True,
        )
        return True

    for n in a.high:
        for k in a.low:
            if k >= n:
                continue
            for t in range(4):
                if time.monotonic() > deadline:
                    break
                if best is not None and (n, k) >= emb.pair_cost(best):
                    break
                pn, wh, wl = emb.warm_pair(
                    a.domain,
                    n,
                    k,
                    k,
                    rng,
                    up if t < 2 else None,
                    down if t != 3 else None,
                )
                if t == 1:
                    pn = np.clip(
                        pn + rng.normal(0, 0.01, pn.shape), emb.EPS, 1 - emb.EPS
                    )
                result = emb.PairSystem(
                    a.domain, a.degree, n, k, min(deadline, time.monotonic() + 10)
                ).solve(pn, wh, wl, max_evaluations=500)
                if result and save(result):
                    break
    if best is not None:
        for trial in emb.elimination_starts(best):
            if time.monotonic() > deadline:
                break
            x, wh, wl, s = emb.pair_parts(trial)
            result = emb.PairSystem(
                a.domain,
                a.degree,
                len(wh),
                len(wl),
                min(deadline, time.monotonic() + 5),
                extra=len(wl) - s,
            ).solve(emb.chart(a.domain, x), wh / vol, wl / vol, max_evaluations=250)
            if result and save(result):
                break


if __name__ == "__main__":
    main()
