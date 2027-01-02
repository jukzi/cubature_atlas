"""Reduce embedded lower support at fixed high point count."""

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
    p.add_argument("rule")
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    d = load_rule(a.rule)
    domain = d["domain"]
    q = d["degree"]
    vol = atlas.VOL[domain]
    deadline = time.monotonic() + a.seconds
    a.out.mkdir(exist_ok=True, parents=True)
    x = np.array(d["nodes"])
    w = np.array(d["weights"])
    ix = [r[0] for r in d["embedding"]["weights"]]
    order = ix + [i for i in range(len(x)) if i not in ix]
    l = np.array([r[1] for r in d["embedding"]["weights"]])
    best = emb.pair_result(x[order], w[order], l, len(ix))
    while time.monotonic() < deadline:
        changed = False
        for start in emb.elimination_starts(best):
            X, wh, wl, s = emb.pair_parts(start)
            if (
                len(wh) != len(w)
                or len(X) != len(w)
                or len(wl) >= len(emb.pair_parts(best)[2])
            ):
                continue
            res = emb.PairSystem(
                domain, q, len(wh), len(wl), min(deadline, time.monotonic() + 4)
            ).solve(emb.chart(domain, X), wh / vol, wl / vol, max_evaluations=500)
            if res:
                best = res
                rec = emb.candidate_record(
                    domain,
                    q,
                    res,
                    (a.rule, d),
                    "python code/embedded_lower_prune.py " + shlex.join(sys.argv[1:]),
                    0,
                )
                rec["reproduce"]["script"] = "code/embedded_lower_prune.py"
                write_rule(a.out / (rec["id"] + ".json"), rec)
                print("accepted", emb.pair_cost(res), flush=True)
                changed = True
                break
        if not changed:
            break


if __name__ == "__main__":
    main()
