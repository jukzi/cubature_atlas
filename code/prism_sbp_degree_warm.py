"""Elevate an existing positive prism rule by replacing its facet traces and adding interior product orbits."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import prism_sbp_collocated as p
import prism_sbp_resume as r
import prism_sbp_warm as w


def chart(v):
    return np.r_[
        np.arccos(np.clip(2 * np.sort(np.r_[v[:2], 1 - v[:2].sum()]) - 1, -1, 1)),
        np.arccos(abs(v[2])),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--degree", type=int, required=True)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    raw, oldb, ot, ox = r.unpack(a.source)
    if a.degree <= raw["degree"]:
        ap.error("degree must exceed the source degree")
    b, pt, px, face = w.start(a.degree)
    s = p.System(a.degree)
    nb = len(b)
    oldiv = ox[len(oldb) :]
    bw = px[:nb] * (ox[: len(oldb)].sum() / px[:nb].sum())
    initial = np.r_[bw, oldiv]
    vv = []
    for k, sl in zip(pt, p.blocks(pt, nb)):
        vv.append(chart(p.point(k, px[sl][1:])[0]))
    ov = np.array(
        [chart(p.point(k, ox[sl][1:])[0]) for k, sl in zip(ot, p.blocks(ot, len(oldb)))]
    )
    dist = np.min(np.linalg.norm(np.array(vv)[:, None] - ov[None, :], axis=2), axis=1)
    sel = []
    out = a.out
    deadline = time.monotonic() + a.seconds
    for _ in range(30):
        if time.monotonic() >= deadline:
            break
        types = ot + [pt[i] for i in sel]
        x = np.r_[initial, *[px[p.blocks(pt, nb)[i]] for i in sel]]
        count = sum(len(p.images(v)) for v in b) + sum(p.size(k) for k in types)
        if len(x) >= len(s.t):
            hit, err = r.try_fit(
                s, b, types, x, min(deadline, time.monotonic() + 7), 1e-5, 200
            )
            print("try", count, err, flush=True)
            if hit is not None:
                types, b, x, X = hit
                cmd = (
                    raw["reproduce"]["command"]
                    + " && "
                    + f"python code/prism_sbp_degree_warm.py --source results/{a.source.name} --degree {a.degree} --seconds {a.seconds} --out results"
                )
                p.save(a.degree, out, X, face, types, 0, cmd)
                dst = out / f"CA-W3-{a.degree:02d}-{len(X)}-PI-SBP.json"
                rule = json.loads(dst.read_text())
                rule["method"] = (
                    "D3h degree elevation by replacing boundary traces and adding interior product orbits, independently verified facet quadrature; "
                    + raw["method"]
                )
                rule["reproduce"]["script"] = "code/prism_sbp_degree_warm.py"
                rule["author"] = "Cubature Atlas numerical search"
                rule["status"] = "proposed"
                dst.write_text(json.dumps(rule, indent=1) + "\n")
                print("FOUND", len(X), flush=True)
                break
        if len(sel) == len(pt):
            break
        i = int(np.argmax(dist))
        sel.append(i)
        dist = np.minimum(dist, np.linalg.norm(np.array(vv) - vv[i], axis=1))
        dist[sel] = -1


if __name__ == "__main__":
    main()
