"""Resume compact prism collocation from an existing D3h rule, with longer near-hit fits."""

import argparse, time, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import prism_sbp_collocated as p
from rule_io import load_rule


def unpack(source):
    raw = load_rule(source)
    X = np.c_[raw["nodes"], raw["weights"]]
    orbits = {}
    for v in X:
        key = p.orbit_key(v[:3])
        orbits.setdefault(key, [v[:3], 0.0])
        orbits[key][1] += v[3]
    b, bw, t, iv = [], [], [], []
    for v, w in orbits.values():
        l = np.sort(np.r_[v[:2], 1 - v[:2].sum()])
        h = abs(v[2])
        if min(l) < 1e-12 or abs(h - 1) < 1e-12:
            b.append(v)
            bw.append(w)
            continue
        zed = "0" if h < 1e-8 else "z"
        if max(l) - min(l) < 1e-8:
            tri = "c"
            q = []
        elif min(np.diff(l)) < 1e-8:
            if l[2] - l[1] < l[1] - l[0]:
                l = l[[1, 2, 0]]
            tri = "m"
            q = [np.log(l[0] / l[2])]
        else:
            tri = "g"
            q = list(np.log(l[:2] / l[2]))
        if zed == "z":
            q.append(np.arcsin(h))
        t.append((tri, zed))
        iv.extend([w, *q])
    return raw, b, t, np.r_[bw, iv]


def try_fit(s, b, t, x, deadline, floor, max_nfev):
    bv = s.values(np.array(b))[0]
    widx = np.r_[np.arange(len(b)), [sl.start for sl in p.blocks(t, len(b))]].astype(
        int
    )
    lo = np.full(len(x), -np.inf)
    hi = np.full(len(x), np.inf)
    lo[widx] = floor
    x = x.copy()
    x[widx] = np.maximum(x[widx], 1.00001 * floor)

    def f(z):
        if time.monotonic() > deadline:
            raise TimeoutError
        return p.residual(s, t, bv, z)[0]

    try:
        g = least_squares(
            f,
            x,
            jac=lambda z: p.residual(s, t, bv, z)[1],
            bounds=(lo, hi),
            ftol=1e-14,
            gtol=1e-14,
            xtol=1e-14,
            max_nfev=max_nfev,
        )
    except TimeoutError:
        return None, 1e3
    err = np.max(abs(g.fun))
    X = p.expand(s, t, b, g.x) if err < 1e-12 else None
    if X is None or not p.collocated(X, s.n):
        return None, err
    return (t, b, g.x, X), err


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source", type=Path, required=True)
    a.add_argument("--seconds", type=int, default=80)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--floor", type=float, default=1e-5)
    a.add_argument("--first-only", action="store_true")
    a.add_argument("--fit-seconds", type=float, default=15)
    a.add_argument("--max-nfev", type=int, default=300)
    q = a.parse_args()
    raw, b, t, x = unpack(q.source)
    s = p.System(raw["degree"])
    deadline = time.monotonic() + q.seconds
    X = p.expand(s, t, b, x)
    if X is None:
        raise ValueError("recovered orbits invalid")
    print("start", len(X), flush=True)
    while time.monotonic() < deadline:
        cand = [
            (t, b[:i] + b[i + 1 :], np.delete(x, i))
            for i in sorted(range(len(b)), key=lambda i: x[i])
        ]
        cand += [(tt, b, xx) for tt, xx in p.moves(t, x, len(b))]
        changed = False
        for tt, bb, xx in cand:
            if time.monotonic() >= deadline:
                break
            rows = np.array([[*v, 1.0] for u in bb for v in p.images(u)])
            if not p.collocated(rows, s.n):
                continue
            hit, err = try_fit(
                s,
                bb,
                tt,
                xx,
                min(deadline, time.monotonic() + q.fit_seconds),
                q.floor,
                q.max_nfev,
            )
            print(
                "try",
                sum(len(p.images(v)) for v in bb) + sum(p.size(k) for k in tt),
                err,
                flush=True,
            )
            if hit:
                t, b, x, X = hit
                cmd = (
                    raw["reproduce"]["command"]
                    + " && "
                    + f"python code/prism_sbp_resume.py --source results/{q.source.name} --seconds {q.seconds} --floor {q.floor} --fit-seconds {q.fit_seconds} --max-nfev {q.max_nfev} --out results"
                )
                p.save(s.n, q.out, X, "stored boundary-collocated rule", t, 0, cmd)
                dest = q.out / f"CA-W3-{s.n:02d}-{len(X)}-PI-SBP.json"
                r = json.loads(dest.read_text())
                r["method"] = (
                    "D3h boundary-collocated orbit reduction from saved positive rule; longer trust-region fit. "
                    + raw["method"]
                )
                r["reproduce"]["script"] = "code/prism_sbp_resume.py"
                r["author"] = "Cubature Atlas numerical search"
                r["status"] = "proposed"
                dest.write_text(json.dumps(r, indent=1) + "\n")
                print("FOUND", len(X), flush=True)
                changed = True
                break
            if q.first_only and not hit:
                break
        if not changed:
            break


if __name__ == "__main__":
    main()
