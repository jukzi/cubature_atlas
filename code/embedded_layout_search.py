"""Try specified embedded layouts and lower-support elimination at fixed upper count."""

import argparse
from pathlib import Path
import shlex
import time
import numpy as np
import embedded_search as es
from rule_io import load_rule, write_rule


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", choices=es.DOMAINS, required=True)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--high", type=int, required=True)
    p.add_argument("--low", type=int, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rules", type=Path, default=es.ROOT / "rules")
    p.add_argument(
        "--inward", type=float, default=0, help="Simplex affine interior margin"
    )
    p.add_argument("--polish-source", type=Path)
    a = p.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    end = time.monotonic() + a.seconds
    if a.inward:
        if a.domain not in es.SIMPLEX or not 0 < a.inward < 0.1:
            raise ValueError("inward is simplex-only")
        old_map, old_chart = es.map_nodes, es.chart
        scale = 1 - (es.atlas.DIM[a.domain] + 1) * a.inward
        es.map_nodes = lambda d, p: (
            scale * old_map(d, p) + a.inward if d == a.domain else old_map(d, p)
        )
        es.chart = lambda d, x: (
            old_chart(d, (x - a.inward) / scale) if d == a.domain else old_chart(d, x)
        )
    higher = list(es.candidate_sources(a.domain, a.degree, a.rules))
    lower = list(es.candidate_sources(a.domain, a.degree - 2, a.rules))
    cmd = shlex.join(
        [
            "python",
            "code/embedded_layout_search.py",
            "--domain",
            a.domain,
            "--degree",
            str(a.degree),
            "--high",
            str(a.high),
            "--low",
            *map(str, a.low),
            "--seed",
            str(a.seed),
            "--seconds",
            str(a.seconds),
            *(["--inward", str(a.inward)] if a.inward else []),
            *(
                ["--polish-source", "results/" + a.polish_source.name]
                if a.polish_source
                else []
            ),
            "--out",
            "results",
        ]
    )
    raw = load_rule(a.polish_source) if a.polish_source else None
    if raw is not None:
        # The earlier candidate may not yet be a committed Atlas rule.
        if not any(up[1]["id"] == raw["id"] for up in higher):
            higher.append(
                (
                    a.polish_source,
                    raw,
                    np.asarray(raw["nodes"]),
                    np.asarray(raw["weights"]) / es.atlas.VOL[a.domain],
                )
            )
            higher.sort(key=lambda up: (up[1]["points"], str(up[0])))
    a.out.mkdir(parents=True, exist_ok=True)
    best = None
    source = None
    for up in higher:
        if up[1]["points"] != a.high:
            continue
        result = es.stored_start(a.domain, a.degree, up[1], 1)
        if result is not None and (
            best is None or es.pair_cost(result) < es.pair_cost(best)
        ):
            best, source = result, up[:2]
    baseline = es.pair_cost(best) if best is not None else (a.high + 1, a.high)

    def fit(n, k, p, wh, wl, s, budget):
        if time.monotonic() >= end:
            return None
        try:
            return es.PairSystem(
                a.domain,
                a.degree,
                n,
                k,
                min(end, time.monotonic() + budget),
                extra=k - s,
            ).solve(p, wh, wl, max_evaluations=350)
        except (MemoryError, ValueError, np.linalg.LinAlgError) as e:
            print("layout failed", e, flush=True)
            return None

    def accept(r, src):
        nonlocal best, source
        if (
            r is None
            or es.pair_cost(r) >= baseline
            or best is not None
            and es.pair_cost(r) >= es.pair_cost(best)
        ):
            return False
        best, source = r, src
        rec = es.candidate_record(a.domain, a.degree, r, src, cmd, a.seed)
        rep = rec["reproduce"]
        rep["script"] = "code/embedded_layout_search.py"
        if raw is not None:
            previous = raw.get("reproduce", {})
            prefix = previous.get("command")
            if prefix and not rep["command"].startswith(prefix):
                rep["command"] = prefix + " && " + rep["command"]
            if previous.get("seed") is not None:
                rep["seed"] = list(
                    dict.fromkeys(
                        [
                            *np.atleast_1d(previous["seed"]).tolist(),
                            *np.atleast_1d(rep["seed"]).tolist(),
                        ]
                    )
                )
        path = a.out / (rec["id"] + ".json")
        write_rule(path, rec)
        print("FOUND", path, es.pair_cost(r), flush=True)
        return True

    if a.polish_source:
        r = es.stored_start(a.domain, a.degree, raw, 1)
        if r is not None:
            x, wh, wl, s = es.pair_parts(r)
            baseline = es.pair_cost(r)
            best = None
            z = fit(
                len(wh),
                len(wl),
                es.chart(a.domain, x),
                wh / wh.sum(),
                wl / wl.sum(),
                s,
                15,
            )
            accept(z, (a.polish_source, raw))
    for k in a.low:
        if time.monotonic() >= end:
            break
        for i in range(3):
            if time.monotonic() >= end:
                break
            up = higher[i % len(higher)] if higher else None
            dn = lower[i % len(lower)] if lower else None
            v = es.warm_pair(a.domain, a.high, k, k, rng, up, dn)
            r = fit(a.high, k, *v, k, 6)
            if accept(r, up[:2] if up else None):
                break
    while best is not None and time.monotonic() < end:
        changed = False
        x, wh, wl, s = es.pair_parts(best)
        if len(wl) <= es.interp.space_dimension(a.domain, (a.degree - 2) // 2):
            break
        for r in es.elimination_starts(best):
            if time.monotonic() >= end:
                break
            xx, h, l, ss = es.pair_parts(r)
            if len(h) != len(wh) or len(xx) != len(x) or len(l) >= len(wl):
                continue
            z = fit(
                len(h), len(l), es.chart(a.domain, xx), h / h.sum(), l / l.sum(), ss, 5
            )
            if accept(z, source):
                changed = True
                break
        if not changed:
            break


if __name__ == "__main__":
    main()
