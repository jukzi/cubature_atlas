"""Remove low-weight nodes or antipodal pairs and refit theoretical weights."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from theoretical_4d import solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from rule_io import unpack_rule, dumps_rule


def reduce_nodes(rule, attempts, steps):
    """Try the lightest remaining nodes first, restarting after each success."""
    simplex = rule["domain"] == "pentatope"
    d = rule["degree"]
    x = np.asarray(rule["nodes"])
    w = np.asarray(rule["weights"])
    paired = not simplex and d % 2 and len(w) % 2 == 0
    stride = 2 if paired else 1
    if paired and not np.array_equal(x[:len(w)//2], -x[len(w)//2:]):
        raise ValueError("Expected the paired ordering used by theoretical_4d")
    for _ in range(steps):
        size = len(w) // stride
        if size <= 1:
            break
        for index in np.argsort(w[:size])[:attempts]:
            initial = np.delete(x[:size], index, axis=0)
            try:
                x, w = solve(simplex, d, len(w) - stride, None, initial)
            except ValueError:
                continue
            break
        else:
            break
    return x, w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = args.source.resolve()
    source = unpack_rule(json.loads(path.read_text(encoding="utf8")))
    if source["family"] != "theoretical_weights" or source["domain"] not in ("pentatope", "tesseract"):
        parser.error("Expected a pentatope or tesseract theoretical-weight rule")
    x, w = reduce_nodes(source, args.attempts, args.steps)
    if len(w) == source["points"]:
        print("No smaller rule found")
        return
    fields = source["id"].split("-")
    fields[3] = str(len(w))
    name = "-".join(fields)
    script = "code/reduce_theoretical_4d.py"
    relative = path.relative_to(ROOT).as_posix()
    command = f"python {script} {relative} --steps {args.steps} --attempts {args.attempts} --out results"
    replay = source.get("reproduce", {})
    if replay.get("command"):
        command = replay["command"] + " && " + command
    rule = {key: source[key] for key in ("domain", "family", "dimension", "degree", "quality")}
    rule.update(id=name, points=len(w), nodes=x.tolist(), weights=w.tolist(),
                status="proposed", origin="found",
                method=f"Remove low-weight nodes from {relative} and refit. " + source["method"],
                reproduce=dict(script=script, seed=replay.get("seed"), command=command))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / (name + ".json")).open("x", encoding="utf8") as stream:
        stream.write(dumps_rule(rule))


if __name__ == "__main__":
    main()
