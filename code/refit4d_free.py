"""Drop one node and refit unrestricted Cartesian nodes and weights in 4D."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from cubature_generic import SimplexBasis, CubeBasis
from rule_io import load_rule, write_rule
from build_atlas import margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rule = load_rule(args.source)
    dom = rule["domain"]
    if dom not in ("pentatope", "tesseract"):
        parser.error("expected a 4D simplex or box")
    d = rule["degree"]
    basis = (CubeBasis if dom == "tesseract" else SimplexBasis)(4, d)
    x = np.asarray(rule["nodes"])
    w = np.asarray(rule["weights"]) / basis.volume
    data = np.delete(np.c_[w, x], args.index, axis=0)
    data[:, 0] /= data[:, 0].sum()

    def moments(q, derivative=False):
        rows = q.reshape(-1, 5)
        values, gradients = basis.evaluate_values_and_gradients(rows[:, 1:])
        if derivative:
            jac = np.concatenate((values[None, :, :], gradients * rows[:, 0]), axis=0)
            return jac.transpose(1, 2, 0).reshape(len(values), -1)
        errors = values @ rows[:, 0]
        errors[0] -= 1
        return errors

    square = basis.num_basis == data.size
    options = {} if square else dict(ftol=1e-15, gtol=1e-15, xtol=1e-15)
    fit = least_squares(moments, data.ravel(), jac=lambda q: moments(q, True),
                        x_scale="jac", method="lm" if square else "trf",
                        max_nfev=95 if square else 180, **options)
    q = fit.x
    # Remove small residuals by minimum-norm Newton correction.
    for _ in range(4):
        if not 1e-14 < max(abs(moments(q))) < 1e-6:
            break
        q -= np.linalg.lstsq(moments(q, True), moments(q), rcond=1e-10)[0]
    error = max(abs(moments(q)))
    print(dom, d, len(data), error, np.linalg.matrix_rank(moments(q, True)))
    rows = q.reshape(-1, 5)
    if not error < 1e-12 or min(rows[:, 0]) <= 0:
        return
    quality = "PO" if margin(dom, rows[:, 1:]) < -1e-12 else "PI"
    rid = f"CA-{rule['id'].split('-')[1]}-{d:02d}-{len(rows)}-{quality}-MPC"
    replay = rule.get("reproduce", {})
    prefix = replay.get("command", "")
    command = f"python code/refit4d_free.py {args.source} {args.index} --out results"
    if prefix:
        command = prefix + " && " + command
    method = f"Remove node {args.index} from {rule['id']} and refit free Cartesian moments. "
    out = dict(id=rid, family="minimal_pointcount_for_degree_n_" + quality,
               domain=dom, dimension=4, degree=d, points=len(rows), quality=quality,
               origin="found", status="proposed", method=method + rule.get("method", ""),
               author="OpenAI Codex (AI-assisted)", nodes=rows[:, 1:].tolist(),
               weights=(rows[:, 0]*basis.volume).tolist(),
               reproduce=dict(script="code/refit4d_free.py", command=command, seed=replay.get("seed")))
    if "source" in rule:
        out["source"] = rule["source"]
    args.out.mkdir(parents=True, exist_ok=True)
    write_rule(args.out / (rid + ".json"), out)


if __name__ == "__main__":
    main()
