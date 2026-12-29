"""Equal-weight B4 rules by matching normalized even or unrestricted moments."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import pdist

from equal_recover_4d import exps, polys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rule_io import write_rule
from verify_4d import radial_moment


def model(degree, count, paired):
    """Whiten monomials once. In antipodal mode all odd moments cancel."""
    powers = exps(degree)
    if paired:
        powers = powers[powers.sum(axis=1) % 2 == 0]
    target = np.array([float(radial_moment(tuple(map(int, a)), False)) for a in powers])
    gram = np.array([[float(radial_moment(tuple(map(int, a + b)), False))
                      for b in powers] for a in powers])
    whiten = solve_triangular(np.linalg.cholesky(gram), np.eye(len(gram)), lower=True)[1:]
    factor = (2 if paired else 1) / count
    if paired and count % 2:
        target[0] -= 1 / count

    def residual(x, jacobian=False):
        values, derivatives = polys(x, powers)
        result = whiten @ (factor * values.sum(axis=1) - target)
        if not jacobian:
            return result
        return result, (whiten @ derivatives.reshape(len(gram), -1)) * factor

    return residual


def fit(residual, initial):
    """Minimum-norm Newton steps with backtracking and radial projection."""
    x = initial
    for _ in range(160):
        values, jac = residual(x, True)
        if np.max(abs(values)) < 2e-13:
            return x
        direction = np.linalg.lstsq(jac, -values, rcond=1e-10)[0].reshape(x.shape)
        for exponent in range(10):
            trial = x + 2.0 ** (-exponent) * direction
            radii = np.linalg.norm(trial, axis=1, keepdims=True)
            trial /= np.maximum(1, radii / .99999)
            if np.linalg.norm(residual(trial)) < np.linalg.norm(values):
                x = trial
                break
        else:
            break
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("degree", type=int)
    parser.add_argument("points", type=int)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--seed", type=int, default=128)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    count = args.points
    n = count // 2 if args.paired else count
    if args.degree < 1 or n < 1 or (args.paired and args.degree % 2 == 0):
        parser.error("Use positive degree and count, and odd degree for antipodal pairs")
    residual = model(args.degree, count, args.paired)
    rng = np.random.default_rng(args.seed)
    for trial in range(1, args.trials + 1):
        start = rng.normal(size=(n, 4))
        start *= rng.random((n, 1)) ** .25 / np.linalg.norm(start, axis=1, keepdims=True)
        x = fit(residual, start)
        if x is None:
            continue
        if args.paired:
            x = np.vstack([x, -x, np.zeros((count % 2, 4))])
        if count > 1 and np.min(pdist(x)) < 1e-7:
            continue
        script = "code/hyperball_equal_search.py"
        command = f"python {script} {args.degree} {count} --seed {args.seed} --trials {trial} --out results"
        if args.paired:
            command += " --paired"
        key = f"CA-B4-{args.degree:02d}-{count}-PI-EQW"
        rule = dict(id=key, domain="hyperball", family="equal_weights", dimension=4,
                    degree=args.degree, points=count, quality="PI", origin="found",
                    status="proposed", symmetry="g2" if args.paired else "none",
                    nodes=x.tolist(), weights=[np.pi ** 2 / (2 * count)] * count,
                    method="Whitened B4 moments with radial projection and equal weights.",
                    reproduce=dict(script=script, command=command, seed=args.seed))
        args.out.mkdir(exist_ok=True, parents=True)
        write_rule(args.out / (key + ".json"), rule)
        print(key)
        return
    print("No candidate found.")


if __name__ == "__main__":
    main()
