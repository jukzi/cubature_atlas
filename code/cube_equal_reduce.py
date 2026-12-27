"""Remove antipodal pairs from a central equal-weight cube rule."""
import argparse
from pathlib import Path
import shlex
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

from equal_weights_search3d import CubeProblem, rule_record

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from rule_io import load_rule, write_rule


def fit(X, degree, centre):
    prob = CubeProblem(degree, 2*len(X)+centre)
    t = np.arcsin(X).ravel()
    damping = 1e-6
    for step in range(25):
        r, J = prob.resid_jac(t)
        err = np.linalg.norm(r)
        if err < 5e-14:
            return prob.nodes(t)
        A = J@J.T
        for attempt in range(10):
            delta = J.T@cho_solve(cho_factor(A+damping*np.eye(len(r))), r)
            if np.linalg.norm(prob.resid_jac(t-delta, False)) < err:
                t -= delta
                damping = max(1e-13, damping/5)
                break
            damping *= 5
        else:
            break
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--target", type=int, help="stop once this point count is reached")
    parser.add_argument("--spread", type=float, help="separate close pairs instead of removing them")
    args = parser.parse_args()
    src = load_rule(args.start)
    if src["domain"] != "cube" or src["family"] != "equal_weights" or args.batch < 1:
        parser.error("requires a cube rule with equal weights and positive batch size")
    X = np.array(src["nodes"])
    dist, pair = cKDTree(X).query(-X)
    if dist.max() > 1e-12 or not np.array_equal(pair[pair], np.arange(len(X))):
        parser.error("input must be centrally symmetric")
    centre = len(X)%2
    P = X[pair > np.arange(len(X))]
    n = src["degree"] | 1
    batch = min(args.batch, len(P)-1)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.spread is not None:
        if args.spread <= 0:
            parser.error("spread must be positive")
        for step in range(6):
            all_nodes = np.r_[P, -P, np.zeros((centre, 3))]
            dist, index = cKDTree(all_nodes).query(P, k=2)
            minimum = dist[:, 1].min()
            print(step, minimum, flush=True)
            if minimum >= args.spread:
                break
            direction = P-all_nodes[index[:, 1]]
            push = np.maximum(0, args.spread/dist[:, 1]-1)
            trial = fit(np.clip(P+0.55*direction*push[:, None], -1, 1), n, centre)
            if trial is None:
                break
            nodes = np.r_[trial, -trial, np.zeros((centre, 3))]
            if cKDTree(nodes).query(trial, k=2)[0][:, 1].min() <= minimum:
                break
            P = trial
            rec = dict(src, nodes=nodes.tolist(), method="Close-pair repulsion and moment correction. "+src["method"])
            command = src["reproduce"]["command"]+" && OPENBLAS_NUM_THREADS=1 python "+shlex.join(sys.argv)
            rec["reproduce"] = dict(src["reproduce"], script="code/cube_equal_reduce.py", command=command)
            write_rule(str(args.out/(rec["id"]+".json")), rec)
        return
    while batch > 0:
        if args.target is not None and 2*len(P)+centre <= args.target:
            break
        # Keep at most one representative of each closely spaced cluster.
        tree = cKDTree(np.r_[P, -P])
        distances, near = tree.query(P, k=2)
        keep = np.ones(len(P), dtype=bool)
        for i in np.argsort(distances[:, 1]):
            if keep[near[i, 1]%len(P)]:
                keep[i] = False
            if len(P)-keep.sum() == batch:
                break
        if keep.all() or not keep.any():
            break
        trial = fit(P[keep], n, centre)
        print(len(P), batch, trial is not None, flush=True)
        if trial is None:
            batch //= 2
            continue
        P = trial
        nodes = np.r_[P, -P, np.zeros((centre, 3))]
        rec = rule_record("cube", n, nodes, "OPENBLAS_NUM_THREADS=1 python "+shlex.join(sys.argv))
        rec["status"] = "proposed"
        rec["author"] = "OpenAI Codex (AI-assisted)"
        rec["method"] = "Antipodal pair removal and damped Newton steps on even Legendre moments. "+src["method"]
        rep = rec["reproduce"]
        rep["script"] = "code/cube_equal_reduce.py"
        rep["seed"] = src["reproduce"]["seed"]
        rep["command"] = src["reproduce"]["command"]+" && "+rep["command"]
        write_rule(str(args.out/(rec["id"]+".json")), rec)
        batch = min(batch, len(P)-1)


if __name__ == "__main__":
    main()
