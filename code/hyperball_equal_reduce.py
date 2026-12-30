"""Remove specified nodes or antipodal pairs and refit equal-weight B4 rules."""
import argparse
import json
from pathlib import Path
import shlex

import numpy as np
from scipy.spatial.distance import pdist

from hyperball_equal_search import fit, model
from rule_io import unpack_rule, write_rule


def reduce_rule(path, indices, center=False):
    """Indices refer to the current array after all preceding deletions."""
    source = unpack_rule(json.loads(path.read_text(encoding="utf8")))
    if source["domain"] != "hyperball" or source["family"] != "equal_weights":
        raise ValueError("Expected an equal-weight hyperball rule")
    degree = source["degree"]
    nodes = np.asarray(source["nodes"])
    half = len(nodes) // 2
    paired = degree % 2 == 1 and np.array_equal(nodes[:half], -nodes[half:])
    if center and not paired:
        raise ValueError("Adding the center requires an antipodal input")
    if paired:
        nodes = nodes[:half]
    for step, index in enumerate(indices):
        if not 0 <= index < len(nodes) or len(nodes) < 2:
            raise ValueError("Invalid deletion index")
        start = np.delete(nodes, index, axis=0)
        count = len(start) * (2 if paired else 1)
        if center and step == len(indices) - 1:
            count += 1
        nodes = fit(model(degree, count, paired), start)
        if nodes is None:
            raise ValueError("The remaining nodes did not converge")
    if paired:
        nodes = np.vstack([nodes, -nodes])
        if center:
            nodes = np.vstack([nodes, np.zeros(4)])
    if len(nodes) > 1 and np.min(pdist(nodes)) < 1e-7:
        raise ValueError("Near-duplicate nodes")
    count = len(nodes)
    script = "code/hyperball_equal_reduce.py"
    previous = source.get("reproduce", {})
    cmd = shlex.join(["python", script, str(path), *map(str, indices), "--out", "results"])
    if center:
        cmd += " --center"
    if previous.get("command"):
        cmd = previous["command"] + " && " + cmd
    return dict(id=f"CA-B4-{degree:02d}-{count}-PI-EQW", family="equal_weights",
                domain="hyperball", dimension=4, degree=degree, points=count,
                quality="PI", origin="found", status="proposed", symmetry="g2" if paired else "none",
                method="Node deletion and projected Newton refit. " + source["method"],
                reproduce=dict(script=script, seed=previous.get("seed"), command=cmd),
                nodes=nodes.tolist(), weights=[np.pi ** 2 / (2 * count)] * count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("indices", nargs="+", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--center", action="store_true",
                        help="Replace the last removed antipodal pair with the origin")
    args = parser.parse_args()
    rule = reduce_rule(args.source, args.indices, args.center)
    args.out.mkdir(exist_ok=True, parents=True)
    write_rule(args.out / (rule["id"] + ".json"), rule)


if __name__ == "__main__":
    main()
