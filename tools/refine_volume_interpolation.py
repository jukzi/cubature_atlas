"""Refine only the weights of an own cone/cylinder interpolatory candidate."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

from volume_proof import fixed_node_weights, prove_fixed_nodes, stored_residual


def refine(path, out):
    raw = Path(path).read_text(encoding="utf-8")
    rule = json.loads(raw, parse_float=Fraction)
    if rule.get("origin") != "found" or rule.get("status") == "proven":
        raise ValueError("only new Atlas numerical candidates can be refined")
    dom = rule["domain"]
    if dom not in ("cone", "cylinder"):
        raise ValueError("not a supported domain")
    n = rule["degree"]
    points = [p[:3] for p in rule["nodes"]]
    if any(len(p) != 4 for p in rule["nodes"]):
        raise ValueError("expected node rows x,y,z,w")
    weights = fixed_node_weights(dom, n, points, 192)
    if weights is None or not all(w > 0 for w in weights):
        raise ValueError("could not certify positive weights")
    numbers = [format(float(w.mid()), ".17g") for w in weights]
    updated = [Fraction(w) for w in numbers]
    exist = prove_fixed_nodes(dom,n,points,updated)
    if not exist["proved"] or stored_residual(dom,n,points,updated)>1e-11:
        raise ValueError("refined weights did not pass the unchanged proof/check")
    # Replace only the fourth number of each original node row, retaining
    # every stored coordinate token. Add the reproducible refinement step.
    prefix, data = raw.split('"nodes"',1)
    number = r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?"
    pattern = re.compile(r"(\[\s*"+number+r"\s*,\s*"+number+r"\s*,\s*"+number+r"\s*,\s*)"+number+r"(\s*\])")
    i = iter(numbers)
    result, count = pattern.subn(lambda m:m[1]+next(i)+m[2],data)
    if count != len(points):
        raise ValueError("node-row count differs")
    method = rule["method"]
    command = rule["reproduce"]["command"]
    path_hint = "results/"+rule["id"]+".json"
    refined_command = command+" && python tools/refine_volume_interpolation.py "+path_hint+" --out "+path_hint
    prefix = prefix.replace(json.dumps(method),json.dumps(
        "Weights refined at the fixed decimal nodes using certified Arb linear solve. "+method),1)
    prefix = prefix.replace(json.dumps(command),json.dumps(refined_command),1)
    text = prefix+'"nodes"'+result
    check = json.loads(text,parse_float=Fraction)
    if [p[:3] for p in check["nodes"]] != points:
        raise ValueError("coordinates changed")
    Path(out).write_text(text,encoding="utf-8")
    return exist


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rule")
    parser.add_argument("--out",required=True)
    args = parser.parse_args()
    print(refine(args.rule,args.out))
