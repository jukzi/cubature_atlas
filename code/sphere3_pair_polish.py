"""Refine a fully embedded S³ rule by high-precision joint Newton polishing."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from flint import ctx
from verify_embedding import joint_surface, read_input, validate_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-rule",required=True)
    parser.add_argument("--out",required=True)
    args = parser.parse_args()
    raw, rule = read_input(args.from_rule)
    dom,n,X,W,ix,w,q,qlow = validate_input(rule)
    if dom != "sphere3" or len(X) != len(W):
        parser.error("requires a fully embedded hypersphere pair")
    with ctx.workprec(160):
        result = joint_surface(dom,n,X,W,ix,w,q,qlow,polish=True,witness=True)
    if result is None:
        raise SystemExit("joint high-precision polish failed")
    data = json.loads(raw)
    data["nodes"] = [p+[v] for p,v in zip(result["witness_nodes"],result["witness_weights"])]
    data["embedding"]["weights"] = result["witness_lower_weights"]
    data["embedding"].pop("certificate",None)
    data["status"] = "proposed"
    data["method"] = "High-precision shared-coordinate chart Newton refinement; "+data["method"]
    repro = data.setdefault("reproduce",{})
    previous = repro.get("command","")
    repro["script"] = "code/sphere3_pair_polish.py"
    repro["command"] = (previous+" && " if previous else "") + (
        f"python code/sphere3_pair_polish.py --from-rule {args.from_rule} --out {args.out}")
    Path(args.out).write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
