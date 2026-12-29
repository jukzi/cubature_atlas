"""Import Mulder's 4-simplex formulas using its published barycentric classes.

Source: W. A. Mulder, arXiv:2607.04995v1 (CC BY 4.0), Tables 1, 8, 10.
The degrees below are actual total polynomial degrees, not FEM element orders.
No optimization or refitting is performed.
"""
import argparse
from decimal import Decimal, localcontext
from itertools import permutations
import json
from pathlib import Path

FAMILY = "mulder_2026"
TAG = "MUL26"
SOURCE = "W. A. Mulder: Quadrature rules for the mass and stiffness matrices of finite elements for the wave equation on the 2-, 3- and 4-simplex, arXiv:2607.04995v1 (2026), CC BY 4.0, https://arxiv.org/html/2607.04995v1."
PARTITIONS = {1:(1,), 2:(2,), 7:(4,), 12:(5,), 13:(4,1), 14:(3,2), 15:(3,1,1)}
# Per-node weights already integrate over the reference simplex of volume 1/24.
# Each row: (class, weight, independent barycentric parameters).
RULES = (
    (3, "Table 8 mass rule m2,-,4,-", (
        (1, "0.000396825396825396825396825"),
        (2, "0.000793650793650793650793651"),
        (7, "0.00634920634920634920634921"),
    )),
    # Table 8 stiffness s3 (degree 4, 20 nodes) exactly duplicates the
    # Sawa–Xu 2014 rule already in the Atlas; do not emit it a second time.
    (5, "Table 10 stiffness rule s2,1", (
        (12,"0.00249856167458254646466376"),
        (13,"0.0000237672017911754952149392","0.00722636396987802183985101"),
        (13,"0.000196546166835736134567618","0.0579425769792456787565224"),
        (13,"0.00130664508237860938292903","0.242292938358339861353259"),
        (14,"0.00114995179198013822391338","0.303785526045443074349591"),
        (15,"0.00100168974086275664496556","0.0598508375909205620140451","0.255706751036907967802450"),
    )),
)

def expand(orbit):
    cls, weight, *parameters = orbit
    parts = PARTITIONS[cls]
    with localcontext() as ctx:
        ctx.prec = 70
        params = list(map(Decimal, parameters))
        last = (Decimal(1) - sum(p*a for p,a in zip(parts, params))) / parts[-1]
        bary = tuple(a for p,a in zip(parts, params+[last]) for _ in range(p))
        bary += (Decimal(0),)*(5-len(bary))
        # Last barycentric component is implicit in the Atlas reference simplex.
        return [[*map(float, b[:4]), float(Decimal(weight))]
                for b in sorted(set(permutations(bary)))]

def rules():
    for degree, name, orbits in RULES:
        nodes = [node for orbit in orbits for node in expand(orbit)]
        rid = f"CA-T4-{degree:02}-{len(nodes)}-PI-{TAG}"
        yield {
            "id": rid, "family": FAMILY, "domain": "pentatope", "dimension": 4,
            "degree": degree, "points": len(nodes), "quality": "PI",
            "origin": "literature", "status": "proposed", "symmetry": "full",
            "author": "W. A. Mulder", "source": SOURCE + " " + name + ".",
            "method": "Published barycentric class parameters and per-node weights, expanded by distinct permutations; dependent coordinate by the sum-to-one constraint and weights unchanged. Actual total polynomial degree verified separately.",
            "nodes": nodes,
        }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "rules/literature/4d/pentatope/sym/mulder_2026")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for rule in rules():
        path = args.out / (rule["id"] + ".json")
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(rule, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()
