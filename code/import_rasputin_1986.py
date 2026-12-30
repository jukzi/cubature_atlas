"""Original formulas from Rasputin (1986), pp. 49–50, tables 1–2 and (5.5).

Only the published mathematical data are transcribed; no fitting or polishing.
The disk table gives weights divided by pi. The simplex formula is algebraic.
"""
import argparse
from decimal import Decimal, localcontext
import json
from math import factorial
from pathlib import Path

SOURCE = "G. G. Rasputin, Construction of cubature formulas containing preassigned nodes, Izv. Vyssh. Uchebn. Zaved. Mat. (1986), no. 11, 44–51, https://www.mathnet.ru/eng/ivm7652"
FAMILY = "rasputin_1986"
TAG = "RAS86"
REFERENCE = 165


def disk():
    with localcontext() as ctx:
        ctx.prec = 60
        pi = Decimal("3.141592653589793238462643383279502884197169399375105820974944592")
        rows = []
        for a, w in [("0.646913794271456", "0.061149344167727"),
                     ("-0.145915404082213", "0.204636069453063")]:
            rows.append([float(a), float(a), float(Decimal(w) * pi)])
        for a, b, w in [
            ("-0.809236842229762", "-0.280768053290352", "0.089150723097508"),
            ("-0.690294881116657", "0.443928443296289", "0.108397278721531"),
            ("0.004704645925916", "0.652748941215728", "0.159905647932518"),
            ("-0.223365552281347", "1.16092190345731", "0.009653643438046"),
        ]:
            mass = float(Decimal(w) * pi)
            rows.extend([[float(a), float(b), mass], [float(b), float(a), mass]])
    return rows


def simplex(n):
    with localcontext() as ctx:
        ctx.prec = 60
        root = Decimal(n + 2).sqrt()
        a = 1 - 1 / root
        b = Decimal(n + 1) / (n * (n + 2) - root)
        A = 1 / (a * a * factorial(n + 2))
        B = 1 / (b * b * factorial(n + 2))
        rows = [[float(a) if i == j else 0.0 for j in range(n)] + [float(A)]
                for i in range(n)]
        rows.append([float(b)] * n + [float(B)])
    return rows


def rule(domain):
    if domain == "disk":
        n, degree, quality = 2, 6, "PO"
        prefix, rows = "B2", disk()
        method = "Original tables 1–2, p. 50; expand each reflected pair and scale printed normalized weights by pi. No alteration of published coordinates or normalized masses."
    else:
        n = {"tetra": 3, "pentatope": 4}[domain]
        degree, quality = 2, "PI"
        prefix, rows = f"T{n}", simplex(n)
        method = "Evaluate the published exact algebraic simplex formula (5.5), p. 50; no fitting."
    return {"id": f"CA-{prefix}-{degree:02d}-{len(rows)}-{quality}-{TAG}",
            "domain": domain, "dimension": n, "family": FAMILY,
            "degree": degree, "points": len(rows), "quality": quality,
            "origin": "literature", "status": "proposed", "author": "G. G. Rasputin",
            "source": SOURCE, "reference": REFERENCE,
            "license": "Original publication terms; mathematical data and formulas only.",
            "method": method, "nodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", required=True, choices=["disk", "tetra", "pentatope"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rule(args.domain), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
