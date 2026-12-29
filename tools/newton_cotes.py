"""Regenerate the interval rules with python tools/newton_cotes.py (exact rational weights, high-precision Arb serialization)."""

from decimal import Decimal, localcontext
from fractions import Fraction
from math import factorial, lcm
from pathlib import Path

from rule_io import _Number, write_rule


def weights(m):
    """Integrate Lagrange basis functions on 0,...,m with dx = 2/m."""
    poly = [1]
    for j in range(m + 1):
        poly = [a - j * b for a, b in zip([0] + poly, poly + [0])]
    scale = lcm(*range(1, m + 2))
    moments = [2 * m**k * (scale // (k + 1)) for k in range(m + 1)]
    for i in range(m // 2 + 1):
        # Synthetic division by (t-i), followed by integration.
        q = 1
        total = moments[m]
        for k in reversed(range(m)):
            q = poly[k + 1] + i * q
            total += q * moments[k]
        yield Fraction((-1)**(m-i) * total, scale * factorial(i) * factorial(m-i))


# For even requested degrees the next odd formula also integrates that degree.
SAMPLE_INTERVALS = (250, 382, 500, 750, 766, 768)


def records(intervals=None):
    from flint import arb, fmpq, ctx
    for m in ([1, *range(2, 201, 2), *SAMPLE_INTERVALS] if intervals is None else intervals):
        n = m + 1
        degree = 1 if n == 2 else n
        # Alternating weights grow roughly as 2**m. Keep guard digits after cancellation.
        digits = max(110, m // 3 + 40)
        with ctx.workdps(digits + 20):
            half = [arb(fmpq(w.numerator, w.denominator)).str(digits, radius=False, more=True)
                    for w in weights(m)]
        quality = "NI" if any(w.startswith("-") for w in half) else "PI"
        with localcontext() as ctx:
            ctx.prec = digits + 10
            nodes = [[str(Decimal(2*i-m) / m), half[min(i, m-i)]] for i in range(n)]
        yield {
            "id": f"CA-C1-{degree:02d}-{n}-{quality}-NC",
            "family": "newton_cotes", "domain": "interval", "dimension": 1,
            "degree": degree, "points": n, "quality": quality, "symmetry": "full",
            "origin": "newton_cotes",
            "method": "Integrate the Lagrange basis on the closed uniform grid using rational arithmetic.",
            "reproduce": {"script": "tools/newton_cotes.py", "seed": None,
                          "command": "python tools/newton_cotes.py"},
            "status": "proposed",
            "nodes": [[_Number(x)] for x, w in nodes],
            "weights": [_Number(w) for x, w in nodes],
        }


if __name__ == "__main__":
    from rule_paths import domain_directory
    folder = domain_directory(Path(__file__).resolve().parents[1] / "rules", "newton_cotes", "interval")
    folder.mkdir(parents=True, exist_ok=True)
    for record in records():
        write_rule(folder / (record["id"] + ".json"), record)
