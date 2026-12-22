"""Regenerate the interval example table with python tools/newton_cotes.py (requires mpmath)."""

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


def samples(x):
    """Match the interval functions in site_template/index.html (fdef)."""
    from mpmath import mp
    u = (1 + x) / 2
    d = u - mp.mpf('0.35')
    z = x + mp.mpf('1.1')
    return dict(
        cos=1 + mp.cos(x),
        sinc=mp.sinc(7*x),
        ackley=20 + mp.e - 20*mp.exp(-mp.sqrt(4*x*x + mp.mpf('0.09'))/5)
        - mp.exp(mp.cos(4*mp.pi*x)),
        gosc=mp.cos(3*mp.pi/5 + 3*u),
        gprod=1/(mp.mpf(1)/16 + d*d),
        gcorner=1/(1 + 2*u)**2,
        ggauss=mp.exp(-9*d*d),
        sqrt=mp.sqrt(z),
        log=mp.log(z),
        sin=mp.sin(4*x + 1),
        runge=1/(1 + 16*x*x),
        banana=mp.exp(-10*x*x),
    )


def table():
    # Up to 56 digits lost to cancellation at 201 nodes. Round only final sums.
    from mpmath import mp
    rows = {}
    with mp.workdps(110):
        for m in [1, *range(2, 201, 2)]:
            half = list(weights(m))
            full = half + half[:(m+1)//2][::-1]
            sums = {}
            for i, w in enumerate(full):
                x = mp.mpf(2*i-m) / m
                for key, value in samples(x).items():
                    sums[key] = sums.get(key, 0) + value * w.numerator / w.denominator
            # Keep decimal strings intact through JSON parsing and point-list export.
            decimals = [mp.nstr(mp.mpf(w.numerator) / w.denominator, 110) for w in half]
            rows[m+1] = dict(w=decimals, q={k: float(v) for k, v in sums.items()})
    return rows


def records():
    for n, data in table().items():
        m = n - 1
        degree = 1 if n == 2 else n
        half = data["w"]
        quality = "NI" if any(w.startswith("-") for w in half) else "PI"
        with localcontext() as ctx:
            ctx.prec = 120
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
            "examples": data["q"],
            "nodes": [[_Number(x)] for x, w in nodes],
            "weights": [_Number(w) for x, w in nodes],
        }


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "rules/newton_cotes/interval"
    folder.mkdir(parents=True, exist_ok=True)
    for record in records():
        write_rule(folder / (record["id"] + ".json"), record)
