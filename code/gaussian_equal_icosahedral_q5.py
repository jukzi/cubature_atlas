"""Two concentric regular icosahedra integrate the E3 Gaussian to degree 5."""
import argparse
from pathlib import Path

import numpy as np

from gaussian_equal_polyhedral_shells import DOMAIN, record, shells
from gaussian_search import validated, write_rule

SCRIPT = "code/gaussian_equal_icosahedral_q5.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    angular = shells()[0]
    radii = np.sqrt([1.5 - np.sqrt(1.5), 1.5 + np.sqrt(1.5)])
    x = np.vstack([angular * r for r in radii])
    weights = np.full(len(x), 1 / len(x))
    if validated(DOMAIN, 5, x, weights, "PI", "equal_weights") is None:
        raise ValueError("constructed rule failed the numerical check")
    rule = record(
        5, x,
        "Two equal-population regular icosahedra. Each angular shell is a spherical "
        "5-design; squared radii 3/2 ± sqrt(3/2) exactly match the first two moments of Gamma(3/2).",
        SCRIPT, None, f"python {SCRIPT} --out results",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_rule(args.out / (rule["id"] + ".json"), rule)


if __name__ == "__main__":
    main()
