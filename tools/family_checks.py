"""Numerical family checks shared by rules/<family>/check.py.

The atlas remains responsible for its interval proofs. Here we also accept
proposals, so symmetry and quality must be derived from the numbers.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

import boundary_check
import build_atlas as atlas
from rule_paths import domain_directory, domain_directories, domain_rule_files, family_directory, family_rule_files

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "rules"


def require(condition, message):
    """Raise even when Python runs with optimization enabled."""
    if not condition:
        raise ValueError(message)


def _distinct(order, nodes):
    """Compare adjacent points in lexicographic order without copying the sorted matrix."""
    for i in range(1, len(order)):
        for j in range(nodes.shape[1]):
            if nodes[order[i], j] != nodes[order[i - 1], j]:
                break
        else:
            return False
    return True


def _legendre_error(x, w, degree):
    """Check all Legendre moments on [-1,1] with O(degree) scratch memory.

    High monomial powers alone can miss errors in high-order interval rules.
    P_0 integrates to two and P_k for k > 0 integrates to zero.
    """
    sums = np.zeros(degree + 1)
    sums[0] = -2.0
    for i in range(len(x)):
        previous = 0.0
        current = 1.0
        for k in range(degree + 1):
            sums[k] += w[i] * current
            following = ((2 * k + 1) * x[i] * current - k * previous) / (k + 1)
            previous = current
            current = following
    return np.max(np.abs(sums))


try:
    if os.environ.get("CUBATURE_NO_NUMBA", "") not in ("", "0"):
        raise ImportError("Numba disabled")
    from numba import njit
except ImportError:
    distinct = _distinct
    legendre_error = _legendre_error
else:
    # Compile lazily. Small files always take the inexpensive Python path.
    distinct = njit(cache=True)(_distinct)
    legendre_error = njit(cache=True)(_legendre_error)


def full(rule):
    """Require every domain symmetry to preserve both nodes and weights."""
    require(atlas.rule_symmetry_key(rule) == "full", "full symmetry required")

def best_symmetric(rule):
    """Best symmetric uses finite reflection subgroups on axial domains."""
    message = ("axial D2 with the required horizontal reflection" if rule["domain"] in atlas.AXIAL_DOMAINS else
               "even dihedral symmetry D2 or stronger required" if rule["domain"] in ("disk", "plane_gauss") else "full symmetry required")
    require(atlas.best_symmetric_rule(rule), message)


def symmetric_embedded(rule):
    from symmetric_embedding import symmetric_embedding_errors
    errors = symmetric_embedding_errors(rule)
    require(not errors, "; ".join(errors))


def equal(rule):
    """Each point carries the same fraction of the volume."""
    weights = np.asarray(rule["weights"])
    require(np.ptp(weights) <= 1e-15 * weights.max(), "unequal weights")


def literature(rule):
    """Check provenance fields. Authenticity still needs comparison with the source."""
    require(rule.get("origin") == "literature", "expected literature origin")
    require(isinstance(rule.get("source"), str) and rule["source"].strip(), "missing source")


def boundary(rule, recursive):
    """Check positive facet quadrature, and for recursion also vertices and edges."""
    domain = rule["domain"]
    x = np.asarray(rule["nodes"])
    w = np.asarray(rule["weights"])
    args = (domain, x, w, rule["degree"], atlas.rule_symmetry_key(rule))
    require(boundary_check.is_boundary_collocated(*args), "positive quadrature required on every facet")
    if recursive:
        require(boundary_check.has_corners(domain, x), "missing corner")
        if domain in ("cube", "tetra", "tesseract", "pentatope"):
            require(boundary_check.is_recursive(*args), "missing positive edge quadrature")


def interval(rule):
    """Validate the interval and return sorted abscissae for grid checks."""
    require(rule["domain"] == "interval", "interval required")
    x = np.asarray(rule["nodes"])[:, 0]
    w = np.asarray(rule["weights"])
    n = rule["degree"]
    kernel = legendre_error if len(w) * n >= 10000 else _legendre_error
    require(kernel(x, w, n) <= atlas.RES_TOL, "incorrect Legendre moments")
    return np.sort(x)


def grid(actual, expected):
    """Compare sorted nodes with the defining grid, allowing rounding at endpoints."""
    require(len(actual) == len(expected), "wrong grid size")
    require(np.max(np.abs(actual - expected)) <= atlas.INSIDE_TOL, "incorrect node grid")


class _FamilyLocation:
    """A read-only location snapshot, scoped to one family-check invocation."""

    def __init__(self, folder, literature_leaves=None):
        self.folder = Path(folder).resolve()
        self.meta = json.loads((self.folder / "family.json").read_text(encoding="utf8"))
        self.family = self.meta["id"]
        self.leaves = literature_leaves
        require(self.folder.name == self.family or self.folder == family_directory(
            RULES, self.family, literature_leaves=self.leaves).resolve(),
            "family id disagrees with folder")
        self.allowed = None

    def contains(self, domain, parent):
        if self.allowed is None:
            self.allowed = {}
            for dom, path in domain_directories(RULES, self.family, literature_leaves=self.leaves):
                self.allowed.setdefault(dom, set()).add(path.resolve())
        return parent in self.allowed.get(domain, ())


def check_file(folder, path, check, *, _location=None):
    """Use exactly the atlas numerical tolerances, including decimal and product rules."""
    location = _location if _location is not None else _FamilyLocation(folder)
    path = Path(path).resolve()
    family = location.family
    meta = location.meta
    match = atlas.ID_RE.fullmatch(path.stem)
    require(path.suffix == ".json" and match, "expected CA-<domain>-<degree>-<count>-<quality>-<tag>.json")
    domain = next(key for key, code in atlas.SYM.items() if code == match[1])
    if path.is_relative_to(RULES):
        require(location.contains(domain, path.parent), "wrong family or domain directory")
    task = (family, meta["tag"], meta.get("quality"), domain, path.name, str(path), True, False)
    rule, errors = atlas._load_and_check_rule(task, keep_nodes=True)
    require(not errors, "\n".join(errors))
    require(rule.get("dimension") == atlas.DIM[domain], "wrong dimension")
    require(math.isfinite(rule["_res"]), "non-finite moment residual")
    # Compare complete coordinate tuples exactly, independently of weights.
    x = np.asarray(rule["nodes"], dtype=float)
    order = np.lexsort(x.T)
    kernel = distinct if len(x) >= 1024 else _distinct
    require(kernel(order, x), "duplicate node")
    # Never trust a cached symmetry key supplied by an input file.
    rule.pop("_symkey", None)
    check(rule)


def run(folder, paths, check, *, literature_leaves=None):
    """Report every failed file and return a nonzero process status on any error."""
    failed = 0
    location = None
    for path in paths:
        try:
            if location is None:
                location = _FamilyLocation(folder, literature_leaves)
            check_file(folder, path, check, _location=location)
        except (ValueError, KeyError, TypeError, OSError, ArithmeticError, IndexError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed += 1
    print(f"{folder.name}: {len(paths)} checked, {failed} failed", flush=True)
    return int(failed != 0)


def main(script, check):
    """A family program accepts individual candidate files or defaults to its whole folder."""
    folder = Path(script).resolve().parent
    parser = argparse.ArgumentParser(description=check.__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    family = json.loads((folder / "family.json").read_text(encoding="utf8"))["id"]
    paths = args.files or (list(family_rule_files(RULES, family)) if folder.is_relative_to(RULES) else sorted(folder.glob("*/*.json")))
    return run(folder, paths, check)


def density(rule):
    """Check normalized density weights and reject zeros or undefined normalization."""
    x = np.asarray(rule["nodes"])
    w = np.asarray(rule["weights"])
    error = atlas.theoretical_weight_deviation(rule["domain"], x, w)
    require(np.isfinite(error) and error <= atlas.THEO_WEIGHT_TOL, "incorrect theoretical weights")


def central(rule):
    """Inversion must preserve the weighted point set."""
    from atlas_symmetry import sorted_rows

    x = np.asarray(rule["nodes"])
    w = np.asarray(rule["weights"])
    direct = sorted_rows(np.column_stack((x, w)))
    reflected = sorted_rows(np.column_stack((-x, w)))
    require(np.allclose(direct, reflected, atol=1e-12, rtol=0), "central symmetry required")


def patterson_parent(x):
    """The embedded previous level occupies alternate positions of the sorted grid."""
    from rule_io import load_rule

    size = len(x) // 2
    directory = domain_directory(RULES, "patterson_1968", "interval")
    parents = list(directory.glob(f"CA-C1-*-{size}-PI-PA.json"))
    require(len(parents) == 1, "missing or ambiguous Patterson parent")
    grid(x[1::2], np.sort(np.asarray(load_rule(parents[0])["nodes"])[:, 0]))


def beats_pi(rule):
    """An exterior search rule must save points over every PI rule at this degree."""
    degree = rule["degree"]
    domain = rule["domain"]
    for path in domain_rule_files(RULES, domain, f"CA-*-{degree:02}-*-PI-*.json"):
        match = atlas.ID_RE.fullmatch(path.stem)
        if match and int(match[3]) <= rule["points"]:
            raise ValueError(f"no point saving over {path.stem}")
