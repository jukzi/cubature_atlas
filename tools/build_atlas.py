"""Cubature Atlas: verify all rule files and build the static website.

Usage:
    python tools/build_atlas.py --check              # verify only (used on pull requests)
    python tools/build_atlas.py                      # verify and build site/
    python tools/build_atlas.py --site-only          # build from stored proofs without numerical verification
    python tools/build_atlas.py --base origin/main --changed   # before a commit: check only the rules this change adds or modifies
    python tools/build_atlas.py --strict             # stale translations are errors, not warnings
    python tools/build_atlas.py --sync-hashes        # after updating German texts: mark them as current
    python tools/build_atlas.py --sync-hashes ru     # the same for another language (de, ru or zh)

Verification needs Python 3.9+ and numpy. Site generation also uses scipy for reference estimates.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import gzip
import hashlib
import html
import io
import inspect
from functools import lru_cache
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import zipfile
import zlib

# Keep BLAS/OpenMP strictly single-threaded per process so parallel verification
# does not oversubscribe CPU threads (must be set before importing numpy).
BLAS_THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _v in BLAS_THREAD_VARS:
    os.environ[_v] = "1"

import numpy as np
from atlas_symmetry import rule_symmetry_key, symmetry_display, best_symmetric_rule, AXIAL_DOMAINS
import boundary_check
import pyramid
from rule_io import unpack_rule, content_sha
from domain_order import DOMAINS, DOMAIN_ORDER
from rule_paths import (negative_name_variants, compatible_family_tag, share_family_tag, INTERVAL_FOLDERS, domain_directory, domain_directories,
                        family_directory, family_directories, rule_files, rule_file, relocated_rule_path, legacy_redirect_folders, LITERATURE_HOMES, INTRINSIC_DIMENSION, ATLAS_FOLDERS)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = os.path.join(ROOT, "rules")
SITE = os.path.join(ROOT, "site")
BASE_URL = "https://jukzi.github.io/cubature_atlas/"
REPO_URL = "https://github.com/jukzi/cubature_atlas"
CONCEPT_DOI = "10.5281/zenodo.24037245"
MIN_MAXN = 50

SHELL_R = 0.5  # inner radius of the spherical shell (outer radius 1)
TORUS_R = 2.0  # ring radius R of the torus surface; the tube radius is a = 1 (ratio R / a = 2)
SYM = {"interval": "C1", "triangle": "T2", "square": "C2", "tetra": "T3", "cube": "C3", "pyramid": "P3", "sphere": "S2", "ball": "B3", "shell": "H3", "prism": "W3", "disk": "B2", "torus": "Q3", "cylinder": "Y3", "cone": "K3", "tesseract": "C4", "pentatope": "T4", "hyperball": "B4", "sphere3": "S3", "line_gauss": "E1", "plane_gauss": "E2", "space_gauss": "E3", "hyperspace_gauss": "E4"}
DIM = {"interval": 1, "triangle": 2, "square": 2, "tetra": 3, "cube": 3, "pyramid": 3, "sphere": 3, "ball": 3, "shell": 3, "prism": 3, "disk": 2, "torus": 3, "cylinder": 3, "cone": 3, "tesseract": 4, "pentatope": 4, "hyperball": 4, "sphere3": 4, "line_gauss": 1, "plane_gauss": 2, "space_gauss": 3, "hyperspace_gauss": 4}
VOL = {"interval": 2.0, "triangle": 0.5, "square": 4.0, "tetra": 1.0 / 6.0, "cube": 8.0, "pyramid": 4 / 3, "sphere": 4 * math.pi, "ball": 4 * math.pi / 3, "shell": 4 * math.pi / 3 * (1 - SHELL_R**3), "prism": 1.0, "disk": math.pi, "torus": 4 * math.pi ** 2 * TORUS_R, "cylinder": 2 * math.pi, "cone": math.pi / 3, "tesseract": 16.0, "pentatope": 1.0 / 24.0, "hyperball": math.pi**2 / 2, "sphere3": 2 * math.pi**2, "line_gauss": math.pi ** 0.5, "plane_gauss": math.pi, "space_gauss": math.pi ** 1.5, "hyperspace_gauss": math.pi ** 2}
BOX = {"interval", "square", "cube", "tesseract"}
GAUSSIAN = {"line_gauss", "plane_gauss", "space_gauss", "hyperspace_gauss"}   # whole R^d with the weight exp(-|x|^2) in the integral
ROLES = {"pi", "po", "literature", "own", "gauss"}
QUALITIES = {"PI", "PO", "NI", "NO"}

# Tolerances of the build check
RES_TOL = 1e-11          # max |sum w x^a - int x^a| / volume over all monomials up to the degree
INSIDE_TOL = 1e-12       # a node counts as inside if its distance to the domain is below this
ID_RE = re.compile(r"^CA-(C1|T2|C2|T3|C3|P3|S2|B3|H3|Q3|Y3|K3|W3|B2|C4|T4|B4|S3|E1|E2|E3|E4)-(\d{2,})-(\d+)-(PI|PO|NI|NO)-([A-Za-z0-9]+)(-[a-z])?$")
FAMILY_RE = re.compile(r"^[A-Za-z0-9_]+$")

errors = []
warnings = []


def err(msg):
    errors.append(msg)


def warn(msg):
    warnings.append(msg)


def sha(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()[:16]


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


# ---------------------------------------------------------------- exact monomial integrals

_mono_cache = {}


def _dfact(k):
    r = 1
    while k > 1:
        r *= k
        k -= 2
    return r


def torus_moment(t):
    """Surface integral of x^a y^b z^c over the torus (R + cos v) cos u, (R + cos v) sin u, sin v (tube radius 1, ring radius
    TORUS_R): the surface element is (R + cos v) du dv; the integrals of cos^p sin^q over the circle are 2 pi (p-1)!! (q-1)!! / (p+q)!!
    for even p, q and zero otherwise."""
    from fractions import Fraction
    a, b, c = (int(k) for k in t)
    if a % 2 or b % 2 or c % 2:
        return 0.0
    Rq = Fraction(TORUS_R).limit_denominator(10 ** 6)
    ang = Fraction(_dfact(a - 1) * _dfact(b - 1), _dfact(a + b))      # (1 / 2 pi) * integral over u
    tot = Fraction(0)
    n = a + b + 1
    for j in range(n + 1):                                            # (R + cos v)^n = sum C(n, j) R^(n-j) cos^j v
        if j % 2:
            continue
        tot += math.comb(n, j) * Rq ** (n - j) * Fraction(_dfact(j - 1) * _dfact(c - 1), _dfact(j + c))
    return float(ang * tot) * 4 * math.pi ** 2


def axial_moment(dom, t):
    """Integral of x^a y^b z^c over the unit cylinder (x^2 + y^2 <= 1, |z| <= 1) or the cone (x^2 + y^2 <= z^2, 0 <= z <= 1)."""
    a, b, c = (int(k) for k in t)
    if a % 2 or b % 2:
        return 0.0
    disk = 2 * math.pi * _dfact(a - 1) * _dfact(b - 1) / _dfact(a + b) / (a + b + 2)   # over the unit disk
    if dom == "cylinder":
        return 0.0 if c % 2 else disk * 2.0 / (c + 1)
    return disk / (a + b + c + 3)       # z^(a+b+c+2) dz over [0, 1]


def monomials(dom, p):
    """Exponent tuples of total degree <= p and their exact integrals over the reference domain."""
    key = (dom, p)
    if key in _mono_cache:
        return _mono_cache[key]
    d = DIM[dom]
    exps = [()]
    for _ in range(d):         # lexicographic order, without visiting the exponents above degree p
        exps = [t + (k,) for t in exps for k in range(p - sum(t) + 1)]
    vals = []
    for t in exps:
        if dom == "pyramid":
            v = float(pyramid.moment(*t))
        elif dom in ("hyperball", "sphere3"):
            if any(a % 2 for a in t):
                v = 0.0
            else:
                v = 2 * math.exp(sum(math.lgamma((a + 1) / 2) for a in t) - math.lgamma((sum(t) + 4) / 2))
                if dom == "hyperball":
                    v /= sum(t) + 4
        elif dom == "ball":
            # volume integral of x^a y^b z^c over the unit ball: the surface integral divided by (a + b + c + 3)
            if any(a % 2 for a in t):
                v = 0.0
            else:
                v = 2.0 * math.exp(sum(math.lgamma((a + 1) / 2) for a in t) - math.lgamma((sum(t) + 3) / 2)) / (sum(t) + 3)
        elif dom == "shell":
            # angular integral times the radial integral of r^(k+2) over [SHELL_R, 1]
            if any(a % 2 for a in t):
                v = 0.0
            else:
                k = sum(t)
                v = 2.0 * math.exp(sum(math.lgamma((a + 1) / 2) for a in t) - math.lgamma((k + 3) / 2)) * (1 - SHELL_R**(k + 3)) / (k + 3)
        elif dom == "torus":
            v = torus_moment(t)
        elif dom in ("cylinder", "cone"):
            v = axial_moment(dom, t)
        elif dom == "sphere":
            # surface integral of x^a y^b z^c over the unit sphere
            if any(a % 2 for a in t):
                v = 0.0
            else:
                v = 2.0 * math.exp(sum(math.lgamma((a + 1) / 2) for a in t) - math.lgamma((sum(t) + 3) / 2))
        elif dom == "prism":
            # triangle in (x, y), interval [-1,1] in z
            v = 0.0 if t[2] % 2 else 2.0 / (t[2] + 1)
            v *= math.factorial(t[0]) * math.factorial(t[1]) / math.factorial(t[0] + t[1] + 2)
        elif dom == "disk":
            # integral of x^a y^b over the unit disk = Gamma((a+1)/2) Gamma((b+1)/2) / Gamma((a+b)/2 + 2) (0 if a or b is odd)
            if any(a % 2 for a in t):
                v = 0.0
            else:
                v = math.exp(sum(math.lgamma((a + 1) / 2) for a in t) - math.lgamma(sum(t) / 2 + 2))
        elif dom in GAUSSIAN:
            # integral of x^a exp(-x^2) over R is Gamma((a + 1) / 2) for even a and 0 for odd a
            v = 0.0 if any(a % 2 for a in t) else math.exp(sum(math.lgamma((a + 1) / 2) for a in t))
        elif dom in BOX:
            v = 1.0
            for a in t:
                v *= 0.0 if a % 2 else 2.0 / (a + 1)
        else:
            num = 1
            for a in t:
                num *= math.factorial(a)
            v = num / math.factorial(d + sum(t))
        vals.append(v)
    out = (np.array(exps, dtype=int), np.array(vals))
    _mono_cache[key] = out
    return out


def moment_residual(dom, p, X, W):
    """Largest absolute moment error over all monomials up to degree p, divided by the volume.

    The moments of the last two coordinates come from one matrix product per power of the first one,
    so the cost is dominated by BLAS instead of one array product per monomial.
    """
    exps, exact = monomials(dom, p)
    d = DIM[dom]
    # Consecutive powers need one multiplication per node, not a separate
    # general-purpose exponentiation for every degree. Store the rows
    # directly in the contiguous arrays used by the BLAS contractions.
    powers = []
    for c in range(d):
        power = np.empty((p + 1, len(X)), dtype=float)
        power[0] = 1.0
        for k in range(1, p + 1):
            np.multiply(power[k - 1], X[:, c], out=power[k])
        powers.append(power)
    if d == 1:
        got = powers[0] @ W
    elif d == 2:
        got = (powers[0] * W) @ powers[1].T
    elif d == 3:
        got = np.zeros((p + 1,) * 3)
        for i in range(p + 1):
            m = p - i + 1      # the other two exponents add up to at most p - i
            got[i, :m, :m] = (powers[1][:m] * (powers[0][i] * W)) @ powers[2][:m].T
    else:
        got = np.zeros((p + 1,) * 4)
        for i in range(p + 1):
            for j in range(p - i + 1):
                m = p - i - j + 1      # the last two exponents add up to at most p - i - j
                got[i, j, :m, :m] = (powers[2][:m] * (powers[0][i] * powers[1][j] * W)) @ powers[3][:m].T
    err = np.abs(got[tuple(exps.T)] - exact)
    if dom in GAUSSIAN:
        # the nodes reach about sqrt(2 p), so compare each monomial relative to the integral of |x|^a (the Gaussian moment)
        scale = np.exp(sum(np.vectorize(math.lgamma)((exps[:, c] + 1) / 2) for c in range(d)))
        return float(np.max(err / scale)) / VOL[dom]
    if dom == "torus":
        # |x|, |y| reach R + 1 = 3, so compare each monomial relative to its size (as tools/torus_proof.py does); without
        # this, round-off of the stored doubles alone exceeds the tolerance from about degree 12 on
        err = err / 3.0 ** (exps[:, 0] + exps[:, 1])
    return float(np.max(err)) / VOL[dom]


def margin(dom, X):
    """Distance of the nodes to the domain boundary (negative = outside)."""
    if dom in GAUSSIAN:
        return 1.0      # the domain is the whole space: every node is inside
    if dom == "pyramid":
        return float(min(pyramid.margin(*p) for p in X))
    if dom in ("ball", "hyperball"):
        # distance of the farthest node from the origin to the sphere (negative = outside the ball)
        return float(1.0 - np.sqrt((X * X).sum(1)).max())
    if dom in ("sphere", "sphere3"):
        # the nodes must lie on the unit sphere: 0 for a point on it, negative by its distance otherwise
        return -float(np.abs(np.sqrt((X * X).sum(1)) - 1.0).max())
    if dom == "shell":
        r = np.sqrt((X * X).sum(1))
        return float(min(1.0 - r.max(), r.min() - SHELL_R))
    if dom == "cylinder":
        return float(min(1.0 - np.hypot(X[:, 0], X[:, 1]).max(), (1.0 - np.abs(X[:, 2])).min()))
    if dom == "cone":
        rho = np.hypot(X[:, 0], X[:, 1])
        return float(min((X[:, 2] - rho).min(), (1.0 - X[:, 2]).min()))
    if dom == "torus":
        # the nodes must lie on the torus: 0 for a point on it, negative by the largest distance from the tube circle otherwise
        return -float(np.abs(np.sqrt((np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2) - TORUS_R) ** 2 + X[:, 2] ** 2) - 1.0).max())
    if dom == "prism":
        return float(min(np.c_[X[:, :2], 1 - X[:, :2].sum(1)].min(), (1 - np.abs(X[:, 2])).min()))
    if dom == "disk":
        return float(1.0 - np.sqrt((X * X).sum(1)).max())
    if dom in BOX:
        return float((1 - np.abs(X)).min())
    return float(np.c_[X, 1 - X.sum(1)].min())


def quality(minw, marg):
    q = "P" if minw > 0 else "N"
    q += "I" if marg >= -INSIDE_TOL else "O"
    return q


# ---------------------------------------------------------------- Gauss-Jacobi tables for the page

def gauss_jacobi(m, a):
    """Gauss-Jacobi nodes and weights for weight (1-x)^a on [-1,1] (Golub-Welsch)."""
    b = 0.0
    k = np.arange(m, dtype=float)
    diag = np.zeros(m)
    for i in range(m):
        den = (2 * i + a + b) * (2 * i + a + b + 2)
        diag[i] = (b * b - a * a) / den if den != 0 else (b - a) / (a + b + 2)
    off = np.zeros(max(m - 1, 0))
    for i in range(1, m):
        num = 4 * i * (i + a) * (i + b) * (i + a + b)
        den = (2 * i + a + b) ** 2 * (2 * i + a + b + 1) * (2 * i + a + b - 1)
        off[i - 1] = math.sqrt(num / den)
    J = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    x, V = np.linalg.eigh(J)
    mu0 = 2 ** (a + b + 1) * math.gamma(a + 1) * math.gamma(b + 1) / math.gamma(a + b + 2)
    w = mu0 * V[0, :] ** 2
    del k
    return [float(v) for v in x], [float(v) for v in w]


def max_degree(fams, lc=None):
    """Highest degree present in any rule file or literature count table (at least MIN_MAXN)."""
    m = MIN_MAXN
    for f in fams:
        for r in f["rules"]:
            if r["degree"] > m:
                m = r["degree"]
    if lc:
        for cols in lc.values():
            for c in cols:
                for idx, val in enumerate(c.get("arr") or [], 1):
                    if val is not None and idx > m:
                        m = idx
    return m


# formula rules that the page computes itself: family -> key of the page
FORMULA_FAMILIES = {"gauss_legendre": "gauss", "gauss_lobatto": "lob", "clenshaw_curtis": "cc", "newton_cotes": "nc"}


def stored_formula_degrees(fams):
    """{key: {domain: [degrees]}} of the stored formula rules; the page computes these rules and shows no others."""
    out = {key: {} for key in FORMULA_FAMILIES.values()}
    for f in fams:
        if f["id"] in FORMULA_FAMILIES:
            for r in f["rules"]:
                out[FORMULA_FAMILIES[f["id"]]].setdefault(r["domain"], set()).add(r["degree"])
    return {key: {d: sorted(v) for d, v in doms.items()} for key, doms in out.items()}


def stored_formula_interpolation(fams):
    """Interpolation metadata of exact stored formula rules (not products)."""
    return {key: {str(r["degree"]): r["interpolation"] for f in fams
                  if f["id"] == family for r in f["rules"]
                  if r["domain"] == "interval" and valid_interpolation(r.get("interpolation"))}
            for family, key in FORMULA_FAMILIES.items()}


def embedding_summary(rule):
    info = rule.get("embedding")
    if not isinstance(info, dict):
        return None
    from verify_embedding import valid_certificate
    result = {k: info[k] for k in ("degree", "points", "quality", "status") if k in info}
    if info.get("status") == "found":
        result["shared"] = len(info.get("weights", []))
        result["extra"] = len(info.get("extra_nodes", []))
        result["evaluations"] = rule["points"] + result["extra"]
    cert = info.get("certificate")
    result["certified"] = bool(info.get("status") == "found" and
                               isinstance(cert, dict) and cert.get("status") == "proven" and
                               valid_certificate(rule, path=rule.get("_path")))
    return result


class _SiteRuleMetadata:
    """One website-build snapshot, never part of the durable rule/proof cache.

    Rules and family declarations are stable during site rendering. Keep the
    compact summaries only; callers receive fresh containers for their payload.
    """
    def __init__(self):
        self._summaries = {}
        self._filters = {}

    def embedding(self, rule):
        key = id(rule)
        if key not in self._summaries:
            self._summaries[key] = embedding_summary(rule)
        summary = self._summaries[key]
        return dict(summary) if summary is not None else None

    def filters(self, rule, family):
        key = (id(rule), id(family))
        if key not in self._filters:
            summary = self.embedding(rule)
            self._filters[key] = rule_filter_properties(
                rule, family, _certified=bool(summary and summary["certified"]))
        return {k: list(v) if isinstance(v, list) else v
                for k, v in self._filters[key].items()}


def stored_formula_embedding(fams, *, _metadata=None):
    return {key: {str(r["degree"]): (_metadata.embedding(r) if _metadata else embedding_summary(r)) for f in fams
                  if f["id"] == family for r in f["rules"]
                  if r["domain"] == "interval" and isinstance(r.get("embedding"), dict)}
            for family, key in FORMULA_FAMILIES.items()}


def formula_filter_properties(fams):
    """The compact page omits fixed formula families, but retains their guarantees."""
    return {FORMULA_FAMILIES[f["id"]]: f["filter"] for f in fams
            if f["id"] in FORMULA_FAMILIES and "filter" in f}


def stored_legendre():
    """{m: [nodes, weights]} of the stored Gauss-Legendre rules of the interval, only the nodes x >= 0 in descending
    order (the rules are symmetric).  The page builds the Gauss products of all domains from them."""
    out = {}
    for path in glob.glob(os.path.join(domain_directory(RULES, "gauss_legendre", "interval"), "CA-*.json")):
        with open(path, encoding="utf8") as fh:
            # the middle node is stored as a tiny number such as 1e-187
            rows = [[0.0 if abs(x) < 1e-100 else x, w] for x, w in json.load(fh)["nodes"]]
        if any(a[0] != -b[0] or a[1] != b[1] for a, b in zip(rows, reversed(rows))):
            raise ValueError("%s: not symmetric" % rel(path))
        half = rows[len(rows) // 2:][::-1]
        out[len(rows)] = [[x for x, _ in half], [w for _, w in half]]
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- loading and checking

def load_json(path):
    try:
        with open(path, encoding="utf8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        err("%s: cannot read JSON (%s)" % (rel(path), e))
        return None


def gauss_legendre_residual(r, path, raw):
    """Rigorous residual bound of a Gauss product rule from its structure (tools/gauss_proof.py); the moment equations
    are not evaluated one by one.  A stored proof of exactly these numbers supplies the bound, otherwise it is computed."""
    pp = os.path.splitext(path)[0] + ".proof"
    if os.path.exists(pp):
        with open(pp, encoding="utf8") as fh:
            e = json.load(fh)
        if e.get("sha") == content_sha(raw) and e.get("ok_stored") and e.get("ok_exist"):
            return e["stored"]["res_bound"]
    from fractions import Fraction
    from gauss_proof import gauss_product_proof
    dec = Fraction
    stored, exist = gauss_product_proof(r["domain"], r["degree"], [[dec(repr(v)) for v in p] for p in r["nodes"]],
                                        [dec(repr(v)) for v in r["weights"]])
    return stored["res_bound"] if exist["proved"] else float("inf")


def load_newton_cotes():
    """Pack decimal tokens from ordinary rule files for the equidistant viewer."""
    table = {}
    for path in sorted(glob.glob(os.path.join(domain_directory(RULES, "newton_cotes", "interval"), "CA-*.json"))):
        with open(path, encoding="utf8") as fh:
            data = json.load(fh, parse_float=str, parse_int=str)
        rows = data["nodes"]
        n = len(rows)
        if n in table:
            raise ValueError(f"{path}: duplicate Newton-Cotes node count")
        if not ID_RE.fullmatch(data["id"]):
            raise ValueError(f"{path}: invalid Newton-Cotes id")
        table[n] = dict(w=[w for x, w in rows[:(n+1)//2]], x=[x for x, w in rows[:(n+1)//2]],
                        id=data["id"])
    return json.dumps(table, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


def newton_cotes_residual(raw, degree):
    """Same normalized monomial test, using decimal input before binary64 conversion."""
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        # High-order closed formulas cancel hundreds of decimal digits.
        ctx.prec = max(140, degree // 3 + 70)
        data = json.loads(raw, parse_float=Decimal)
        rows = data["nodes"]
        m = len(rows) - 1
        if not m or degree != (1 if m == 1 else m + 1):
            raise ValueError("inconsistent Newton-Cotes degree")
        for i, (x, w) in enumerate(rows):
            if abs(x - Decimal(2*i-m)/m) > Decimal("1e-110") or w != rows[m-i][1]:
                raise ValueError("invalid uniform grid or asymmetric weights")
        terms = [Decimal(w) for x, w in rows]
        worst = Decimal(0)
        for k in range(degree + 1):
            exact = Decimal(2)/(k+1) if k % 2 == 0 else 0
            worst = max(worst, abs(sum(terms) - exact))
            terms = [v*x for v, (x, w) in zip(terms, rows)]
        return float(worst / 2)


def valid_family_filter(spec):
    """Validate optional UI guarantees without changing rule acceptance."""
    if not isinstance(spec, dict):
        return False

    def geometry(value):
        return type(value) is int and 0 <= value <= 5

    def weights(value):
        return (isinstance(value, list) and all(w in ("positive", "equal", "theoretical") for w in value)
                and ("positive" in value or not value))

    if not geometry(spec.get("geometry")) or not weights(spec.get("weights")):
        return False
    if "embedded" in spec and type(spec["embedded"]) is not bool:
        return False
    for name, validator, extra in (("geometryByDomain", geometry, set()), ("weightsByDomain", weights, set()),
                                    ("productGeometry", geometry, {"default"}), ("geometryLimitByDomain", geometry, set())):
        overrides = spec.get(name, {})
        if not isinstance(overrides, dict) or any(
                k not in set(DOMAINS) | extra or not validator(v) for k, v in overrides.items()):
            return False
    return True


def load_families():
    fams = []
    tags = {}
    roles = {}
    for fid, fdir in family_directories(RULES):
        fp = os.path.join(fdir, "family.json")
        if not os.path.exists(fp):
            err("rules/%s: family.json missing" % fid)
            continue
        f = load_json(fp)
        if f is None:
            continue
        if not FAMILY_RE.match(fid):
            err("rules/%s: directory name may only contain letters, digits and _" % fid)
        if f.get("id") != fid:
            err("rules/%s/family.json: id must equal the directory name" % fid)
        for key in ("name", "short", "description"):
            v = f.get(key)
            if not isinstance(v, dict) or not v.get("en") or not v.get("de"):
                err("rules/%s/family.json: '%s' needs an English and a German text (en, de)" % (fid, key))
        if "tableOrder" in f and (type(f["tableOrder"]) is not int or f["tableOrder"] < 0):
            err("rules/%s/family.json: tableOrder must be a nonnegative integer" % fid)
        role = f.get("role", "own")
        f["role"] = role
        if role not in ROLES:
            err("rules/%s/family.json: role must be one of %s" % (fid, sorted(ROLES)))
        if role in ("pi", "po"):
            if role in roles:
                err("rules/%s/family.json: role '%s' already used by %s" % (fid, role, roles[role]))
            roles[role] = fid
        tag = f.get("tag", "")
        if not re.match(r"^[A-Za-z0-9]+$", tag):
            err("rules/%s/family.json: tag must be alphanumeric" % fid)
        if tag in tags and not share_family_tag(tag, fid, tags[tag][0]):
            err("rules/%s/family.json: tag %s already used by %s" % (fid, tag, tags[tag][0]))
        tags[tag] = (fid, role)
        q = f.get("quality")
        if q is not None and q not in QUALITIES:
            err("rules/%s/family.json: quality must be one of %s" % (fid, sorted(QUALITIES)))
        if "filter" in f and not valid_family_filter(f["filter"]):
            err("rules/%s/family.json: invalid quality filter metadata" % fid)
        f["references"] = f.get("references", [])
        f["rules"] = []
        fams.append(f)
    return fams


def _load_and_check_rule(task, *, keep_nodes=False):
    """Worker-safe rule loader and verifier: returns (rule_dict_or_None, error_messages)."""
    if len(task) == 7:
        fam_id, fam_tag, fam_quality, dom, fn, path, do_check = task
        require_proof = True
    else:
        fam_id, fam_tag, fam_quality, dom, fn, path, do_check, require_proof = task
    where = rel(path)
    try:
        with open(path, encoding="utf8") as fh:
            raw = fh.read()
        r = unpack_rule(json.loads(raw))
        if fam_id == "newton_cotes":
            if dom != "interval":
                raise ValueError("Newton-Cotes requires the interval")
            if do_check:
                r["_decimal_res"] = newton_cotes_residual(raw, r["degree"])
        if fam_id == "gauss_legendre" and do_check:
            r["_decimal_res"] = gauss_legendre_residual(r, path, raw)
    except Exception as e:  # noqa: BLE001
        return None, ["%s: cannot read JSON or not a Gauss product rule (%s)" % (where, e)]
    r["_path"] = path
    r["_sha"] = content_sha(raw)
    errs = []
    if do_check:
        errs = _check_rule_data(fam_id, fam_tag, fam_quality, dom, r, fn, require_proof=require_proof)
    if fam_id == "gauss_legendre" and not keep_nodes:
        # up to 132651 nodes per file and 1.7 million per domain: keep only the metadata in memory
        r["nodes"] = []
        r["weights"] = []
    return r, errs


def load_rules(fam, only=None):
    for dom, ddir in domain_directories(RULES, fam["id"]):
        if dom not in DOMAINS:
            err("%s: unknown domain directory (allowed: %s)" % (rel(ddir), ", ".join(DOMAINS)))
            continue
        for fn in sorted(os.listdir(ddir)):
            if not fn.endswith(".json") or fn == "family.json":
                continue
            path = os.path.join(ddir, fn)
            do_check = only is None or os.path.abspath(path) in only
            r, r_errs = _load_and_check_rule((fam["id"], fam.get("tag"), fam.get("quality"), dom, fn, path, do_check))
            for m in r_errs:
                err(m)
            if r is not None:
                fam["rules"].append(r)


def _run_load_tasks(fams, tasks, only, jobs):
    checked_count = sum(1 for _, t in tasks if t[6])
    if jobs is None or jobs <= 0:
        jobs = min(os.cpu_count() or 1, 8)
    jobs = max(1, min(jobs, len(tasks) or 1))
    results = [None] * len(tasks)
    if jobs > 1 and (checked_count >= 4 or len(tasks) >= 50):
        # Longest-processing-time-first (largest files first) avoids tail stragglers on 3D high-degree rules.
        order = sorted(range(len(tasks)), key=lambda i: (tasks[i][1][6], os.path.getsize(tasks[i][1][5])), reverse=True)
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
            for idx, res in zip(order, ex.map(_load_and_check_rule, [tasks[i][1] for i in order])):
                results[idx] = res
    else:
        current_group, group_start, group_count = None, 0, 0
        for idx, (fi, task) in enumerate(tasks):
            group = (fi, task[3])
            if only == set() and group != current_group:
                if current_group is not None:
                    print("  Loaded %s/%s: %d files in %.2fs" % (fams[current_group[0]]["id"], current_group[1], group_count, time.perf_counter() - group_start), flush=True)
                current_group, group_start, group_count = group, time.perf_counter(), 0
                print("  Loading %s/%s..." % (fams[fi]["id"], group[1]), flush=True)
            results[idx] = _load_and_check_rule(task)
            group_count += 1
        if current_group is not None:
            print("  Loaded %s/%s: %d files in %.2fs" % (fams[current_group[0]]["id"], current_group[1], group_count, time.perf_counter() - group_start), flush=True)
    return results


class LazyRule(dict):
    """Rule metadata from the cache; nodes and weights are read from the file when somebody asks for them."""

    def __missing__(self, key):
        if key not in ("nodes", "weights"):
            raise KeyError(key)
        with open(self["_path"], encoding="utf8") as fh:
            full = unpack_rule(json.loads(fh.read()))
        self["nodes"], self["weights"] = full["nodes"], full["weights"]
        return dict.__getitem__(self, key)


def rule_file_key(path):
    """Cache key of a rule file: hash of its bytes and of the code that turns it into the metadata."""
    with open(path, "rb") as fh:
        data = fh.read()
    h = hashlib.sha256(("loader-1:" + rule_io_version()).encode())
    h.update(data)
    return h.hexdigest()[:24]


def rule_io_version():
    with open(os.path.join(ROOT, "tools", "rule_io.py"), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


def rule_meta_path():
    return os.path.join(os.path.dirname(derived_cache_path()), "rules-meta.json")


def rule_meta_cache():
    return load_json(rule_meta_path()) if os.path.exists(rule_meta_path()) else {}


def save_rule_meta_cache(meta, keys, results, tasks):
    """Keep the metadata (without nodes, weights and the checkout path) of the rules that exist now."""
    out = {}
    for i, key in keys.items():
        r = results[i][0]
        if r is None:
            continue
        # Old metadata caches predate the quality filter. Compute its base
        # predicates once from the actual rule, then keep the compact result.
        # Never turn a lazy cache entry into a permanently hydrated rule.
        r.pop("_filter_base_v1", None)
        r.pop("_filter_base_v2", None)
        filter_key = "_filter_axial_v1" if r["domain"] in AXIAL_DOMAINS else "_filter_base_v3"
        if filter_key not in r:
            had_points = "nodes" in r
            r[filter_key] = rule_filter_base(r)
            if not had_points:
                r.pop("nodes", None)
                r.pop("weights", None)
        out[key] = {k: v for k, v in r.items() if k not in ("nodes", "weights", "_path")}
    os.makedirs(os.path.dirname(rule_meta_path()), exist_ok=True)
    with open(rule_meta_path(), "w", encoding="utf8") as fh:
        json.dump(out, fh, separators=(",", ":"))


def load_all_rules(fams, only=None, jobs=None, require_proof=True, changed_only=False):
    """Load and verify all rules across families, optionally in parallel using single-threaded spawned workers."""
    tasks = []
    for fi, fam in enumerate(fams):
        for dom, ddir in domain_directories(RULES, fam["id"]):
            if dom not in DOMAINS:
                err("%s: unknown domain directory (allowed: %s)" % (rel(ddir), ", ".join(DOMAINS)))
                continue
            for fn in sorted(os.listdir(ddir)):
                if not fn.endswith(".json") or fn == "family.json":
                    continue
                path = os.path.join(ddir, fn)
                do_check = only is None or os.path.abspath(path) in only
                if changed_only and not do_check:
                    # Unchanged rules are not verified in --changed mode; keep only id/domain/path for uniqueness checks.
                    fams[fi]["rules"].append({"id": os.path.splitext(fn)[0], "domain": dom, "_path": path})
                    continue
                tasks.append((fi, (fam["id"], fam.get("tag"), fam.get("quality"), dom, fn, path, do_check, require_proof)))
    results = [None] * len(tasks)
    site_cache = only == set() and not changed_only     # --site-only: nothing is verified, only metadata is needed
    meta, keys = {}, {}
    if site_cache:
        meta = rule_meta_cache()
        for i, (fi, t) in enumerate(tasks):
            if t[0] in ("gauss_legendre", "newton_cotes"):
                continue
            keys[i] = rule_file_key(t[5])
            if keys[i] in meta:
                results[i] = (LazyRule(meta[keys[i]] | {"_path": t[5]}), [])
    miss = [i for i in range(len(tasks)) if results[i] is None]
    for i, res in zip(miss, _run_load_tasks(fams, [tasks[i] for i in miss], only, jobs)):
        results[i] = res
    if site_cache:
        save_rule_meta_cache(meta, keys, results, tasks)
    print("Rule files: %d from cache, %d parsed" % (len(tasks) - len(miss), len(miss)), flush=True)
    for (fi, _), (r, r_errs) in zip(tasks, results):
        for m in r_errs:
            err(m)
        if r is not None:
            fams[fi]["rules"].append(r)


def _check_rule_data(fam_id, fam_tag, fam_quality, dom, r, fn, require_proof=True):
    errs = []
    where = rel(r["_path"])
    rid = r.get("id", "")
    if fn != rid + ".json":
        errs.append("%s: file name must be <id>.json (id is '%s')" % (where, rid))
    m = ID_RE.match(rid)
    if not m:
        errs.append("%s: id '%s' does not match CA-<domain>-<degree 2 digits>-<points>-<quality>-<tag>[-a]" % (where, rid))
        return errs
    if fam_id == "minimal_fully_symmetric" and dom == "interval":
        errs.append("%s: use Gauss–Legendre for the interval instead of %s" % (where, fam_tag))
    if r.get("family") != fam_id:
        errs.append("%s: family must be '%s'" % (where, fam_id))
    if r.get("domain") != dom:
        errs.append("%s: domain must be '%s' (directory)" % (where, dom))
    if r.get("interpolation") is not None and not valid_interpolation(r["interpolation"]):
        errs.append("%s: interpolation needs a nonnegative integer degree and finite condition >= 1" % where)
    d = DIM[dom]
    nodes = r.get("nodes")
    weights = r.get("weights")
    if not isinstance(nodes, list) or not isinstance(weights, list) or len(nodes) != len(weights) or not nodes:
        errs.append("%s: nodes and weights must be non-empty lists of equal length" % where)
        return errs
    if any(not isinstance(p, list) or len(p) != d for p in nodes):
        errs.append("%s: every node needs %d coordinates" % (where, d))
        return errs
    X = np.array(nodes, dtype=float)
    W = np.array(weights, dtype=float)
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(W)):
        errs.append("%s: non-finite numbers" % where)
        return errs
    n = r.get("degree")
    if not isinstance(n, int) or n < 1:
        errs.append("%s: degree must be a positive integer" % where)
        return errs
    if r.get("points") != len(W):
        errs.append("%s: points=%s but %d nodes stored" % (where, r.get("points"), len(W)))
    if m.group(1) != SYM[dom] or int(m.group(2)) != n or int(m.group(3)) != len(W) or not compatible_family_tag(fam_id, m.group(4), m.group(5), fam_tag):
        errs.append("%s: id does not agree with domain/degree/points/family tag" % where)
    res = r["_decimal_res"] if fam_id in ("newton_cotes", "gauss_legendre") else moment_residual(dom, n, X, W)
    marg = margin(dom, X)
    minw = float(W.min())
    q = quality(minw, marg)
    r["_res"] = res
    r["_margin"] = marg
    r["_minw"] = minw
    r["_q"] = q
    if res > RES_TOL:
        errs.append("%s: moment residual %.2e exceeds %.0e (rule is not exact to degree %d)" % (where, res, RES_TOL, n))
    if r.get("quality") != q:
        errs.append("%s: stored quality %s but the data give %s" % (where, r.get("quality"), q))
    if m.group(4) != q:
        errs.append("%s: quality in the id is %s but the data give %s" % (where, m.group(4), q))
    if fam_quality and q != fam_quality:
        errs.append("%s: family %s holds %s rules, this rule is %s" % (where, fam_id, fam_quality, q))
    if r.get("embedding") is not None or fam_id in ("embedded", "symmetric_embedded"):
        from embedding import validate
        from verify_embedding import valid_certificate
        errs.extend("%s: %s" % (where, e) for e in validate(r))
        info = r.get("embedding") or {}
        if fam_id in ("embedded", "symmetric_embedded") and (not isinstance(info, dict) or info.get("status") != "found"):
            errs.append("%s: embedded family requires a smaller lower-degree rule sharing at least one node" % where)
        if require_proof and fam_id in ("embedded", "symmetric_embedded") and not valid_certificate(r, path=r["_path"]):
            errs.append("%s: missing verified shared-node embedding certificate" % where)
        cert = info.get("certificate") if isinstance(info, dict) else None
        if cert is not None and not isinstance(cert, dict):
            errs.append("%s: malformed shared-node certificate" % where)
        if require_proof and isinstance(cert, dict) and cert.get("status") == "proven" and not valid_certificate(r, path=r["_path"]):
            errs.append("%s: invalid shared-node embedding certificate" % where)
        if fam_id == "symmetric_embedded":
            from symmetric_embedding import symmetric_embedding_errors
            errs.extend("%s: %s" % (where, e) for e in symmetric_embedding_errors(r))
    if fam_id in ("interpolation", "symmetric_interpolation"):
        from add_interpolation import interpolation_metrics, memory_budget, space_dimension, Unavailable
        try:
            info = interpolation_metrics(dom, X, memory_budget())
            if len(W) != space_dimension(dom, n) or info["degree"] != n:
                errs.append("%s: interpolatory rule requires exactly dim(P_n) unisolvent nodes" % where)
            elif not valid_interpolation(r.get("interpolation")) or r["interpolation"]["degree"] != n:
                errs.append("%s: missing interpolation degree and condition" % where)
        except (ValueError, Unavailable, np.linalg.LinAlgError) as exc:
            errs.append("%s: interpolation rank check failed: %s" % (where, exc))
    if fam_id in ("theoretical_weights", "symmetric_theoretical_weights"):
        dev = theoretical_weight_deviation(dom, X, W)
        if dev is None:
            errs.append("%s: theoretical_weights has no theoretical weights on the domain %s" % (where, dom))
        elif dev > THEO_WEIGHT_TOL:
            errs.append("%s: weights differ from the theoretical weights by %.2e (relative to the largest weight, limit %.0e)" % (where, dev, THEO_WEIGHT_TOL))
    if fam_id in ("equal_weights", "symmetric_equal_weights"):
        if float(W.max() - W.min()) > 1e-15 * float(W.max()):
            errs.append("%s: %s requires exactly equal weights (spread %.1e)" % (where, fam_id, float(W.max() - W.min())))
    if fam_id in ("symmetric_equal_weights", "symmetric_theoretical_weights", "symmetric_embedded", "symmetric_interpolation",
                  "symmetric_pointcount_for_degree_n_PO", "symmetric_pointcount_for_degree_n_NI", "symmetric_pointcount_for_degree_n_NO"):
        r.pop("_symkey", None)
        r.pop("_symorder", None)
        if not best_symmetric_rule(r):
            errs.append("%s: %s requires full atlas symmetry" % (where, fam_id))
    if fam_id in ("boundary_collocated", "boundary_collocated_recursive"):
        if marg > INSIDE_TOL:
            errs.append("%s: boundary_collocated requires at least one node on the domain boundary (margin %.2e > %.0e)"
                        % (where, marg, INSIDE_TOL))
        if not require_proof:
            key = rule_symmetry_key(r)
            if not best_symmetric_rule(r):
                errs.append("%s: %s requires full symmetry, computed %s" % (where, fam_id, key))
    if fam_id == "boundary_collocated" and dom == "pyramid":
        if not boundary_check.is_boundary_collocated(dom, X, W, n, rule_symmetry_key(r)):
            errs.append("%s: pyramid boundary collocation requires positive quadrature on all five faces" % where)
    if fam_id == "boundary_collocated_recursive":
        Xr, Wr = np.array(r["nodes"], dtype=float), np.array(r["weights"], dtype=float)
        sym_key = rule_symmetry_key(r)
        if not boundary_check.is_boundary_collocated(r["domain"], Xr, Wr, r["degree"], sym_key):
            errs.append("%s: boundary_collocated_recursive requires the criteria of boundary_collocated (positive weights, a positive "
                        "rule of the volume degree on every facet, see tools/boundary_check.py)" % where)
        elif r["domain"] in ("cube", "tetra", "tesseract", "pentatope"):
            if not boundary_check.is_recursive(r["domain"], Xr, Wr, r["degree"], sym_key):
                errs.append("%s: boundary_collocated_recursive requires the corner nodes and positive Gauss-Lobatto rules on the edges "
                            "of every face (boundary_check.is_recursive)" % where)
        elif not boundary_check.has_corners(r["domain"], Xr):
            errs.append("%s: boundary_collocated_recursive requires the corner nodes (Gauss-Lobatto edges)" % where)
    if require_proof:
        key = rule_symmetry_key(r)
        if fam_id == "minimal_fully_symmetric":
            if not best_symmetric_rule(r):
                requirement = ("axial D2 symmetry with the required horizontal reflection" if dom in AXIAL_DOMAINS else
                               "even dihedral symmetry D2 or stronger" if dom in ("disk", "plane_gauss") else "full symmetry")
                errs.append("%s: %s requires %s, computed %s" % (where, fam_id, requirement, key))
        elif fam_id in ("boundary_collocated", "boundary_collocated_recursive") and not best_symmetric_rule(r):
            errs.append("%s: %s requires full symmetry, computed %s" % (where, fam_id, key))
        if r.get("symmetry") != key:
            errs.append("%s: field symmetry is %s but the nodes and weights have the symmetry %s; run python tools/set_symmetry.py %s"
                        % (where, json.dumps(r.get("symmetry")), json.dumps(key), where))
    if "certificate" in r:
        errs.append("%s: the floating-point check is not a proof; store it as \"numerical_check\", not \"certificate\"" % where)
    if require_proof and r.get("status") != "proven":
        errs.append("%s: status must be \"proven\" (every rule needs an interval proof, see CONTRIBUTING.md)" % where)
    return errs


THEO_WEIGHT_TOL = 1e-13


def theoretical_weight_deviation(dom, X, W):
    """Largest |w_i - W rho(x_i) / sum_j rho(x_j)| / max w of the rule (the same density as theoWeight on the page:
    prod sqrt(1 - x^2) on interval, square, cube and tesseract, sqrt(prod lambda) on triangle, tetrahedron and pentatope,
    sqrt(1 - x^2 - y^2) on the disk,
    sqrt(z ((1-z)^2 - x^2) ((1-z)^2 - y^2)) on the pyramid, sqrt(1 - r^2) on disk, ball and hyperball,
    sqrt((1-r)(r-1/2)) on the shell, sqrt((1-x^2-y^2)(1-z^2)) on the cylinder, sqrt((z^2-x^2-y^2)(1-z)) on the cone;
    constant on the closed surfaces sphere, torus and sphere3)."""
    if dom in GAUSSIAN:
        return math.inf        # no theoretical weight is defined for the Gaussian weight function
    if dom in ("sphere", "torus", "sphere3"):
        rho = np.ones(len(X))
    elif dom in ("disk", "ball", "hyperball"):
        # sqrt(1 - r^2): uniform nodes on the hemisphere over the ball, the analogue of the box densities.
        rho = np.sqrt(np.maximum(1 - (X * X).sum(axis=1), 0))
    elif dom == "shell":
        r = np.linalg.norm(X, axis=1)
        rho = np.sqrt(np.maximum((1 - r) * (r - SHELL_R), 0))
    elif dom == "cylinder":
        rho = np.sqrt(np.maximum(1 - (X[:, :2] ** 2).sum(axis=1), 0) * np.maximum(1 - X[:, 2] ** 2, 0))
    elif dom == "cone":
        rho = np.sqrt(np.maximum(X[:, 2] ** 2 - (X[:, :2] ** 2).sum(axis=1), 0) * np.maximum(1 - X[:, 2], 0))
    elif dom == "pyramid":
        t = 1.0 - X[:, 2]
        rho = np.sqrt(np.maximum(X[:, 2] * (t * t - X[:, 0] ** 2) * (t * t - X[:, 1] ** 2), 0.0))
    elif dom == "prism":
        lam = np.c_[1.0 - X[:, :2].sum(axis=1), X[:, :2]]
        rho = np.sqrt(np.prod(np.maximum(lam, 0.0), axis=1)) * np.sqrt(np.maximum(1.0 - X[:, 2] ** 2, 0.0))
    elif dom in BOX:
        rho = np.prod(np.sqrt(np.maximum(1.0 - X * X, 0.0)), axis=1)
    else:
        lam = np.concatenate([1.0 - X.sum(axis=1, keepdims=True), X], axis=1)
        rho = np.sqrt(np.prod(np.maximum(lam, 0.0), axis=1))
    if not rho.any():
        return math.inf
    theo = W.sum() * rho / rho.sum()
    return float(np.max(np.abs(W - theo)) / np.max(W))


def check_rule(fam, dom, r, fn):
    for msg in _check_rule_data(fam["id"], fam.get("tag"), fam.get("quality"), dom, r, fn):
        err(msg)


def attach_interval_proofs(fams, only=None, for_site=False):
    """Result of tools/verify_rigorous.py for rule files that are unchanged since; the proof of a rule is the
    file next to it with the extension .proof instead of .json."""
    for f in fams:
        for r in f["rules"]:
            if only is not None and os.path.abspath(r["_path"]) not in only:
                continue   # --changed: rules this change does not touch are not checked here
            pp = os.path.splitext(r["_path"])[0] + ".proof"
            e = load_json(pp) if os.path.exists(pp) else None
            if e and e.get("sha") == r["_sha"]:
                ex = e["exist"]
                if for_site:
                    stored = e.get("stored", {})
                    for key in ("res_bound", "minw_exact", "margin_exact"):
                        value = stored.get(key)
                        if not isinstance(value, (int, float)) or not math.isfinite(value):
                            err("%s: missing or invalid proof field %s" % (rel(r["_path"]), key))
                    r["_proof_res"] = stored.get("res_bound")
                    r["_minw"] = stored.get("minw_exact")
                    r["_margin"] = stored.get("margin_exact")
                    r["_q"] = r.get("quality")
                r["_iv"] = {"ok": bool(e.get("ok_stored") and e.get("ok_exist")), "d": ex.get("dist"),
                            "q": ex.get("quality_proved"), "m": ex.get("mode")}
            else:
                r["_iv"] = None
            iv = r["_iv"]
            if iv is None:
                err("%s: no interval proof for these numbers (%s); run "
                    "python tools/verify_rigorous.py --strict --save %s" % (rel(r["_path"]), rel(pp), rel(r["_path"])))
            elif not iv["ok"] or iv["q"] != r.get("quality"):
                err("%s: the interval proof does not prove the stored quality %s (proved: %s)" % (rel(r["_path"]), r.get("quality"), iv["q"]))
    for pp in map(str, rule_files(RULES, ".proof")):
        if not os.path.exists(os.path.splitext(pp)[0] + ".json"):
            err("%s: proof without a rule file" % rel(pp))


def iv_text(iv, t):
    """Text of the interval proof for a rule page."""
    if not iv:
        return t["rpIvNone"]
    if not iv["ok"]:
        return t["rpIvNo"]
    m = iv["m"] or ""
    mode = t["ivSym"].replace("{g}", m[3:]) if m.startswith("sym") else t["ivFull"]
    if m == "rational-grid":
        mode = t["ivGrid"]
    return t["rpIvOk"].replace("{q}", iv["q"]).replace("{d}", "%.1e" % iv["d"]).replace("{m}", mode)


def check_unique(fams):
    seen = {}
    for f in fams:
        for r in f["rules"]:
            identity = negative_name_variants(r["id"], f.get("id"))[0]
            if identity in seen:
                err("%s: id %s also used in %s" % (rel(r["_path"]), r["id"], seen[identity]))
            seen[identity] = rel(r["_path"])


def changed_rule_paths(base):
    """Absolute paths of the rule files this change adds or modifies against `base`
    (committed, staged, unstaged and new untracked files), including rules whose .proof changed."""
    paths = set()
    try:
        out = subprocess.run(["git", "diff", "--name-status", base, "--", "rules"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            parts = line.split("\t")
            status, relpath = parts[0][:1], parts[-1]
            if status in ("A", "M", "R", "C") and relpath.endswith(".json"):
                paths.add(os.path.abspath(os.path.join(ROOT, relpath)))
            elif relpath.endswith(".proof"):
                rule_p = os.path.abspath(os.path.join(ROOT, relpath[:-len(".proof")] + ".json"))
                if os.path.exists(rule_p):
                    paths.add(rule_p)
        new = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", "rules"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        for line in new.splitlines():
            if line.endswith(".json"):
                paths.add(os.path.abspath(os.path.join(ROOT, line)))
            elif line.endswith(".proof"):
                rule_p = os.path.abspath(os.path.join(ROOT, line[:-len(".proof")] + ".json"))
                if os.path.exists(rule_p):
                    paths.add(rule_p)
    except Exception as e:  # noqa: BLE001
        err("cannot determine the changed rules against %s (%s)" % (base, e))
    return {p for p in paths if os.path.basename(p) != "family.json"}


def check_references():
    """content/references.json must be sorted by year (undated entries last); the numbers n are unique positive integers (they need not ascend)."""
    refs = load_json(os.path.join(ROOT, "content", "references.json"))
    numbers = [r["n"] for r in refs]
    if len(set(numbers)) != len(numbers) or any(not isinstance(n, int) or n < 1 for n in numbers):
        err("content/references.json: the numbers n must be unique positive integers")
    keys = []
    for r in refs:
        year = str(r.get("y", "")).strip()
        keys.append((0, int(year)) if year.isdigit() else (1, 0))
    if keys != sorted(keys):
        err("content/references.json is not sorted by year (undated entries last); run python tools/sort_references.py")


LANGS = ("en", "de", "ru", "zh")      # website languages; English is the source of all translations
TRANSLATED = LANGS[1:]
LENIENT = ("ru", "zh")                # missing or outdated texts only warn and show the English text, so pull requests that change English texts do not have to translate them
LANG_DIRS = {"en": "", "de": "de/", "ru": "ru/", "zh": "zh/"}   # path prefix of the page of each language
DOC_HASH_RE = r"<!-- source: en/documentation.html source_hash: ([0-9a-f]+) -->\n"


def check_i18n(strict):
    """Return (texts, docs, stale): texts[lang] and docs[lang] for every language, stale[lang] if the documentation is outdated."""
    en = load_json(os.path.join(ROOT, "i18n", "en.json")) or {}
    with open(os.path.join(ROOT, "content", "en", "documentation.html"), encoding="utf8") as fh:
        doc_en = fh.read()
    texts, docs, stale = {"en": en}, {"en": doc_en}, {"en": False}
    for lang in TRANSLATED:
        tr = load_json(os.path.join(ROOT, "i18n", lang + ".json")) or {}
        src = tr.get("_source", {})
        for k in en:
            if k not in tr:
                msg = "i18n/%s.json: key '%s' missing (English: %s)" % (lang, k, str(en[k])[:60])
                if lang in LENIENT:
                    warn(msg)
                else:
                    err(msg)
            elif src.get(k) != sha(json.dumps(en[k], ensure_ascii=False, sort_keys=True)):
                msg = "i18n/%s.json: key '%s' may be stale, the English text changed (update the text and _source hash)" % (lang, k)
                if strict and lang not in LENIENT:
                    err(msg)
                else:
                    warn(msg)
        for k in tr:
            if k != "_source" and k not in en:
                warn("i18n/%s.json: key '%s' has no English source" % (lang, k))
        with open(os.path.join(ROOT, "content", lang, "documentation.html"), encoding="utf8") as fh:
            doc = fh.read()
        mm = re.match(DOC_HASH_RE, doc)
        if not mm:
            err("content/%s/documentation.html: first line must be the source_hash comment" % lang)
        elif mm.group(1) != sha(doc_en):
            msg = "content/%s/documentation.html: English documentation changed (source_hash %s, now %s)" % (lang, mm.group(1), sha(doc_en))
            if strict and lang not in LENIENT:
                err(msg)
            else:
                warn(msg)
        stale[lang] = bool(mm) and mm.group(1) != sha(doc_en)
        docs[lang] = doc[mm.end():] if mm else doc
        texts[lang] = {k: v for k, v in tr.items() if k != "_source"}
        if lang in LENIENT:
            for k in en:
                texts[lang].setdefault(k, en[k])
    return texts, docs, stale


def sync_hashes(lang):
    """Mark every text of one language as translated from the current English text. Run only after checking the translation."""
    en = load_json(os.path.join(ROOT, "i18n", "en.json"))
    with open(os.path.join(ROOT, "content", "en", "documentation.html"), encoding="utf8") as fh:
        doc_en = fh.read()
    for lang in [lang]:
        dp = os.path.join(ROOT, "i18n", lang + ".json")
        tr = load_json(dp)
        tr["_source"] = {k: sha(json.dumps(en[k], ensure_ascii=False, sort_keys=True)) for k in en if k in tr}
        out = {"_source": tr.pop("_source")}
        out.update(tr)
        with open(dp, "w", encoding="utf8") as fh:
            fh.write(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
        pp = os.path.join(ROOT, "content", lang, "documentation.html")
        with open(pp, encoding="utf8") as fh:
            doc = fh.read()
        doc = re.sub("^" + DOC_HASH_RE, "", doc)
        with open(pp, "w", encoding="utf8") as fh:
            fh.write("<!-- source: en/documentation.html source_hash: %s -->\n" % sha(doc_en) + doc)
    print("%s source hashes updated" % lang)


# ---------------------------------------------------------------- best known

def best_known(fams):
    """best[(dom, n, kind)] = smallest node count over rules with degree >= n (kind PI or PO)."""
    best = {}
    for f in fams:
        for r in f["rules"]:
            q = r["_q"]
            kinds = []
            if q == "PI":
                kinds = ["PI", "PO"]
            elif q == "PO":
                kinds = ["PO"]
            for kind in kinds:
                for n in range(1, r["degree"] + 1):
                    key = (r["domain"], n, kind)
                    if key not in best or r["points"] < best[key][0]:
                        best[key] = (r["points"], r["id"])
    return best


# ---------------------------------------------------------------- symmetry group of a rule



# ---------------------------------------------------------------- site

def rule_url(r, lang="en"):
    """Link to the exact source JSON instead of generating a rule detail page."""
    ref = os.environ.get("GITHUB_SHA") or "main"
    path = r.get("_path") or str(rule_file(RULES, r["family"], r["domain"], r["id"] + ".json"))
    return "%s/blob/%s/%s" % (REPO_URL, urllib.parse.quote(ref, safe=""),
                            urllib.parse.quote(rel(path), safe="/"))


LOW_DEG = 30   # rules up to this degree of all families share one chunk, higher degrees get one chunk per family


def pts_chunk_key(dom, fam_id, deg):
    """Chunk of the lazily loaded point data; the page derives the same key (site_template/index.html, ptsKey)."""
    return "%s~%s" % (dom, "low" if deg <= LOW_DEG else fam_id)


def pts_file_name(key):
    dom, chunk = key.split("~", 1)
    return "pts-%s-%s.json.gz" % (dom, chunk)


def pts_file_url(key, digest):
    """Stable deployment path with a version-specific browser cache key."""
    return "%s?v=%s" % (pts_file_name(key), digest)


_BLOBS_USED = set()
_CODE_VERSION = []


def code_version():
    """Hash of this file: any change of the build code invalidates the cached blobs (slower, never wrong)."""
    if not _CODE_VERSION:
        with open(os.path.abspath(__file__), "rb") as fh:
            _CODE_VERSION.append(hashlib.sha256(fh.read()).hexdigest()[:12])
    return _CODE_VERSION[0]


def blob_dir():
    return os.path.join(os.path.dirname(derived_cache_path()), "blobs")


def input_key(*parts, version=None):
    h = hashlib.sha256((code_version() if version is None else version).encode())
    for p in parts:
        h.update(b"\0")
        h.update(p if isinstance(p, bytes) else str(p).encode("utf8"))
    return h.hexdigest()[:32]


def cached_blob(key, make):
    """Bytes produced by make(), cached on disk by an input key (hash of everything the bytes depend on)."""
    path = os.path.join(blob_dir(), key)
    _BLOBS_USED.add(key)
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except OSError:
        pass
    data = make()
    os.makedirs(blob_dir(), exist_ok=True)
    with open(path + ".tmp", "wb") as fh:
        fh.write(data)
    os.replace(path + ".tmp", path)
    return data


def prune_blobs():
    """Remove blobs no rule needs any more, so the cache does not grow."""
    try:
        for name in os.listdir(blob_dir()):
            if name not in _BLOBS_USED and not name.endswith(".tmp"):
                os.remove(os.path.join(blob_dir(), name))
    except OSError:
        pass


def rule_sha(r):
    return r.get("_sha") or hashlib.sha256(json.dumps([r["id"], r["nodes"], r["weights"]]).encode()).hexdigest()


@lru_cache(maxsize=1)
def point_format_version(low_degree):
    """Fingerprint only code that can change the point-chunk bytes.

    The exact per-rule decimal hash and sorted IDs remain the data inputs.
    Presentation edits, such as a new domain order, do not change these
    bytes. Keep the loader, rule parser, chunk partition, serializer and
    runtime representation in the version; fail conservatively if source
    is unavailable. This is a site cache, never a proof cache.
    """
    digest = hashlib.sha256(b"point-format-v2")
    try:
        for dependency in (point_format_version.__wrapped__, input_key, pts_files,
                           pts_chunk_key, rule_sha, _load_and_check_rule, LazyRule):
            digest.update(inspect.getsource(dependency).encode("utf8"))
        with open(inspect.getfile(unpack_rule), "rb") as fh:
            digest.update(fh.read())
    except (OSError, TypeError):
        return code_version()
    digest.update(repr((low_degree, sys.version_info[:3], zlib.ZLIB_RUNTIME_VERSION)).encode())
    return digest.hexdigest()


def pts_files(fams):
    """Point chunks: {key ('domain~low' or 'domain~family'): (version, gzip bytes)}.
    The input hash versions the cache URL and the payload, so old pages can detect a
    deployment change without relying on historical content-hashed filenames."""
    by_key = {}
    for f in fams:
        for r in f["rules"]:
            by_key.setdefault(pts_chunk_key(r["domain"], f["id"], r["degree"]), []).append(r)
    out = {}
    for key in sorted(by_key):
        rules = sorted(by_key[key], key=lambda r: r["id"])
        # Keep the lower weights and lower-only points in the same lazy chunk.
        # The upper proof hash intentionally ignores embedding metadata, so hash
        # the actual companion data separately to invalidate this display cache.
        embedded = {}
        for r in rules:
            info = r.get("embedding") or {}
            if info.get("status") == "found" and (info.get("certificate") or {}).get("status") == "proven":
                embedded[r["id"]] = {"weights": info["weights"], "extra_nodes": info.get("extra_nodes", [])}
        lower_key = json.dumps(embedded, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        ck = input_key("pts", key, *[r["id"] + ":" + rule_sha(r) for r in rules], lower_key,
                       version=point_format_version(LOW_DEG))

        def make(rules=rules, version=ck, embedded=embedded):
            points = {r["id"]: [list(p) + [w] for p, w in zip(r["nodes"], r["weights"])] for r in rules}
            data = {"version": version, "points": points}
            if embedded:
                data["embedded"] = embedded
            raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            return gzip.compress(raw.encode("utf8"), compresslevel=6, mtime=0)
        out[key] = (ck, cached_blob(ck, make))
    return out


def write_pts_files(pts):
    """Write one deployed file per stable chunk path; queries are only URLs."""
    directory = os.path.join(SITE, "data")
    os.makedirs(directory, exist_ok=True)
    for key, (_, packed) in pts.items():
        with open(os.path.join(directory, pts_file_name(key)), "wb") as fh:
            fh.write(packed)


def family_text(f, key, lang):
    """Family texts exist in English and German; the other languages show the English text (the page does the same)."""
    return f[key].get(lang) or f[key]["en"]


def boundary_flags(dom, nodes, weights, degree, symmetry):
    """(bc, rec) criteria of boundary_collocated (and, in 3D, boundary_collocated_recursive), see tools/boundary_check.py."""
    flags = boundary_check.flags_without_nodes(dom, symmetry)
    if flags is not None:
        return flags
    Xr, Wr = np.array(nodes, dtype=float), np.array(weights, dtype=float)
    return boundary_check.boundary_flags(dom, Xr, Wr, degree, symmetry)


def rule_boundary_flags(r):
    """Check cheap domain/symmetry conditions before requesting lazy nodes."""
    dom, symmetry = r["domain"], r.get("symmetry")
    flags = boundary_check.flags_without_nodes(dom, symmetry)
    if flags is not None:
        return flags
    return boundary_flags(dom, r["nodes"], r["weights"], r["degree"], symmetry)


def _boundary_flags_job(args):
    return boundary_flags(*args)


def derived_cache_path():
    return os.path.join(os.environ.get("ATLAS_CACHE_DIR") or os.path.join(ROOT, ".cache", "atlas"), "derived.json")


def precompute_derived(fams, jobs=None):
    """Per-rule results that need minutes for large rules (facet NNLS of boundary_check) are cached by content hash:
    key = hash of the rule file + hash of tools/boundary_check.py. Only new or changed rules are computed (in parallel);
    CI keeps .cache/atlas between runs (actions/cache). The cache only holds derived flags, never rule data."""
    path = derived_cache_path()
    try:
        cache = load_json(path) or {}
    except (OSError, ValueError):
        cache = {}
    with open(os.path.join(ROOT, "tools", "boundary_check.py"), "rb") as fh:
        version = hashlib.sha256(fh.read()).hexdigest()[:8]
    started = time.perf_counter()
    todo, used = [], set()
    cheap = 0
    for f in fams:
        for r in f["rules"]:
            key = "%s:%s" % (r["_sha"], version)
            if key in used:
                continue
            used.add(key)
            if key in cache:
                continue
            flags = boundary_check.flags_without_nodes(r["domain"], r.get("symmetry"))
            if flags is not None:
                cache[key] = list(flags)
                cheap += 1
            else:
                todo.append((key, r))
    if todo:
        jobs = jobs or min(len(todo), os.cpu_count() or 1)
        args = [(r["domain"], r["nodes"], r["weights"], r["degree"], r.get("symmetry")) for _, r in todo]
        if jobs > 1:
            ctx = multiprocessing.get_context("fork") if "fork" in multiprocessing.get_all_start_methods() else None
            with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
                results = list(ex.map(_boundary_flags_job, args, chunksize=1))
        else:
            results = [_boundary_flags_job(a) for a in args]
        for (key, _), res in zip(todo, results):
            cache[key] = list(res)
    for f in fams:
        for r in f["rules"]:
            r["_bc"], r["_rec"] = cache["%s:%s" % (r["_sha"], version)]
    computed = cheap + len(todo)
    print("Derived rule data: %d cached, %d computed in %.2fs (%d without nodes)" %
          (len(used) - computed, computed, time.perf_counter() - started, cheap), flush=True)
    cache = {k: v for k, v in cache.items() if k in used}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as fh:
        json.dump(cache, fh, separators=(",", ":"), sort_keys=True)


def valid_interpolation(info):
    """Both interpolation degree and finite condition number are stored together."""
    return (isinstance(info, dict)
            and type(info.get("degree")) is int and info["degree"] >= 0
            and type(info.get("condition")) in (int, float)
            and math.isfinite(info["condition"]) and info["condition"] >= 1)


def rule_filter_base(rule):
    """Geometry capability and independent weight predicates for the website.

    The same closed-domain quality, finite disk symmetry convention and
    equal/theoretical-weight tolerances as the existing family checks are used.
    Boundary collocation is added separately from the cached facet tests.
    """
    quality = rule.get("_q", rule.get("quality", "NO"))
    geometry = int(quality.endswith("I"))
    if geometry and rule.get("symmetry"):
        # Stored/proven symmetry has already been checked; avoid recomputing it.
        # LazyRule only hydrates on __getitem__, not when copied into dict.
        # The disk centre exception requires its actual point coordinates.
        symmetry_rule = {"domain": rule["domain"], "_symkey": rule["symmetry"]}
        if rule["domain"] in ("disk", "plane_gauss") or rule["domain"] in AXIAL_DOMAINS:
            symmetry_rule["nodes"] = rule["nodes"]
        if rule["domain"] in AXIAL_DOMAINS:
            symmetry_rule["weights"] = rule["weights"]
        if best_symmetric_rule(symmetry_rule):
            geometry = 2
    weights = []
    if quality.startswith("P"):
        weights.append("positive")
        w = np.asarray(rule["weights"], dtype=float)
        if np.ptp(w) <= 1e-15 * w.max():
            weights.append("equal")
        if geometry >= 1:
            x = np.asarray(rule["nodes"], dtype=float)
            # In 1D the facets are the two endpoints. The family-specific
            # multidimensional checker intentionally returns None for this case.
            if geometry >= 2 and rule["domain"] == "interval" and (                    np.any(np.abs(x[:, 0] + 1) <= INSIDE_TOL) and                    np.any(np.abs(x[:, 0] - 1) <= INSIDE_TOL)):
                geometry = 5
            with np.errstate(divide="ignore", invalid="ignore"):
                deviation = theoretical_weight_deviation(rule["domain"], x, w)
            if np.isfinite(deviation) and deviation <= THEO_WEIGHT_TOL:
                weights.append("theoretical")
    return {"geometry": geometry, "weights": weights}


def rule_filter_properties(rule, family=None, *, _certified=None):
    """Use compact cache predicates and add the independently cached facet flag."""
    filter_key = "_filter_axial_v1" if rule["domain"] in AXIAL_DOMAINS else "_filter_base_v3"
    base = rule.get(filter_key)
    if base is None:
        base = rule_filter_base(rule)
    geometry = 5 if base["geometry"] == 4 else base["geometry"]
    # The metric alone is not a declaration of interpolation purpose.
    # Only the source family guarantee or its explicit literature bucket is.
    spec = (family or {}).get("filter") or {}
    declared = spec.get("geometryByDomain", {}).get(rule["domain"], spec.get("geometry")) == 4
    path = rule.get("_path")
    if geometry >= 1 and (declared or (path and os.path.basename(os.path.dirname(os.path.dirname(path))) == "interpolation")):
        geometry = max(geometry, 4)
    if geometry >= 2 and rule.get("_bc"):
        geometry = 5
    result = {"geometry": geometry, "weights": list(base["weights"])}
    info = rule.get("embedding")
    if geometry >= 1 and isinstance(info, dict) and info.get("status") == "found" and info.get("quality","").endswith("I"):
        if _certified is None:
            from verify_embedding import valid_certificate
            cert = info.get("certificate")
            _certified = bool(isinstance(cert, dict) and cert.get("status") == "proven" and
                              valid_certificate(rule, path=rule.get("_path")))
        result["embedded"] = _certified
        if result["embedded"]:
            ids, lower = zip(*info["weights"])
            x = np.asarray(rule["nodes"], dtype=float)[list(ids)]
            w = np.asarray(lower, dtype=float)
            extra = np.asarray(info.get("extra_nodes", []), dtype=float)
            if extra.size:
                x = np.vstack((x, extra[:, :-1]))
                w = np.concatenate((w, extra[:, -1]))
            both = []
            if np.all(w > 0) and "positive" in base["weights"]:
                both.append("positive")
                if "equal" in base["weights"] and np.ptp(w) <= 1e-15*w.max():
                    both.append("equal")
                if "theoretical" in base["weights"]:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dev = theoretical_weight_deviation(rule["domain"], x, w)
                    if dev is not None and np.isfinite(dev) and dev <= THEO_WEIGHT_TOL:
                        both.append("theoretical")
            result["embeddedWeights"] = both
    return result


def payload(fams, texts, docs, stale_doc, lang, include_pts=True, pts_hashes=None, stored=None, formula_filters=None, formula_interpolation=None, formula_embedding=None, *, _metadata=None):
    refs = load_json(os.path.join(ROOT, "content", "references.json"))
    lc = load_json(os.path.join(ROOT, "reference_data", "literature_counts.json"))["domains"]
    maxn = max_degree(fams, lc)
    # Calculate mathematical references once per domain/degree at build time,
    # cached across languages by the reference module, never from browser nodes.
    from efficiency_reference import build_tables
    ref_degrees = {dom: MIN_MAXN for dom in DOMAINS}
    ref_degrees["interval"] = 200
    for family in fams:
        for rule in family["rules"]:
            dom = rule["domain"]
            ref_degrees[dom] = max(ref_degrees[dom], rule["degree"])
    for dom, columns in lc.items():
        for column in columns:
            available = [i for i, count in enumerate(column.get("arr") or [], 1) if count is not None]
            if available:
                ref_degrees[dom] = max(ref_degrees[dom], max(available))
    efficiency_references = build_tables(ref_degrees)
    # symmetry keys of the literature counts -> [key, order, Schoenflies symbol] for the page
    for dom, cols in lc.items():
        for c in cols:
            if "group" in c:
                c["group"] = symmetry_display(dom, c["group"])
            if "groups" in c:
                c["groups"] = {k: symmetry_display(dom, v) for k, v in c["groups"].items()}
    out_f = []
    for f in fams:
        rules = {}
        for r in sorted(f["rules"], key=lambda x: (DOMAIN_ORDER[x["domain"]], x["degree"], x["points"])):
            entry = {
                "id": r["id"],
                "deg": r["degree"],
                "n": r["points"],
                "q": r["_q"],
                "origin": r.get("origin", ""),
                "cert": r.get("numerical_check"),
                "iv": r.get("_iv"),
                "url": rule_url(r, lang),
                "method": r.get("method", "") if f.get("role") == "pi" else "",
                "sym": symmetry_display(r["domain"], r.get("symmetry") or "none"),
            }
            # Multi-source literature families specify the publication for each exact rule.
            if "reference" in r:
                entry["reference"] = r["reference"]
            if "_bc" not in r:   # normally filled by precompute_derived (build_site)
                r["_bc"], r["_rec"] = rule_boundary_flags(r)
            if r["_bc"] is not None:
                entry["bc"] = int(r["_bc"])
            if r["_rec"] is not None:
                entry["rec"] = int(r["_rec"])
            entry["filter"] = _metadata.filters(r, f) if _metadata else rule_filter_properties(r, f)
            if valid_interpolation(r.get("interpolation")):
                entry["interpolation"] = r["interpolation"]
            if isinstance(r.get("embedding"), dict):
                info = r["embedding"]
                entry["embedding"] = _metadata.embedding(r) if _metadata else embedding_summary(r)

            if include_pts:
                if isinstance(r.get("embedding"), dict) and r["embedding"].get("status") == "found":
                    entry["embedding"].update({k: r["embedding"][k] for k in ("weights","extra_nodes") if k in r["embedding"]})
                entry["pts"] = [list(p) + [w] for p, w in zip(r["nodes"], r["weights"])]
            rules.setdefault(r["domain"], []).append(entry)
        out_f.append({k: f[k] for k in ("id", "tag", "role", "name", "short", "description", "references", "tableOrder", "embeddedOnly") if k in f} |
                     {"quality": f.get("quality"), "filter": f.get("filter"),
                      "formula": FORMULA_FAMILIES.get(f["id"]), "rules": rules,
                      "folders": {d: rel(domain_directory(RULES, f["id"], d)) for d in rules},
                      "allFolders": {d: [rel(p) for dom, p in domain_directories(RULES, f["id"]) if dom == d] for d in rules}})
    pre = "" if lang == "en" else "../"
    links = {"repo": REPO_URL, "data": pre + "data/index.html",
             "zip": pre + "downloads/index.html"}
    lang_texts = dict(texts.get("en") or {})
    if lang in texts:
        lang_texts.update(texts[lang])
    i18n_out = {lang: lang_texts} if lang_texts else {}
    if lang in docs:
        doc_out = {lang: docs[lang]}
    elif "en" in docs:
        doc_out = {lang: docs["en"]}
    else:
        doc_out = {}
    stale_out = {lang: stale_doc[lang]} if lang in stale_doc else {}
    res = {
        "lang": lang,
        "maxn": maxn,
        "efficiencyReferences": efficiency_references,
        "i18n": i18n_out,
        "doc": doc_out,
        "docStale": stale_out,
        "refs": refs,
        "stored": stored or {},
        "formulaInterpolation": formula_interpolation if formula_interpolation is not None else stored_formula_interpolation(fams),
        "formulaFilters": formula_filters if formula_filters is not None else formula_filter_properties(fams),
        "formulaEmbedding": formula_embedding if formula_embedding is not None else stored_formula_embedding(fams, _metadata=_metadata),
        "gl": stored_legendre(),
        "litcounts": lc,
        "links": links,
        "families": out_f,
    }
    if not include_pts:
        links["ptsBase"] = pre + "data/"
        res["ptsHash"] = {k: pts_file_url(k, h) for k, h in (pts_hashes or {}).items()}
        res["ptsLow"] = LOW_DEG
    return res


def _sanitize_json(value):
    """Replace non-finite floats (Inf, -Inf, NaN) with None for strict RFC 8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, dict):
        return {key: _sanitize_json(item) for key, item in value.items()}
    return value


def meta_file_payload(families, efficiency_references, gl=None, refs=None, formula_interpolation=None):
    """Build the shared versioned gzip bundle for shared ATLAS metadata."""
    clean_families = _sanitize_json(families)
    clean_refs_eff = _sanitize_json(efficiency_references)
    payload_obj = {
        "families": clean_families,
        "efficiencyReferences": clean_refs_eff,
    }
    if gl is not None:
        payload_obj["gl"] = _sanitize_json(gl)
    if refs is not None:
        payload_obj["refs"] = _sanitize_json(refs)
    if formula_interpolation is not None:
        payload_obj["formulaInterpolation"] = _sanitize_json(formula_interpolation)
    body = json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")
    digest = hashlib.sha256(body).hexdigest()[:32]

    def make():
        envelope = ('{"version":"%s",' % digest).encode("utf8") + body[1:]
        return gzip.compress(envelope, compresslevel=6, mtime=0)

    return digest, cached_blob(input_key("meta", digest), make)


def _write_data_gzip(filename, digest, packed):
    """Write site/data/<filename> and return its versioned query URL relative to data/."""
    data_dir = os.path.join(SITE, "data")
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, filename), "wb") as fh:
        fh.write(packed)
    return filename + "?v=" + digest


def write_meta_file(digest, packed):
    """Write site/data/atlas-meta.json.gz and return its versioned query URL relative to data/."""
    return _write_data_gzip("atlas-meta.json.gz", digest, packed)


def newton_cotes_file_payload(raw_json=None):
    """Build the shared versioned gzip bundle for Newton-Cotes decimal tables."""
    raw = (load_newton_cotes() if raw_json is None else raw_json).encode("utf8")
    digest = hashlib.sha256(raw).hexdigest()[:32]

    def make():
        envelope = ('{"version":"%s","table":' % digest).encode("utf8") + raw + b"}"
        return gzip.compress(envelope, compresslevel=6, mtime=0)

    return digest, cached_blob(input_key("newton_cotes", digest), make)


def write_newton_cotes_file(digest, packed):
    """Write site/data/newton-cotes.json.gz and return its versioned query URL relative to data/."""
    return _write_data_gzip("newton-cotes.json.gz", digest, packed)


def construction_examples_file_payload(raw_json=None):
    """Build the shared versioned gzip bundle for Construction-tab example figures."""
    if raw_json is None:
        path = os.path.join(ROOT, "site_template", "construction_examples.json")
        with open(path, encoding="utf8") as fh:
            raw_json = fh.read()
    raw = raw_json.encode("utf8")
    digest = hashlib.sha256(raw).hexdigest()[:32]

    def make():
        envelope = ('{"version":"%s","examples":' % digest).encode("utf8") + raw + b"}"
        return gzip.compress(envelope, compresslevel=6, mtime=0)

    return digest, cached_blob(input_key("construction_examples", digest), make)


def write_construction_examples_file(digest, packed):
    """Write site/data/construction-examples.json.gz and return its versioned query URL relative to data/."""
    return _write_data_gzip("construction-examples.json.gz", digest, packed)


def strip_meta_for_page(data, lang, meta_url, nc_url=None, ideas_url=None):
    """Return a lightweight per-page ATLAS payload backed by external versioned data bundles."""
    from home_static import home_matrix_payload
    home_data = home_matrix_payload(data, lang)
    stripped = dict(data)
    stripped["families"] = []
    stripped["efficiencyReferences"] = {}
    stripped["gl"] = {}
    stripped["refs"] = []
    stripped["formulaInterpolation"] = {}
    stripped["metaUrl"] = meta_url
    if nc_url:
        stripped["ncUrl"] = nc_url
    if ideas_url:
        stripped["ideasUrl"] = ideas_url
    stripped.update(home_data)
    return stripped


# Subtle integral sign as an inline SVG favicon (no extra file needed).
FAVICON = ('<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,'
           '%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 32 32%27%3E'
           '%3Crect width=%2732%27 height=%2732%27 rx=%277%27 fill=%27%23f3f1ec%27/%3E'
           '%3Cpath d=%27M20.5 6.5c-1.2-1.6-3.3-.8-3.6 1.2L15.1 24.3c-.3 2-2.4 2.8-3.6 1.2%27 '
           'fill=%27none%27 stroke=%27%232C649E%27 stroke-width=%272.4%27 stroke-linecap=%27round%27/%3E'
           '%3C/svg%3E">\n')


# Permanent Bing Webmaster Tools ownership verification for the generated homepages.
SITE_VERIFICATION = '<meta name="msvalidate.01" content="2EA467556359450A9027549C49FDC57F" />\n'


def shared_page_assets(template):
    """Externalize the invariant CSS and app script once across all languages.

    Keep the small early theme script and per-page Atlas data inline. Stable
    asset paths avoid 404s across deployments; content digests version the URLs.
    The stylesheet lives beside the shared script, so font paths are relative
    to the stylesheet, not to the language-specific HTML page.
    """
    styles = re.findall(r"<style>(.*?)</style>", template, re.S)
    scripts = [m for m in re.finditer(r"<script>(.*?)</script>", template, re.S)
               if "/*__ATLAS__*/null" in m[1]]
    if not styles or len(scripts) != 1:
        raise ValueError("expected shared styles and exactly one Atlas application script")
    css = "\n".join(styles).replace("__FONT_DIR__", "../fonts/")
    app = scripts[0][1].replace("var ATLAS=/*__ATLAS__*/null;",
                                "var ATLAS=window.__atlasPageData;delete window.__atlasPageData;")
    if "/*__ATLAS__*/null" in app:
        raise ValueError("Atlas data placeholder was not removed")
    assets = {}
    urls = {}
    for filename, body in (("atlas.css", css), ("atlas.js", app)):
        raw = body.encode("utf8")
        assets[filename] = raw
        urls[filename] = "__ASSET_ROOT__assets/" + filename + "?v=" + hashlib.sha256(raw).hexdigest()[:32]
    # Replace the main script first, while match offsets still refer to template.
    m = scripts[0]
    template = (template[:m.start()] +
                '<script>window.__atlasPageData=/*__ATLAS__*/null;</script>\n'
                '<script src="' + urls["atlas.js"] + '"></script>' + template[m.end():])
    # Put all styles in the head in exactly their original cascade order.
    style_link = '<link rel="stylesheet" href="' + urls["atlas.css"] + '">'
    template = re.sub(r"<style>.*?</style>", lambda m: style_link, template, count=1, flags=re.S)
    template = re.sub(r"<style>.*?</style>", "", template, flags=re.S)
    return template, assets


def page_html(template, data, lang, texts, home_source=None):
    t = texts[lang]
    head = FAVICON + SITE_VERIFICATION + ('<title>%s</title>\n<meta name="description" content="%s">\n'
            '<link rel="canonical" href="%s">\n'
            '%s<link rel="alternate" hreflang="x-default" href="%s">\n') % (
        html.escape(t["pageTitle"]), html.escape(t["metaDesc"]), BASE_URL + LANG_DIRS[lang],
        "".join('<link rel="alternate" hreflang="%s" href="%s">\n' % (l, BASE_URL + LANG_DIRS[l]) for l in LANGS), BASE_URL)
    if data.get("metaUrl") and data.get("links", {}).get("ptsBase"):
        head += '<link rel="preload" as="fetch" crossorigin href="%s">\n' % html.escape(
            data["links"]["ptsBase"] + data["metaUrl"], quote=True)
    social_image = BASE_URL + "social-preview.png"
    social = {
        "og:type": "website", "og:site_name": "Cubature Atlas",
        "og:title": t["pageTitle"], "og:description": t["metaDesc"],
        "og:url": BASE_URL + LANG_DIRS[lang], "og:image": social_image,
        "og:image:type": "image/png", "og:image:width": "1200",
        "og:image:height": "630", "og:image:alt": t.get("ogImageAlt", t["pageTitle"]),
    }
    head += "".join('<meta property="%s" content="%s">\n' % (key, html.escape(value, quote=True))
                    for key, value in social.items())
    head += '<meta name="twitter:card" content="summary_large_image">\n'
    from home_static import initial_html
    out = initial_html(template, home_source if home_source is not None else data, t).replace("<!--__HEAD__-->", head)
    from static_explanations import insert, insert_domains
    out, static_doc = insert(out, dict(home_source if home_source is not None else data,
                                       preview=data.get("preview", False)), lang, t)
    out, static_domains = insert_domains(out, t)
    # Only the rendered document is transferred; preserve the data input for downloads.
    page_data = {k: v for k, v in data.items() if not static_doc or k not in ("doc", "docStale")}
    if static_domains and lang in page_data.get("i18n", {}):
        page_data["i18n"] = dict(page_data["i18n"])
        page_data["i18n"][lang] = {k: v for k, v in page_data["i18n"][lang].items() if not k.startswith("domInfo_")}
    js = json.dumps(page_data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = out.replace("/*__ATLAS__*/null", js)
    out = out.replace("__FONT_DIR__", "fonts/" if lang == "en" else "../fonts/")
    out = out.replace("__ASSET_ROOT__", "" if lang == "en" else "../")
    # Real relative links work on the deployed site, in previews, and without JavaScript.
    for target in LANGS:
        href = (("" if lang == "en" else "../") + LANG_DIRS[target]) or "./"
        out = out.replace("__LANG_%s_HREF__" % target.upper(), href)
        out = out.replace("__LANG_%s_CURRENT__" % target.upper(), ' aria-current="page"' if lang == target else "")
    out = out.replace('<html lang="en">', '<html lang="%s">' % ("zh-Hans" if lang == "zh" else lang))
    return out


RULE_CSS = """body{font:15.5px/1.6 system-ui,-apple-system,sans-serif;max-width:980px;margin:0 auto;padding:24px;color:#1C1B18;background:#FAF9F6}
a{color:#24527A}table{border-collapse:collapse;background:#FFFFFF}td,th{padding:5px 10px;border-bottom:1px solid #EAE6DE;text-align:left;vertical-align:top}
pre{background:#F5F3EE;border:1px solid #DDD8CE;border-radius:5px;padding:12px;overflow:auto;font:12.5px/1.5 ui-monospace,Menlo,monospace}
h1{font-family:Georgia,serif;font-weight:600;letter-spacing:-.01em}.ai{font:13.5px/1.55 system-ui,sans-serif;color:#5C5952;background:#F2EFE9;border:1px solid #DDD8CE;border-radius:5px;padding:10px 14px}"""


def index_page(fams, lang, t, *, _metadata=None):
    up = "../" if lang == "en" else "../../"
    parts = []
    for f in fams:
        parts.append("<h2>%s</h2><p>%s<br><small>rules/%s/</small></p><ul>" % (
            html.escape(family_text(f, "name", lang)), html.escape(family_text(f, "description", lang)), f["id"]))
        for r in sorted(f["rules"], key=lambda x: (DOMAIN_ORDER[x["domain"]], x["degree"], x["points"])):
            # A static search result carries the mathematical information,
            # not just the internal identifier. Every link opens exact source data.
            q = r.get("_q", r.get("quality", ""))
            weight = t.get("seoPositiveWeights", t["qualityPositive"] + " " + t["qualityWeights"]) if q.startswith("P") else t.get("seoNegativeWeights", t["qualityNegative"] + " " + t["qualityWeights"])
            label = "%s · %s %d · %d %s · %s" % (
                t.get("dom_" + r["domain"], r["domain"]), t["rpDegree"],
                r["degree"], r["points"], t["nodes"], weight)
            info = _metadata.embedding(r) if _metadata else embedding_summary(r)
            if info and info["certified"]:
                label += " · %s %d/%d (%d + %d %s)" % (t.get("qualityEmbedded", "Embedded"),
                    info["degree"], r["degree"], r["points"], info["extra"], t["nodes"])
            aliases = "".join('<span id="%s"></span>' % html.escape(alias, quote=True)
                              for alias in negative_name_variants(r["id"], f["id"]) if alias != r["id"])
            parts.append('<li id="%s">%s<a target="_blank" rel="noopener" href="%s">%s</a> <small>(%s)</small></li>' % (
                html.escape(r["id"], quote=True), aliases, html.escape(rule_url(r, lang), quote=True),
                html.escape(label), html.escape(r["id"])))
        parts.append("</ul>")
    return """<!doctype html><html lang="%s"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#FAF9F6">
%s<title>%s – %s</title><style>%s</style></head><body><p><a href="%s">%s</a></p><h1>%s</h1>%s</body></html>
""" % (lang, FAVICON, t["rpIndex"], t["title"], RULE_CSS, up + LANG_DIRS[lang], t["rpBack"], t["rpIndex"], "".join(parts))


def render_404(fams):
    """Build a single 404.html router that redirects deep application paths (<dom>/<src>/<n>/ and de/<dom>/<src>/<n>/)
    to the index page with query parameters, replacing thousands of static redirect stub files."""
    codes = {"npi": "found", "npo": "out", "lit": "lit", "gauss": "gauss"}
    srcs = {}
    for dom in DOMAINS:
        m = {"gauss": "gauss", "lob": "lob", "cc": "cc", "nc": "nc", "lit": "lit"} if dom == "interval" else dict(codes)
        for f in fams:
            if f["role"] not in ("pi", "po") and any(r["domain"] == dom for r in f["rules"]):
                m[f["id"]] = "f:" + f["id"]
        # Legacy deep links still select Best symmetric without restoring the retired family.
        if "minimal_fully_symmetric" in m:
            m["fully_symmetric"] = m["minimal_fully_symmetric"]
        srcs[dom] = m
    src_js = json.dumps(srcs, separators=(",", ":"), sort_keys=True)
    folders = {f["id"]: {d: rel(domain_directory(RULES, f["id"], d)).removeprefix("rules/")
                          for d in {r["domain"] for r in f["rules"]}}
               for f in fams}
    by_id = {}
    for family in fams:
        for r in family["rules"]:
            if "id" not in r:
                continue
            path = r.get("_path") or rule_file(RULES, family["id"], r["domain"], r["id"] + ".json")
            for alias in negative_name_variants(r["id"], family["id"]):
                by_id[alias] = rel(path).removeprefix("rules/")
    for family in set(INTERVAL_FOLDERS) | set(LITERATURE_HOMES) | set(ATLAS_FOLDERS):
        folders.setdefault(family, {})
    for family, domain, folder in legacy_redirect_folders():
        folders[family].setdefault(domain, folder)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="robots" content="noindex">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="theme-color" content="#FAF9F6">'
        '<title>Cubature Atlas</title><style>%s</style><script>\n'
        '(function(){\n'
        'var SRC=%s;\n'
        'var FOLDERS=%s;\n'
        'var RULE_PATHS=%s;\n'
        'var nested=location.pathname.match(/^(?:\\/[^\\/]+)?\\/(?:(?:de|ru|zh)\\/)?rules\\/((?:literature\\/[1-4]d\\/[a-z0-9_]+|atlas\\/(?:sym|asym)\\/[A-Za-z0-9_]+|atlas\\/boundary_collocated)\\/(interval|triangle|square|tetra|cube|pyramid|sphere|ball|prism|disk|shell|torus|cylinder|cone|tesseract|pentatope|hyperball|line_gauss|plane_gauss|space_gauss|hyperspace_gauss|sphere3|hypersphere))\\/(CA-[A-Za-z0-9-]+)\\.(?:html|json)$/);\n'
        'var newer=location.pathname.match(/^(?:\\/[^\\/]+)?\\/(?:(?:de|ru|zh)\\/)?rules\\/(literature\\/[1-4]d\\/[a-z0-9_]+\\/(?:sym|asym|interpolation)\\/[a-z0-9_]+)\\/(CA-[A-Za-z0-9-]+)\\.(?:html|json)$/);\n'
        'if(newer&&[newer[1],newer[1].replace("literature/3d/sphere3/","literature/3d/hypersphere/"),newer[1].replace("literature/3d/hypersphere/","literature/3d/sphere3/")].some(function(p){return RULE_PATHS[newer[2]]===p+"/"+newer[2]+".json";})){location.replace("https://github.com/jukzi/cubature_atlas/blob/main/rules/"+RULE_PATHS[newer[2]]);return;}\n'
        'if(nested){if(nested[2]==="hypersphere")nested[2]="sphere3";var target=RULE_PATHS[nested[3]];if(!target&&Object.values(FOLDERS).some(function(f){return f[nested[2]]===nested[1];}))target=nested[1]+"/"+nested[3]+".json";if(!target&&nested[1].startsWith("literature/")){var slug=nested[1].split("/")[2];var f=Object.values(FOLDERS).find(function(f){return f[nested[2]]&&f[nested[2]].endsWith("/"+slug);});if(f)target=f[nested[2]]+"/"+nested[3]+".json";}if(target){location.replace("https://github.com/jukzi/cubature_atlas/blob/main/rules/"+target);return;}}\n'
        'var old=location.pathname.match(/^\\/(?:[^\\/]+\\/)?(?:(?:de|ru|zh)\\/)?rules\\/([a-z0-9_]+)\\/(interval|triangle|square|tetra|cube|pyramid|sphere|ball|prism|disk|shell|torus|cylinder|cone|tesseract|pentatope|hyperball|line_gauss|plane_gauss|space_gauss|hyperspace_gauss|sphere3|hypersphere)\\/(CA-[A-Za-z0-9-]+)\\.(?:html|json)$/);\n'
        'if(old){if(old[2]==="hypersphere")old[2]="sphere3";var rev=old[1]==="fully_symmetric"?"9866147f5494dcb832a2e3290818e6aca39c4ee9":"main";var folder=(FOLDERS[old[1]]||{})[old[2]]||old[1]+"/"+old[2];var path=rev==="main"&&RULE_PATHS[old[3]]||folder+"/"+old[3]+".json";location.replace("https://github.com/jukzi/cubature_atlas/blob/"+rev+"/rules/"+path);return;}\n'
        'var m=location.pathname.match(/^(\\/(?:[^\\/]+\\/)?(?:pr-preview\\/pr-\\d+\\/)?)((?:de|ru|zh)\\/)?(interval|triangle|square|tetra|cube|pyramid|sphere|ball|prism|disk|shell|torus|cylinder|cone|tesseract|pentatope|hyperball|line_gauss|plane_gauss|space_gauss|hyperspace_gauss|sphere3|hypersphere)(?:\\/([^\\/]+)(?:\\/(\\d+))?)?\\/?$/);\n'
        'if(!m)return;\n'
        'var base=m[1]+(m[2]||""),dom=m[3]==="hypersphere"?"sphere3":m[3],sc=m[4],n=m[5];\n'
        'var q=["dom="+dom];\n'
        'if(sc){var sm=SRC[dom];if(!sm||!Object.prototype.hasOwnProperty.call(sm,sc))return;q.push("src="+encodeURIComponent(sm[sc]));}\n'
        'if(n){if(parseInt(n,10)<1)return;if(sc==="fully_symmetric"&&dom==="ball"&&["2","4","6","8","10"].includes(n))n=String(Number(n)+1);q.push("n="+n);}\n'
        'var extra=location.search?location.search.slice(1):"";\n'
        'location.replace(base+"?"+q.join("&")+(extra?"&"+extra:"")+location.hash);\n'
        '})();\n'
        '</script></head><body><h1>404 – Page not found</h1>'
        '<p><a href="%s">Cubature Atlas (EN)</a> · <a href="%sde/">Cubature Atlas (DE)</a> · <a href="%sru/">Cubature Atlas (RU)</a> · <a href="%szh/">Cubature Atlas (ZH)</a></p>'
        '</body></html>\n'
    ) % (RULE_CSS, src_js, json.dumps(folders,separators=(",",":"),sort_keys=True), json.dumps(by_id,separators=(",",":"),sort_keys=True), BASE_URL, BASE_URL, BASE_URL, BASE_URL)


def write_404(fams):
    with open(os.path.join(SITE, "404.html"), "w", encoding="utf8") as fh:
        fh.write(render_404(fams))


def download_index(title, files):
    rows = "".join('<li><a href="%s">%s</a> (%.1f MB)</li>\n' % (html.escape(n), html.escape(n), size / 1e6) for n, size in files)
    return ('<!DOCTYPE html>\n<html><head><meta charset="utf-8"><title>%s</title>'
            '<meta name="viewport" content="width=device-width,initial-scale=1"></head><body>'
            '<h1>%s</h1>\n<p><a href="../">Cubature Atlas</a></p>\n<ul>\n%s</ul></body></html>\n') % (title, title, rows)


def zip_family_name(fid):
    return "cubature_atlas_%s.zip" % fid


def file_sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def write_rule_zips(fams):
    """One ZIP per family (all its rules) and one ZIP with the rules up to LOW_DEG of all families.
    ZIPs are cached by the content hashes of their members, so only changed families are packed again."""
    os.makedirs(os.path.join(SITE, "downloads"))
    files = []

    def pack(name, members):
        key = input_key("zip", name, *["%s:%s" % (arc, sha) for arc, _, sha in members])

        def make():
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for arc, src, _ in members:
                    z.write(src, arc)
            return buf.getvalue()
        data = cached_blob(key, make)
        with open(os.path.join(SITE, "downloads", name), "wb") as fh:
            fh.write(data)
        files.append((name, len(data)))

    def members(f, keep):
        fj = os.path.join(family_directory(RULES, f["id"]), "family.json")
        return [(rel(fj), fj, file_sha(fj))] + \
               [(rel(r["_path"]), r["_path"], file_sha(r["_path"])) for r in f["rules"] if keep(r)]
    pack("cubature_atlas_degree_up_to_%d.zip" % LOW_DEG, [m for f in fams for m in members(f, lambda r: r["degree"] <= LOW_DEG)])
    for f in fams:
        pack(zip_family_name(f["id"]), members(f, lambda r: True))
    with open(os.path.join(SITE, "downloads", "index.html"), "w", encoding="utf8") as fh:
        fh.write(download_index("Cubature Atlas: rules (ZIP)", files))


def write_data_downloads(fams, light):
    """atlas-degree-up-to-30.json.gz plus one JSON per family (same layout as the former atlas.json.gz).
    `light` is the payload without points; points are added from the rules only when a file is not cached."""
    files = []
    by_id = {r["id"]: r for f in fams for r in f["rules"]}
    meta = json.dumps([light["refs"], light["litcounts"]], sort_keys=True, ensure_ascii=False)

    import data_download

    # The point serializer depends on the exact rule bytes, parser, runtime
    # representation, and fragment format, not revision-specific metadata.
    try:
        fragment_source = inspect.getsource(data_download)
    except (OSError, TypeError):
        # Do not reuse fragments if the implementation cannot be fingerprinted.
        fragment_source = os.urandom(16).hex()
    version = hashlib.sha256((point_format_version(LOW_DEG) +
                              fragment_source).encode("utf8")).hexdigest()

    def get_point_fragment(rule):
        key = input_key("download-point-fragment", rule["id"], rule_sha(rule), version=version)
        return cached_blob(key, lambda: data_download.point_fragment(rule))

    def pack(name, fams_part):
        def make():
            full_part = [f | {"rules": {d: [e | {"pts": [list(p) + [w] for p, w in zip(by_id[e["id"]]["nodes"], by_id[e["id"]]["weights"])]} for e in rs]
                                         for d, rs in f["rules"].items()}} for f in fams_part]
            raw = json.dumps({"families": full_part, "refs": light["refs"], "litcounts": light["litcounts"]}, ensure_ascii=False).encode("utf8")
            return gzip.compress(raw, compresslevel=6, mtime=0)
        large = any(r["n"] >= data_download.LARGE_RULE for f in fams_part
                    for rs in f["rules"].values() for r in rs)
        if large:
            # Keep only the reusable large fragments in the cache rather than
            # retaining a second full compressed copy for each changing SHA.
            packed = data_download.gzip_from_fragments(data_download.data_fragments(
                fams_part, light["refs"], light["litcounts"], by_id, get_point_fragment))
        else:
            key = input_key("data", name, meta, json.dumps(fams_part, sort_keys=True, ensure_ascii=False),
                            *[r["id"] + ":" + rule_sha(by_id[r["id"]]) for f in fams_part for rs in f["rules"].values() for r in rs])
            packed = cached_blob(key, make)
        with open(os.path.join(SITE, "data", name), "wb") as fh:
            fh.write(packed)
        files.append((name, len(packed)))

    def full_embedding(entry):
        info = by_id[entry["id"]].get("embedding")
        if not isinstance(info,dict) or info.get("status") != "found":
            return entry
        return entry | {"embedding": entry["embedding"] | {
            k: info[k] for k in ("weights","extra_nodes") if k in info}}

    def part(f, keep):
        return f | {"rules": {d: [full_embedding(r) for r in rs if keep(r)] for d, rs in f["rules"].items()}}
    pack("atlas-degree-up-to-%d.json.gz" % LOW_DEG, [part(f, lambda r: r["deg"] <= LOW_DEG) for f in light["families"]])
    for f in light["families"]:
        pack("atlas-%s.json.gz" % f["id"], [part(f, lambda r: True)])
    with open(os.path.join(SITE, "data", "index.html"), "w", encoding="utf8") as fh:
        fh.write(download_index("Cubature Atlas: data (JSON)", files))


def build_site(fams, texts, docs, stale_doc, *, preview=False, stored=None, formula_filters=None, formula_interpolation=None, formula_embedding=None, _metadata=None):
    _metadata = _SiteRuleMetadata() if _metadata is None else _metadata
    if os.path.exists(SITE):
        shutil.rmtree(SITE)
    os.makedirs(SITE)
    for lang in LANGS:
        for dom in DOMAINS:
            texts[lang].setdefault("dom_" + dom, dom)
    with open(os.path.join(ROOT, "site_template", "index.html"), encoding="utf8") as fh:
        template = fh.read()
    template = template.replace("/*__NEWTON_COTES__*/null", "{}")
    # Files in site_template/static/ are copied unchanged to the site root
    # (for example the Google Search Console verification file).
    static_dir = os.path.join(ROOT, "site_template", "static")
    if os.path.isdir(static_dir):
        for name in sorted(os.listdir(static_dir)):
            src = os.path.join(static_dir, name)
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(SITE, name))
            else:
                shutil.copy(src, os.path.join(SITE, name))
    # PR previews are assembled by the publisher on main; keep the inline
    # fallback until all deployed publishers can retain the shared assets.
    if not preview:
        template, assets = shared_page_assets(template)
        asset_dir = Path(SITE) / "assets"
        asset_dir.mkdir(exist_ok=True)
        for filename, raw in assets.items():
            (asset_dir / filename).write_bytes(raw)
    maxn = MIN_MAXN
    precompute_derived(fams)
    print("Preparing point data...", flush=True)
    started = time.perf_counter()
    pts = pts_files(fams)
    pts_hashes = {k: v[0] for k, v in pts.items()}
    write_pts_files(pts)
    print("Prepared point data (%d files, %.1f MB) in %.2fs" % (len(pts), sum(len(v[1]) for v in pts.values()) / 1e6, time.perf_counter() - started), flush=True)
    nc_digest, nc_packed = newton_cotes_file_payload()
    nc_url = write_newton_cotes_file(nc_digest, nc_packed)
    ideas_path = os.path.join(ROOT, "site_template", "construction_examples.json")
    if os.path.isfile(ideas_path):
        ideas_digest, ideas_packed = construction_examples_file_payload()
        ideas_url = write_construction_examples_file(ideas_digest, ideas_packed)
    else:
        ideas_url = None
    meta_url = None
    for lang in LANGS:
        started = time.perf_counter()
        print("Building %s page..." % lang, flush=True)
        data = payload(fams, texts, docs, stale_doc, lang, include_pts=False, pts_hashes=pts_hashes, stored=stored, formula_filters=formula_filters, formula_interpolation=formula_interpolation, formula_embedding=formula_embedding, _metadata=_metadata)
        maxn = data["maxn"]
        if meta_url is None and "families" in data and "efficiencyReferences" in data:
            meta_digest, meta_packed = meta_file_payload(
                data["families"],
                data["efficiencyReferences"],
                gl=data.get("gl"),
                refs=data.get("refs"),
                formula_interpolation=data.get("formulaInterpolation"),
            )
            meta_url = write_meta_file(meta_digest, meta_packed)
        page_data = strip_meta_for_page(data, lang, meta_url, nc_url=nc_url, ideas_url=ideas_url) if meta_url else data
        if preview:
            page_data = dict(page_data, preview=True)
        target = SITE if lang == "en" else os.path.join(SITE, lang)
        os.makedirs(target, exist_ok=True)
        with open(os.path.join(target, "index.html"), "w", encoding="utf8") as fh:
            fh.write(page_html(template, page_data, lang, texts, home_source=data))
        print("Built %s page in %.2fs" % (lang, time.perf_counter() - started), flush=True)
        if lang == "en" and not preview:
            print("Building atlas data downloads...", flush=True)
            started = time.perf_counter()
            # page_html only serializes the payload; reuse the identical English data.
            write_data_downloads(fams, data)
            print("Atlas data downloads in %.2fs" % (time.perf_counter() - started), flush=True)
    urls = [BASE_URL + LANG_DIRS[lang] for lang in LANGS]
    for lang in LANGS:
        t = texts[lang]
        base = SITE if lang == "en" else os.path.join(SITE, lang)
        os.makedirs(os.path.join(base, "rules"), exist_ok=True)
        with open(os.path.join(base, "rules", "index.html"), "w", encoding="utf8") as fh:
            fh.write(index_page(fams, lang, t, _metadata=_metadata))
        urls.append(BASE_URL + LANG_DIRS[lang] + "rules/index.html")
    # The preview publisher only keeps the viewer, point chunks and rule index.
    if not preview:
        write_rule_zips(fams)
    with open(os.path.join(SITE, "sitemap.xml"), "w", encoding="utf8") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n')
        for u in urls:
            fh.write("  <url><loc>%s</loc></url>\n" % html.escape(u))
        fh.write("</urlset>\n")
    with open(os.path.join(SITE, "robots.txt"), "w") as fh:
        fh.write("User-agent: *\nAllow: /\nSitemap: %ssitemap.xml\n" % BASE_URL)
    with open(os.path.join(SITE, ".nojekyll"), "w") as fh:
        fh.write("")
    write_404(fams)
    if not preview:
        prune_blobs()
    return len(urls)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify only, do not build the site")
    ap.add_argument("--site-only", action="store_true", help="build from matching stored interval proofs without recomputing rule moments")
    ap.add_argument("--preview", action="store_true", help="omit bulk downloads discarded by the PR preview publisher")
    ap.add_argument("--base", help="git revision to compare with (with --changed: check only the rules this change adds or modifies)")
    ap.add_argument("--strict", action="store_true", help="treat stale translations as errors")
    ap.add_argument("--changed", action="store_true",
                    help="with --base: check only the rule files this change adds or modifies (before a commit); implies --check")
    ap.add_argument("--numerical-only", action="store_true",
                    help="with --changed: fast numerical check only (skip .proof, status and symmetry checks before CI minimises and proves)")
    ap.add_argument("--sync-hashes", nargs="?", const="de", choices=TRANSLATED, metavar="LANG", help="record the current English texts as source of the texts of one language (default de; de, ru or zh)")
    ap.add_argument("-j", "--jobs", type=int, default=0,
                    help="number of single-threaded worker processes for rule verification (0 = auto, 1 = sequential)")
    args = ap.parse_args()
    if args.site_only and (args.check or args.changed):
        ap.error("--site-only cannot be combined with --check or --changed")
    if args.preview and not args.site_only:
        ap.error("--preview requires --site-only")
    if args.numerical_only and not args.changed:
        ap.error("--numerical-only requires --changed")
    if args.sync_hashes:
        sync_hashes(args.sync_hashes)
        return
    only = None
    if args.changed:
        if not args.base:
            ap.error("--changed needs --base")
        only = changed_rule_paths(args.base)
        args.check = True
    started = time.perf_counter()
    print("Loading rule families and files...", flush=True)
    fams = load_families()
    load_all_rules(fams, set() if args.site_only else only, jobs=args.jobs, require_proof=not args.numerical_only, changed_only=args.changed)
    print("Loaded rule files in %.2fs" % (time.perf_counter() - started), flush=True)
    started = time.perf_counter()
    print("Checking rule metadata, proofs and translations...", flush=True)
    check_unique(fams)
    if args.changed:
        from embedded_economy import check_changed
        for message in check_changed(ROOT, args.base, only):
            err(message)
    if not args.numerical_only:
        attach_interval_proofs(fams, only, for_site=not args.check)
    check_references()
    texts, docs, stale_doc = check_i18n(args.strict)
    print("Finished metadata and proof checks in %.2fs" % (time.perf_counter() - started), flush=True)
    total =sum(len(f["rules"]) for f in fams)
    for f in fams:
        doms = sorted({r["domain"] for r in f["rules"]}, key=DOMAIN_ORDER.__getitem__)
        if args.site_only:
            print("%-40s %-10s %4d rules  %s" % (f["id"], f["role"], len(f["rules"]), ",".join(doms)))
        else:
            worst = max([r.get("_res", 0.0) for r in f["rules"]] or [0.0])
            print("%-40s %-10s %4d rules  %s  max residual %.1e" % (f["id"], f["role"], len(f["rules"]), ",".join(doms), worst))
    for w in warnings:
        print("WARNING:", w)
    if errors:
        for e in errors:
            print("ERROR:", e)
        print("%d error(s) in %d rules" % (len(errors), total))
        sys.exit(1)
    if only is not None and args.numerical_only:
        print("OK: %d changed rule file(s) passed the numerical check (proofs not checked)" % len(only))
    elif only is not None:
        print("OK: %d changed rule file(s) checked; the other %d rules were not checked here (the check in CI verifies all rules)" % (len(only), total - len(only)))
    elif args.site_only:
        print("OK: %d families, %d rules loaded from matching stored proofs" % (len(fams), total))
    else:
        print("OK: %d families, %d rules verified" % (len(fams), total))
    if not args.check:
        started = time.perf_counter()
        print("Building site...", flush=True)
        # the fixed formula rules are far too large for the page: it computes them and only needs to know which are stored
        metadata = _SiteRuleMetadata()
        site_fams = [f for f in fams if f["role"] != "gauss"]
        for f in fams:
            if f["role"] == "gauss":
                eligible = [r for r in f["rules"] if
                            (metadata.embedding(r) or {}).get("certified")]
                if eligible:
                    site_fams.append(dict(f, rules=eligible, embeddedOnly=True))

        n = build_site(site_fams, texts, docs, stale_doc, preview=args.preview,
                       stored=stored_formula_degrees(fams), formula_filters=formula_filter_properties(fams),
                       formula_interpolation=stored_formula_interpolation(fams),
                       formula_embedding=stored_formula_embedding(fams, _metadata=metadata), _metadata=metadata)
        print("site/ built: %d pages in the sitemap (%.2fs)" % (n, time.perf_counter() - started), flush=True)


if __name__ == "__main__":
    main()
