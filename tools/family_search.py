"""Plan missing degrees, search with atlas solvers and publish checked proposals."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from math import ceil, comb, factorial, log, prod
import os
from pathlib import Path
import runpy
import secrets
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree

import build_atlas as atlas
import boundary_check
import family_checks
from rule_io import load_rule, write_rule
from rule_paths import family_directory, family_directories, domain_directory, domain_directories, domain_rule_files, path_identity, INTERVAL_IDS, ATLAS_IDS, ATLAS_FOLDERS

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "rules"
CODE = ROOT / "code"
sys.path.append(str(CODE))
from search_memory import dense_element_budget
PI = "minimal_pointcount_for_degree_n_PI"
BASIC = ("triangle", "square", "tetra", "cube")
SOLIDS = BASIC + ("pyramid", "prism", "sphere", "ball")
ALL = SOLIDS + ("disk",)
FOUR_D = ("tesseract", "pentatope")
NEW_DOMAINS = ("shell", "torus", "cylinder", "cone", "sphere3", "hyperball")
GAUSSIAN_DOMAINS = ("plane_gauss", "space_gauss", "hyperspace_gauss")
NEW_VOLUMES = ("shell", "cylinder", "cone", "hyperball")
BOUNDARY = ("boundary_collocated", "boundary_collocated_recursive")
INTERPOLATORY_DOMAINS = ("torus", "shell", "cylinder", "cone", "sphere3", "hyperball", "pyramid", "prism") + GAUSSIAN_DOMAINS
COLLOCATED_4D_MAX_DEGREE = 11
COLLOCATED_HYPERBALL_MAX_DEGREE = 7
SYMMETRIC = ("minimal_fully_symmetric",)
SYMMETRIC_FIXED = ("symmetric_equal_weights", "symmetric_theoretical_weights")
FIXED_WEIGHT_FAMILIES = ("equal_weights", "theoretical_weights", *SYMMETRIC_FIXED)
SYMMETRIC_SIGNED = tuple("symmetric_pointcount_for_degree_n_"+q for q in ("NI", "NO", "PO"))
SYMMETRIC_VARIANTS = (*SYMMETRIC_FIXED, "symmetric_embedded", "symmetric_interpolation", *SYMMETRIC_SIGNED)
EMBEDDED_FAMILIES = ("embedded", "symmetric_embedded")
INTERPOLATION_FAMILIES = ("interpolation", "symmetric_interpolation")
# Interval formulas remain available as standalone generators; the search
# dispatcher never visits the interval or calls the retired Polyquad backend.
FIXED = ()
DISABLED = ("gauss_legendre", "gauss_lobatto", "clenshaw_curtis", "newton_cotes", "polyquad_wv")
DOMAINS = {
    **{f: BASIC + FOUR_D for f in BOUNDARY},
    BOUNDARY[0]: BASIC + FOUR_D + ("pyramid", "prism"),
    "minimal_fully_symmetric": SOLIDS + ("disk",) + FOUR_D + NEW_DOMAINS + GAUSSIAN_DOMAINS,
    **{f: () for f in DISABLED},
    "equal_weights": ALL + NEW_DOMAINS + FOUR_D + GAUSSIAN_DOMAINS,
    "symmetric_equal_weights": ALL + NEW_DOMAINS + FOUR_D + GAUSSIAN_DOMAINS,
    "symmetric_theoretical_weights": ALL + NEW_DOMAINS + FOUR_D,
    "embedded": tuple(d for d in atlas.DOMAINS if d not in ("interval", "line_gauss")),
    "symmetric_embedded": tuple(d for d in atlas.DOMAINS if d not in ("interval", "line_gauss")),
    "symmetric_interpolation": ("triangle", "tetra", "pentatope", "pyramid", "prism", "cone"),
    **{f: BASIC + (("pyramid",) if f.endswith("PO") else ()) for f in SYMMETRIC_SIGNED},
    "interpolation": INTERPOLATORY_DOMAINS,
    "theoretical_weights": ALL + NEW_DOMAINS + FOUR_D,
    PI: ALL + FOUR_D + NEW_DOMAINS + GAUSSIAN_DOMAINS,
    PI[:-2]+"PO": BASIC + ("pyramid",) + NEW_VOLUMES,
    PI[:-2]+"NI": BASIC + NEW_DOMAINS + GAUSSIAN_DOMAINS,
    PI[:-2]+"NO": BASIC + NEW_VOLUMES,
}
DOMAINS[BOUNDARY[0]] += ("disk", "ball", "shell", "hyperball")

# DOMAINS is the legacy dispatch table. The free-quality solver covers
# additional domain/family combinations; use the same gate for the bounded
# wrapper, Search, and the interactive family selection.
REDUCTION_FAMILIES = {PI[:-2]+q: ("asym", q) for q in ("NI", "NO")}
REDUCTION_FAMILIES.update({"symmetric_pointcount_for_degree_n_"+q: ("sym", q) for q in ("NI", "NO")})


def quality_reduction_supported(family, domain):
    if family not in REDUCTION_FAMILIES:
        return False
    mode, quality = REDUCTION_FAMILIES[family]
    if quality == "NO" and domain in GAUSSIAN_DOMAINS:
        return False
    script = "quality_reduce_" + ("sym" if mode == "sym" else "asym")
    if not (CODE / (script+".py")).is_file():
        return False
    import importlib
    return domain in importlib.import_module(script).SUPPORTED_DOMAINS


def domain_supported(family, domain, solver="auto"):
    return (domain in DOMAINS.get(family, ()) or
            (solver != "legacy" and quality_reduction_supported(family, domain)))


def symmetric_fixed_solver_available(family, domain, degree):
    if family == "symmetric_equal_weights" or domain in ("sphere", "sphere3", "torus"):
        return (domain in ("triangle", "square", "ball", "prism", "pyramid", "shell", "torus", *GAUSSIAN_DOMAINS)
                or (domain == "sphere" and 5 <= degree <= 19 and (CODE / "sphere_equal_full_orbits.py").is_file())
                or (domain == "disk" and (CODE / "disk_mixed_regular_rings.py").is_file())
                or (domain == "cube" and 3 <= degree <= 13 and (CODE / "cube_equal_orbit_layout.py").is_file())
                or (domain == "hyperball" and degree in (7, 9, 11, 13, 15, 17) and (CODE / "hyperball_shell_equal_continue.py").is_file())
                or (domain == "cone" and degree in (5, 6, 7, 8, 9) and (CODE / "cone_equal_rings.py").is_file())
                or (domain == "cone" and 10 <= degree <= 13 and (CODE / "cone_equal_rings_continue.py").is_file())
                or (domain == "cylinder" and degree in (5, 7, 9, 11, 13) and (CODE / "cylinder_equal_rings.py").is_file())
                or (domain == "cylinder" and degree in (15, 17, 19) and (CODE / "cylinder_equal_warm.py").is_file()))
    return (domain in ("square", "cube", "tetra", "prism", "pyramid", "cylinder")
            or (domain == "cone" and 2 <= degree <= 20 and (CODE / "cone_theoretical_orbits.py").is_file())
            or (domain == "disk" and 5 <= degree <= 15 and (CODE / "disk_theoretical_orbits.py").is_file())
            or (domain == "triangle" and 4 <= degree <= 20 and (CODE / "triangle_theoretical_orbits.py").is_file())
            or (domain in ("shell", "ball") and 4 <= degree <= 17 and (CODE / "spherical_density_orbits.py").is_file())
            or (domain == "hyperball" and 9 <= degree <= 15 and (CODE / "hyperball_shell_theoretical.py").is_file()))



def solver_diagnostic(output, *, max_lines=36, max_chars=8000):
    """Bound each subprocess log, preserving the initial count and final fit."""
    if isinstance(output, bytes):
        output = output.decode("utf8", errors="replace")
    if not isinstance(output, str):
        return ""
    lines = output.strip().splitlines()
    if len(lines) > max_lines:
        first = 4
        last = max_lines - first
        lines = lines[:first] + [f"[... {len(lines)-max_lines} lines omitted ...]"] + lines[-last:]
    result = "\n".join(lines)
    if len(result) > max_chars:
        marker = "\n[... solver output truncated ...]\n"
        first = min(1000, max_chars//4)
        result = result[:first] + marker + result[-(max_chars-first-len(marker)):]
    return result



@dataclass(frozen=True)
class Entry:
    path: Path
    degree: int
    count: int
    quality: str


def logical_family(folder):
    metadata = folder / "family.json"
    if metadata.is_file():
        return json.loads(metadata.read_text(encoding="utf8"))["id"]
    if folder.is_relative_to(RULES):
        rel = folder.relative_to(RULES).as_posix()
        if rel in ATLAS_IDS:
            return ATLAS_IDS[rel]
    return INTERVAL_IDS.get(folder.name, folder.name)


def catalog_directory(folder, domain):
    if folder.is_relative_to(RULES):
        return domain_directory(RULES, logical_family(folder), domain)
    return folder/domain


def catalog(folder, domain):
    """Read counts from canonical names without loading large coordinate arrays."""
    rows = []
    if folder.is_relative_to(RULES):
        paths = {p for dom, leaf in domain_directories(RULES, logical_family(folder)) if dom == domain
                 for p in leaf.glob("CA-*.json")}
    else:
        paths = set(catalog_directory(folder, domain).glob("CA-*.json"))
    for path in sorted(paths):
        m = atlas.ID_RE.fullmatch(path.stem)
        if m and m[1] == atlas.SYM[domain]:
            rows.append(Entry(path, int(m[2]), int(m[3]), m[4]))
    return rows


def gaps(rows, degree=None, maximum=None):
    """Take a finite snapshot so new files cannot extend a sweep indefinitely."""
    have = {r.degree for r in rows}
    if degree is not None:
        return [] if degree in have else [degree]
    last = max(have, default=0)
    end = maximum or max(11, last+1+last%2)
    return [n for n in range(1, end+1, 2) if n not in have]


def iter_jobs(series, degree=None, maximum=None, *, continuous=False, blocked=None):
    """Plan finite previews or prioritize small gaps across every series.

    A retry carries a degree-equivalent penalty, so persistent small gaps
    do not starve higher degrees or other families. Probe beyond the known
    frontier with exponential backoff; refresh catalogs periodically and
    immediately after each attempted job.
    """
    series = sorted(series)
    if not series:
        return
    snapshots = {(domain, folder): catalog(folder, domain) for domain, folder in series}
    def step_for(domain, folder):
        return 1 if domain in GAUSSIAN_DOMAINS and logical_family(folder) in (PI, PI[:-2]+"NI") else 2

    def missing(domain, folder):
        rows = snapshots[domain, folder]
        if degree is not None or step_for(domain, folder) == 2:
            return gaps(rows, degree, maximum)
        have = {r.degree for r in rows}
        end = maximum or max(11, max(have, default=0)+1)
        return [n for n in range(1, end+1) if n not in have]

    if not continuous:
        yield from sorted((n, domain, folder) for domain, folder in series
                          for n in missing(domain, folder))
        return

    blocked = blocked if blocked is not None else set()
    attempted = {key: {} for key in series}
    highest = {key: max((r.degree for r in rows), default=0) for key, rows in snapshots.items()}
    frontier = {key: max(11, n+1+n%2) for key, n in highest.items()}
    probe_after = {key: 4 for key in series}
    probe_delay = {key: 4 for key in series}
    # This is a solver capability, not a user-imposed degree limit.
    limits = {key: (COLLOCATED_HYPERBALL_MAX_DEGREE
                    if key[0] == "hyperball" and logical_family(key[1]) == BOUNDARY[0]
                    else COLLOCATED_4D_MAX_DEGREE
                    if key[0] in FOUR_D and logical_family(key[1]) in BOUNDARY else None)
              for key in series}

    # A fresh degree 13 is preferred to a second attempt at degree 3,
    # for example, but a degree 33 job need not precede all retries of
    # the small new-domain gaps. This is a priority, not a degree limit.
    retry_penalty = 12
    step = 0
    last_epoch = 0
    while True:
        sweep = step // len(series) + 1
        if sweep != last_epoch:
            if sweep != 1:
                snapshots = {key: catalog(key[1], key[0]) for key in series}
            last_epoch = sweep
        plans = []
        for key in series:
            domain, folder = key
            have = {r.degree for r in snapshots[key]}
            last = max(have, default=0)
            if last > highest[key]:
                highest[key] = last
                frontier[key] = max(frontier[key], last+1+last%2)
                probe_delay[key] = 4
                probe_after[key] = sweep+4

            limit = limits[key]
            if sweep >= probe_after[key]:
                probe = frontier[key]+2
                if limit is None or probe <= limit:
                    frontier[key] = probe
                probe_delay[key] *= 2
                probe_after[key] = sweep+probe_delay[key]

            top = frontier[key] if limit is None else min(frontier[key], limit)
            choices = [n for n in range(1, top+1, step_for(domain, folder))
                       if n not in have and (n, domain, folder) not in blocked]
            if not choices:
                continue
            visits = attempted[key]
            def priority(n):
                return n + retry_penalty*visits.get(n, 0), visits.get(n, 0), n
            n = min(choices, key=priority)
            plans.append((priority(n), domain, folder))

        if not plans:
            # Filled or blocked frontier: wait for a later probe or a
            # concurrent catalog update instead of spinning.
            time.sleep(1)
            step += len(series)
            continue
        (_, _, n), domain, folder = min(plans)
        key = (domain, folder)
        visits = attempted[key]
        visits[n] = visits.get(n, 0)+1
        step += 1
        yield n, domain, folder
        snapshots[key] = catalog(folder, domain)


def degree_present(folder, domain, degree):
    """Consult current storage, including rules written by another search."""
    return any(row.degree == degree for row in catalog(folder, domain))


def size(dom, n):
    """Independent moments through n, using the sphere relation x²+y²+z²=1."""
    if dom == "sphere":
        return (n+1)**2
    if dom == "sphere3":
        return (n+1)*(n+2)*(2*n+3)//6
    if dom == "torus":
        return comb(n+3,3) - (comb(n-1,3) if n>=4 else 0)
    return comb(n+atlas.DIM[dom], atlas.DIM[dom])




@lru_cache(maxsize=256)
def full_symmetric_equations(dom, n):
    """Invariant polynomial dimension through degree n, without building a basis.

    S4 on tetrahedral barycentrics has elementary generators of degrees
    2,3,4 (the sum of barycentrics is fixed). B3 on a cube has generators
    of degrees 2,4,6 (symmetric polynomials in the squared coordinates).
    """
    generators = {"tetra": (2, 3, 4), "cube": (2, 4, 6)}[dom]
    counts = [1] + [0]*n
    for g in generators:
        for k in range(g, n+1):
            counts[k] += counts[k-g]
    return sum(counts)


def full_symmetric_workspace(dom, n):
    """Estimate principal dense matrix size, not total process RSS."""
    M = full_symmetric_equations(dom, n)
    # The simplex basis additionally constructs a degree-block Reynolds/SVD
    # projection with max_block+16 probes before any fit begins.
    if dom == "tetra":
        block = comb(n+2, 2)
        return M, max(M*M, block*max(block+16, 40))
    return M, M*M

def _exact_low_moment(dom, a):
    """Unnormalized rational monomial moments for small rank certificates."""
    if dom in ("square", "cube"):
        return prod(Fraction(0 if k % 2 else 2, k+1) for k in a)
    if dom in ("triangle", "tetra"):
        return Fraction(prod(factorial(k) for k in a), factorial(sum(a)+len(a)))
    raise ValueError(dom)


def _eliminate(matrix, pivot_columns):
    """Exact row elimination, returning rank and reduced matrix."""
    a = [list(row) for row in matrix]
    row = 0
    for col in range(pivot_columns):
        pivot = next((i for i in range(row, len(a)) if a[i][col]), None)
        if pivot is None:
            continue
        a[row], a[pivot] = a[pivot], a[row]
        v = a[row][col]
        a[row] = [x/v for x in a[row]]
        for i in range(len(a)):
            if i != row and a[i][col]:
                v = a[i][col]
                a[i] = [x-v*y for x,y in zip(a[i], a[row])]
        row += 1
        if row == len(a):
            break
    return row, a


@lru_cache(maxsize=None)
def _commutator_bound(dom, n):
    """Exact compressed multiplication (Möller-type) rank bound at n=3,5,7.

    Let E evaluate the degree-s polynomials, W be nonzero signed weights,
    and G=E.T W E the positive-definite exact moment Gram matrix. At odd
    degree 2s+1 the compressed multiplication matrices A_i=G^-1 E.T W
    diag(x_i) E are determined by exact moments. In node space the
    diagonal coordinate operators commute. Their off-diagonal blocks
    relative to the nondegenerate polynomial subspace and its
    W-orthogonal complement (dimension N-m) show
    rank([A_i,A_j]) <= 2(N-m). No positivity of individual weights or
    containment of nodes is required.
    """
    s = n//2
    d = atlas.DIM[dom]
    idx = [a for a in product(range(s+1), repeat=d) if sum(a) <= s]
    m = len(idx)
    gram = [[_exact_low_moment(dom, tuple(x+y for x,y in zip(a,b))) for b in idx] for a in idx]
    mats = []
    for i in range(d):
        h = [[_exact_low_moment(dom, tuple(x+y+(k==i) for k,(x,y) in enumerate(zip(a,b)))) for b in idx] for a in idx]
        rank, reduced = _eliminate([a+b for a,b in zip(gram,h)], m)
        if rank != m:
            raise ArithmeticError("singular exact moment Gram matrix")
        mats.append([row[m:] for row in reduced])
    best = m
    for i in range(d):
        for j in range(i):
            a,b = mats[i],mats[j]
            c = [[sum(a[k][l]*b[l][h]-b[k][l]*a[l][h] for l in range(m))
                  for h in range(m)] for k in range(m)]
            rank,_ = _eliminate(c,m)
            best=max(best,m+(rank+1)//2)
    return best



@lru_cache(maxsize=1)
def _pyramid_cubic_commutators():
    """Exact compression to centered linear polynomials on the pyramid."""
    import pyramid
    idx = [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
    def moment(a):
        i,j,k=a
        return sum(comb(k,b)*(-Fraction(1,4))**(k-b)*pyramid.moment(i,j,b)
                   for b in range(k+1))
    gram=[[moment(tuple(x+y for x,y in zip(a,b))) for b in idx] for a in idx]
    mats=[]
    for i in range(3):
        h=[[moment(tuple(x+y+(k==i) for k,(x,y) in enumerate(zip(a,b)))) for b in idx] for a in idx]
        rank,reduced=_eliminate([a+b for a,b in zip(gram,h)],4)
        if rank!=4:
            raise ArithmeticError("singular pyramid linear moment matrix")
        mats.append([row[4:] for row in reduced])
    comm=[]
    for i,j in ((0,1),(0,2),(1,2)):
        a,b=mats[i],mats[j]
        comm.append([[sum(a[k][l]*b[l][h]-b[k][l]*a[l][h] for l in range(4))
                      for h in range(4)] for k in range(4)])
    return gram,comm


def _pyramid_cubic_positive_lower():
    """A positive real cubic pyramid cubature must use at least six nodes.

    The centered P1 Gram matrix is positive diagonal, so normalization
    preserves the signs and support of the compressed commutators.
    Nonzero commutators exclude N=4. If N=5, the complement is 1D,
    and commuting actual coordinate multiplication operators imply
    [A_i,A_j] = -(b_i b_j^T - b_j b_i^T). The three nonzero commutator
    images are the xy, xz, yz planes; their intersections force b_i
    along the respective coordinate axes. Their upper-right entries
    are all positive, so each of three real pairwise products must be
    negative, a contradiction. Positivity, not containment, is used:
    an exterior positive formula is subject to the same restriction.
    """
    gram,comm=_pyramid_cubic_commutators()
    if not all(gram[i][i]>0 and all(not gram[i][j] for j in range(4) if j!=i) for i in range(4)):
        return 4
    for (i,j),C in zip(((1,2),(1,3),(2,3)),comm):
        if not (C[i][j]>0 and C[j][i]<0 and all(not C[k][l] for k in range(4)
                for l in range(4) if (k,l) not in ((i,j),(j,i)))):
            return 4
    return 6


def admissible_lower_bound(family, dom, n, quality):
    """Only proven necessary bounds, never a heuristic parameter count."""
    rank = size(dom, n//2)
    lower = rank + int(quality in ("NI", "NO"))
    reasons = ["moment matrix rank" + (" + a negative node" if quality in ("NI", "NO") else "")]
    def strengthen(value, reason):
        nonlocal lower
        if value > lower:
            lower = value
            reasons.append(reason)
    if n >= 3 and dom == "pyramid" and quality.startswith("P"):
        strengthen(_pyramid_cubic_positive_lower(), "positive pyramid cubic commutator sign obstruction")
    if n == 1 and quality == "PI" and dom in ("shell", "torus", "sphere", "sphere3"):
        strengthen(2, "centroid lies outside the domain")
    if n == 1 and quality == "PO" and dom not in ("shell", "torus", "sphere", "sphere3"):
        # A single node exact for constants and linears is the centroid.
        strengthen(2, "one-node rule must be the interior centroid")
    if dom == "disk" and n >= 6 and quality == "PI":
        # Easwaran, Fialkow and Petrovic (2006), Theorem 1.1,
        # doi:10.1016/j.cam.2005.02.001: no ten-node positive rule
        # supported on the closed unit disk is exact through degree six.
        # Moment rank excludes fewer than ten, and higher degrees inherit
        # this obstruction. Exterior and signed rules are not restricted.
        strengthen(11, "Easwaran–Fialkow–Petrovic disk degree-six bound")
    if n >= 3 and dom in ("square", "cube", "disk", "ball", "shell", "hyperball", "tesseract") + GAUSSIAN_DOMAINS:
        # Möller parity bound, valid also for signed/exterior rules:
        # for degree 2s+1 (the preceding odd degree if n is even), let
        # E evaluate all polynomials of degree <=s with parity s. Its
        # rank m is their dimension by the positive definite moment Gram
        # matrix. Multiplying by a generic linear form L gives LE with
        # rank >=m-1 (only the origin row can vanish); when s is odd the
        # origin row was already zero, hence rank m. Exactness makes E
        # and LE W-orthogonal since products have odd degree <=2s+1.
        # Invertibility of W gives N >= rank(E)+rank(LE). Zero weights
        # could simply be dropped, so cannot defeat the lower bound.
        s = (n-1)//2
        d = atlas.DIM[dom]
        m = sum(comb(k+d-1,d-1) for k in range(s%2,s+1,2))
        # In a closed spherical shell, interior rules cannot use the
        # origin, so the possible one-row rank loss cannot occur.
        origin_possible = dom != "shell" or quality in ("PO", "NO")
        strengthen(2*m-int(s%2==0 and origin_possible), "central parity evaluation rank (Möller)")
    if dom in ("disk", "plane_gauss") and n >= 9:
        # Verlinden and Cools (1992), Theorems 1 and 4, Section 5,
        # doi:10.1007/BF01385517. For degree 4k+1, equality in the
        # Möller bound requires origin plus k regular (2k+4)-gons.
        # Their exact radial polynomial test excludes equality for
        # k=2..20 on the uniform disk and k=2..25 on the Gaussian plane.
        # The theorem starts with arbitrary real nodes and weights;
        # therefore it also excludes signed and exterior formulas.
        # Degree monotonicity permits applying any proven lower degree,
        # without extrapolating beyond the published range.
        k = min((n-1)//4, 20 if dom == "disk" else 25)
        strengthen(k*(2*k+4)+2, "Verlinden–Cools circular Möller gap")
    if dom == "hyperball" and n >= 5 and quality == "PI":
        # Noskov and Schmid (2004), §5 and Table 1,
        # doi:10.1016/j.cam.2003.12.024. A 21-node degree-five
        # rule on the four-dimensional ball would yield a tight
        # spherical 5-design on S^3, which does not exist.
        # This is a lower bound, not a claim that a 22-node PI rule exists.
        strengthen(22, "Noskov–Schmid positive hyperball degree-five bound")
    if dom == "tesseract" and family in SYMMETRIC and n in (2,3):
        # B4 orbits of size <16 contain only the centre and axes (8).
        # Axis radius <=1 yields E[x_i^2] <=1/4, but exactness needs 1/3.
        strengthen(16, "B4 interior second moment requires a non-axis orbit")
    if n >= 3 and dom == "sphere":
        # The linear/quadratic rank argument remains valid on the sphere;
        # its polynomial relation prevents directly using the full-space
        # dimension in the preceding formula.
        strengthen(2*atlas.DIM[dom], "orthogonal linear/quadratic evaluation ranks")
    if dom == "sphere" and quality == "PI":
        # The S² bounds concern strictly positive weights at unit-sphere
        # points; never transfer them to signed or off-sphere rules.
        # Degree monotonicity permits the preceding odd degree when n is even.
        if n >= 3:
            m = (n-1)//2
            fisher = (m+1)*(m+2)
            strengthen(fisher, "positive spherical Fisher bound")
        if n >= 4:
            # At N=9, P2 evaluation is square and orthogonal, each weight
            # 1/9. A distinct node has inner product (-1 +/- sqrt(6))/5
            # with the other nodes (roots of K2). The linear moment would
            # force 4+3/(2*sqrt(6)) such plus roots, not an integer.
            strengthen(10, "no tight positive sphere degree-four formula")
        if n >= 6:
            # Gorbachev (2026), arXiv:2610.14287, Section 5.
            strengthen(18, "positive sphere degree-six bound (Gorbachev)")
        if n >= 7:
            # Cheng--Yu (2026), arXiv:2609.40210, Theorem 1.1 and §6.1.
            # Strict rational inequality is rounded by integer arithmetic.
            strengthen(fisher+2, "positive sphere Fisher gap (Cheng--Yu)")
            rational = (160*m*m+400*m+220)//147+1
            strengthen(rational, "positive sphere rational cap bound (Cheng--Yu)")
    if dom in ("sphere", "sphere3") and quality == "PI":
        # Exact positive unit-sphere rules only, never signed or outside.
        # DGS and Yudin (1997) apply also to arbitrary positive weights;
        # the latter uses a certified root bracket and cap integral.
        from spherical_lower_bound import dgs_bound, certified_bound
        ambient = atlas.DIM[dom]
        strengthen(dgs_bound(n, ambient), "positive spherical Fisher bound")
        strengthen(certified_bound(n, ambient), "positive spherical cap bound (Yudin)")
        # Andreev (2000), Theorem 1 and (3)--(5), explicitly applies
        # to positively weighted designs; exact rational certificate in
        # docs/hypersphere.md and the regression test. Higher p inherits.
        if dom == "sphere3" and n >= 11:
            strengthen(120, "positive S3 degree-11 bound (Andreev)")
        # Bannai--Damerell (1979), Theorem 1,
        # doi:10.2969/JMSJ/03110199: no tight spherical 2s-design
        # for s>=3 in ambient d>=3. For n>=2s, equality N=dim P_s
        # would give a square invertible evaluation matrix V satisfying
        # V.T W V=I in an orthonormal basis for normalized measure.
        # Hence W^{-1}=VV.T; its diagonal is the constant Christoffel
        # kernel dim P_s by rotational invariance. Thus all weights
        # are positive and equal to 1/N, forcing the forbidden design.
        # Signed rules already start at rank+1; exclude exterior scope.
        if n >= 6:
            strengthen(rank+1, "no tight even spherical design (Bannai--Damerell)")
        if dom == "sphere3":
            # At the odd Fisher bound N=2m, every open generic hemisphere
            # must contain m nodes: the signed linear-form Gram identity
            # forces both hemispheres to span the parity space. Hence nodes
            # are antipodally paired, and square parity evaluation forces
            # equal pair masses; odd exactness splits them equally. The
            # tight 5/7-design contradictions in docs/hypersphere.md then
            # apply also to arbitrary positive weights, without assuming
            # equal weights or symmetry. Higher degrees inherit the bounds.
            if n >= 5:
                strengthen(21, "no tight positive S3 degree-five formula")
            if n >= 7:
                strengthen(41, "no tight positive S3 degree-seven formula")
            from spherical_lower_bound import s3_polynomial_bound
            strengthen(s3_polynomial_bound(n), "positive S3 polynomial LP bound (Boyvalenkov–Nikova)")
    if n == 3 and dom == "tetra" and quality in ("PI","PO","NO"):
        # The tetrahedron's homogeneous barycentric cubic moment tensor
        # has an exact 5-term Hammer decomposition: barycentric columns
        # v_i = perms(1/2,1/6,1/6,1/6), plus centroid v_5; normalized
        # weights 9/20 on the first four, -4/5 on the centroid.
        # The first four columns form I/3 + J/6, invertible, and the
        # centroid is their average with all four coefficients nonzero.
        # Hence ANY four columns are independent; all factor matrices
        # (v,v,w*v) have Kruskal rank 4. Kruskal (1977), Thm 4a,
        # doi:10.1016/0024-3795(77)90069-6: 4+4+4 >= 2*5+2 implies
        # unique rank-5 decomposition up to column scaling/permutation.
        # Every alternative 5-node rule has the same tensor decomposition
        # since it integrates all products of three barycentric coordinates.
        # Barycentric sum 1 fixes the first two factors' scaling; the third
        # fixes the original weights. Thus every such rule is NI, never
        # exterior. This certificate allows a quality-specific lower bound.
        strengthen(6,"unique five-node tetrahedral cubic decomposition is NI")
    if dom == "triangle" and n >= 3 and n % 2:
        # For degree 2s+1 the uniform triangle's compressed multiplication
        # commutator has maximal skew rank 2*floor((s+1)/2), by the Jacobi
        # three-term recurrence (Rasputin 1983; Berens–Schmid 1992,
        # doi:10.1007/978-94-011-2646-5_3). See docs/triangle.md for the
        # explicit norm argument and the signed/exterior scope.
        s = (n-1)//2
        strengthen(comb(s+2, 2)+(s+1)//2, "triangle Möller commutator rank")
    if n in (3,5,7) and dom in ("triangle", "square", "tetra", "cube"):
        strengthen(_commutator_bound(dom,n), "exact multiplication commutator rank")
    if dom == "triangle" and family in SYMMETRIC and n >= 3 and quality == "PI":
        # S3 orbit sizes are 1 (unique centroid), 3 and 6. Fewer than six
        # nodes therefore consist of at most the centroid and one orbit
        # (a,a,1-2a). Write d=a-1/3 and m=its normalized total mass.
        # Exact E[e2]=1/4 and E[e3]=1/60 imply m*d^2=1/36,
        # m*d^3=-1/270, hence d=-2/15 and m=25/16>1, incompatible
        # with positive centroid weight (or no centroid).
        strengthen(6, "positive S3 cubic invariant bound")
    if dom == "triangle" and family in BOUNDARY and quality == "PI" and n >= 1:
        m = (n + 1) // 2
        if boundary_check.facet_degree(dom, n) == 2*m:
            # Xu (2011), Theorem 2.1, doi:10.1137/100792263:
            # restricting to bubble-weighted polynomials gives the interior
            # lower bound for the Jacobi weight xyz. The restriction also
            # holds when there are no vertices. Each edge must integrate
            # degree 2m. An edge with j nodes, k endpoints cannot exceed
            # degree 2j-k-1 (a nonnegative polynomial vanishing at every
            # node proves this). Full D3 symmetry has either all vertices
            # or none; counting shared vertices once gives >=3(m+1)
            # distinct boundary nodes in both cases. This is a necessary
            # bound, not an empirical expected count or existence claim.
            interior = m*(m-1)//2
            if n % 2 == 0:
                interior += (m-1)//2
            strengthen(interior + 3*(m+1), "Xu triangle boundary node lower bound")
    if dom == "sphere" and family in SYMMETRIC:
        # A nonzero vector has at least six images under the full signed
        # permutation group; the only smaller orbit, the origin, is not
        # on the sphere.
        strengthen(6, "minimum full-symmetry sphere orbit")
    return lower, "; ".join(reasons)


def _catalog_estimate(family, dom, n, rows):
    """Scale nearby same-family counts by moment dimension, favoring like parity."""
    if family == "gauss_legendre":
        return ((n+1)//2)**atlas.DIM[dom]
    if dom == "pentatope" and family in (PI, *SYMMETRIC) and n >= 3:
        return max(size(dom,n//2), 15 if n==3 else ceil(size(dom,n)/4))
    if dom == "tesseract" and family in (PI, *SYMMETRIC) and n >= 9:
        # B4 low-order orbit constraints and room for numerical reductions.
        # This is an estimate, not a mathematical lower bound.
        return max(size(dom, n//2), ceil(size(dom,n)/4))
    lower = size(dom, n//2)
    if family == "equal_weights" and dom in ("prism", "pyramid") and n >= 9:
        # Equal weights near corners can require much faster growth than
        # the moment count. Extrapolate the last two same-parity degrees.
        counts = {}
        for row in rows:
            if row.degree < n and (n-row.degree) % 2 == 0:
                counts[row.degree] = min(row.count, counts.get(row.degree, row.count))
        if len(counts) >= 2:
            a, b = sorted(counts)[-2:]
            if a >= 5 and n-b <= 2:
                slope = log(counts[b]/counts[a])/log(b/a)
                power = min(6, max(3, slope))
                return max(lower, round(counts[b]*(n/b)**power))
    if rows:
        near = sorted(rows, key=lambda r: (abs(r.degree-n)+(r.degree-n)%2, r.count))[:5]
        ratios = [r.count/size(dom, r.degree) for r in near]
        return max(lower, round(statistics.median(ratios)*size(dom, n)))
    dof = atlas.DIM[dom] - int(dom in ("sphere","sphere3","torus"))
    if family not in FIXED_WEIGHT_FAMILIES:
        dof += 1
    return max(lower, ceil(size(dom, n)/dof))


def estimate(family, dom, n, rows):
    """Use the shared empirical estimate as an additional cold-start hint.

    It changes the search centre, not admissible_lower_bound or a proof
    criterion. A larger nearby same-family estimate is retained; smaller
    candidates remain admissible and deletion/cap logic is unchanged.
    """
    if family in INTERPOLATION_FAMILIES:
        from add_interpolation import space_dimension
        return space_dimension(dom, n)
    if family in EMBEDDED_FAMILIES:
        from embedded_search import expected_counts
        return expected_counts(dom,n)[0]
    nearby = _catalog_estimate(family, dom, n, rows)
    from efficiency_reference import DIM, reference, applicable_factor
    if dom not in DIM:
        return nearby
    if family in BOUNDARY:
        geometry, weights = 5, 1
    elif family in ("equal_weights", "symmetric_equal_weights") or (family in ("theoretical_weights", "symmetric_theoretical_weights") and
                                       dom in ("sphere","sphere3","torus")):
        geometry, weights = (2 if family in SYMMETRIC_FIXED else 0), 2
    else:
        return nearby
    if applicable_factor(dom, n, geometry, weights) is None:
        return nearby
    target, _ = reference(dom, n, geometry, weights)
    return max(nearby, ceil(target-1e-10)) if target is not None else nearby


def deletion_starts(x, w):
    """Try merging the closest pair, then dropping weak and crowded nodes."""
    if len(w) < 2:
        return
    distances, neighbors = cKDTree(x).query(x, k=2)
    i = int(distances[:,1].argmin())
    j = neighbors[i,1]
    mass = w[i]+w[j]
    if abs(mass) > 1e-10*(abs(w[i])+abs(w[j])):
        points = x.copy()
        weights = w.copy()
        points[i] = (w[i]*x[i]+w[j]*x[j])/mass
        weights[i] = mass
        yield np.delete(points, j, axis=0), np.delete(weights, j)
    for k in dict.fromkeys([np.argmin(abs(w)), i, j, *np.argsort(abs(w)*distances[:,1])]):
        yield np.delete(x, k, axis=0), np.delete(w, k)


def resize(rule, count, rng):
    """Retain high-mass nodes or split the heaviest, then let Newton refit."""
    x = np.asarray(rule["nodes"], dtype=float)
    w = np.asarray(rule["weights"], dtype=float)
    if len(w) > count:
        keep = np.argsort(abs(w))[-count:]
        return x[keep], w[keep]
    while len(w) < count:
        i = np.argmax(abs(w))
        delta = rng.normal(0, 0.02, x.shape[1])
        w[i] *= 0.5
        w = np.append(w, w[i])
        x = np.vstack([x, x[i]+delta])
        x[i] -= delta
    return x, w


def negative_addition_starts(domain, x, w, count, rng, tries=3):
    """Continue a positive interior rule with a distinctly negative new mass.

    Choosing well-separated new points avoids artificial duplicates; the
    exact solver still has to restore every required moment. At least one
    added mass is pinned negative during these special warm fits.
    """
    extra = count-len(w)
    if extra < 1 or np.min(w) <= 0 or domain not in ("triangle", "square", "tetra", "cube"):
        return
    dim = atlas.DIM[domain]
    for _ in range(tries):
        points = x.copy()
        mass = np.full(extra, float(w.sum())*1e-4)
        mass[0] = -mass[0]
        for _ in range(extra):
            if domain in ("triangle", "tetra"):
                sample = rng.dirichlet(np.ones(dim+1),128)[:, :dim]
            else:
                sample = rng.uniform(-.95,.95,(128,dim))
            distances = cKDTree(points).query(sample)[0]
            points = np.vstack((points, sample[int(distances.argmax())]))
        weights = np.r_[w*(1-mass.sum()/w.sum()), mass]
        yield points, weights


def count_order(start, lower, upper, tries):
    """Try both sides of the estimate, with smaller counts first on a tie."""
    start = min(start, upper)
    for delta in range(tries+1):
        for count in dict.fromkeys([start-delta, start+delta]):
            if lower <= count <= upper:
                yield count


@lru_cache(maxsize=32)
def numerical_prism_warm_ready(folder, path, mtime_ns, size_bytes):
    """Recheck a locally proposed prism once per file revision.

    The ordinary numerical/family checks govern use as a coordinate start.
    The fingerprint invalidates the cache when another search changes a file.
    """
    try:
        check = runpy.run_path(str(folder / "check.py"))["check"]
        family_checks.check_file(folder, path, check)
        if not atlas.best_symmetric_rule(load_rule(path)):
            return False
    except (OSError, ValueError, KeyError, ArithmeticError, IndexError, TypeError):
        return False
    stamp = path.stat()
    return (stamp.st_mtime_ns, stamp.st_size) == (mtime_ns, size_bytes)


class Search:
    def __init__(self, folder, domain, degree, options, scratch):
        if not domain_supported(logical_family(folder), domain, getattr(options, "solver", "auto")):
            raise ValueError(f"Search is disabled for {folder.name}/{domain}.")
        self.folder = folder
        self.family = logical_family(folder)
        self.dom = domain
        self.n = degree
        self.args = options
        self.tmp = scratch
        self.meta = json.loads((folder/"family.json").read_text(encoding="utf8"))
        self.check = runpy.run_path(str(folder/"check.py"))["check"]
        self.rows = catalog(folder, domain)
        planned = getattr(options, "planned_estimate", None)
        if planned is None and RULES == ROOT / "rules" and folder.is_relative_to(RULES):
            from search_plan import FAMILIES, forecast, UNIFORM_WEIGHTS
            category = next((name for name, fid in FAMILIES.items() if fid == self.family), None)
            if category is not None:
                rows = self.rows
                if domain in UNIFORM_WEIGHTS and category in ("equal_weights", "theoretical_weights"):
                    sibling = "theoretical_weights" if category == "equal_weights" else "equal_weights"
                    rows = rows + catalog(family_directory(RULES, sibling), domain)
                planned = forecast(category, domain, degree, rows)[0]
        self.start = planned or estimate(self.family, domain, degree, self.rows)
        self.quality = self.meta.get("quality") or "PI"
        self.lower, self.lower_reason = admissible_lower_bound(self.family, domain, degree, self.quality)
        self.start = max(self.start, self.lower)
        # Domain requests supply a real inclusive maximum. The forecast
        # only chooses an initial count; it must not cap a requested search.
        self.max_points = getattr(options, "max_points", None)
        self.deadline = getattr(options, "deadline", float("inf"))
        self.upper = self.max_points if self.max_points is not None else self.start + options.tries
        if self.max_points is not None and self.family in INTERPOLATION_FAMILIES:
            from add_interpolation import space_dimension
            self.lower = max(self.lower, space_dimension(domain, degree))
            self.lower_reason = "complete polynomial interpolation dimension"
        self.embedding_limit = None
        self.embedding_max = self.max_points
        if self.family in EMBEDDED_FAMILIES:
            from embedded_economy import working_limit
            self.embedding_limit = working_limit(RULES, domain, degree, self.family == "symmetric_embedded")
            if self.embedding_limit is not None:
                self.embedding_max = min(self.embedding_max, self.embedding_limit[0]) if self.embedding_max is not None else self.embedding_limit[0]
                self.upper = min(self.upper, self.embedding_limit[0])
                print(f"Embedded evaluation cap {self.embedding_limit[0]} from {self.embedding_limit[1]} + {self.embedding_limit[2]}.", flush=True)
        self.dominance_cap = None
        self.dominance_source = None
        if domain == "sphere" and self.family in SYMMETRIC:
            self.dominance_source = self.proven_symmetric_dominator()
            if self.dominance_source is not None:
                self.dominance_cap = self.dominance_source.count - 1
                self.upper = min(self.upper, self.dominance_cap)
        if self.quality in ("NO", "PO"):
            # Exterior families must save points compared with positive baselines.
            classes = ("PI", "PO") if self.quality == "NO" else ("PI",)
            code = atlas.SYM[domain]
            saving_cap = None
            # Anchor the domain and degree components: a wildcard before
            # the degree can also match a lower-degree rule's point count.
            for path in domain_rule_files(RULES, domain, f"CA-{code}-{degree:02d}-*.json"):
                m = atlas.ID_RE.fullmatch(path.stem)
                if m and m[1] == code and int(m[2]) == degree and m[4] in classes:
                    # Symmetric NO is its own search objective; only an
                    # equally symmetric positive rule can bound this class.
                    # PO retains the documented global PI point-saving cap.
                    if self.quality == "NO" and self.family in SYMMETRIC_SIGNED:
                        if not atlas.best_symmetric_rule(load_rule(path)):
                            continue
                    cap = int(m[3])-1
                    saving_cap = cap if saving_cap is None else min(saving_cap,cap)
                    self.upper = min(self.upper,cap)
            # If a compact baseline provides a real point-saving limit
            # within the budget, try its largest useful count first and
            # then delete. This gives rare sign classes the most freedom.
            if saving_cap is not None and saving_cap <= self.upper and saving_cap >= self.lower:
                self.start = saving_cap
        if self.quality == "NI":
            # NI is its own family, not a point-saving exterior rule. A
            # nearby positive formula plus a pinned negative node is a
            # practical continuation start, even when N exceeds Best PI.
            counts = []
            for path in domain_rule_files(RULES, domain, f"CA-{atlas.SYM[domain]}-{degree:02d}-*.json"):
                m = atlas.ID_RE.fullmatch(path.stem)
                if m and m[1] == atlas.SYM[domain] and int(m[2]) == degree and m[4] == "PI":
                    counts.append(int(m[3]))
            if counts:
                self.upper = max(self.upper, min(counts)+1)
        if self.max_points is not None:
            self.upper = min(self.upper, self.max_points)
        self.start = max(self.lower, min(self.start, self.upper)) if self.upper >= self.lower else self.start
        # Save the original high-degree prism growth budget before compatible
        # incumbents can adjust self.start. It also guards exact sibling copies.
        self.prism_compact_cap = None
        if domain == "prism" and degree >= 25 and self.quality == "PI":
            self.prism_compact_cap = max(self.start, (int(1.10*self.start)//10)*10)
        self.skip_reason = None
        if self.upper < self.lower:
            self.skip_reason = (f"No admissible count within the point-saving limit: at least {self.lower} nodes "
                                f"required ({self.lower_reason}); allowed maximum {self.upper}.")
            if self.dominance_source is not None:
                self.skip_reason += f" A proven higher-degree rule {self.dominance_source.path.name} already covers this degree."
        self.best = None
        self.count = None
        self.boundary_cap = None
        self.symmetric_cap = None
        self.external_sym_source = None
        self.calls = 0

    def proven_symmetric_dominator(self):
        """A proved same-family higher-degree sphere rule is a strict cap.

        Do not trust filenames, stale proofs or proposed/unproved rules.
        """
        from prepare_pr_rules import is_proven_and_ready
        for row in sorted(self.rows, key=lambda r: (r.count, -r.degree)):
            if row.degree <= self.n or row.quality != "PI" or not is_proven_and_ready(row.path):
                continue
            source = load_rule(row.path)
            if (source.get("id"), source.get("family"), source.get("domain"),
                    source.get("degree"), source.get("quality"), source.get("points"),
                    source.get("symmetry")) == (
                    row.path.stem, self.family, self.dom, row.degree, "PI", row.count, "full"):
                return row
        return None

    def consider(self, path):
        """Check the serialized candidate before it can become the incumbent."""
        m = atlas.ID_RE.fullmatch(path.stem)
        if not m or int(m[2]) != self.n or m[1] != atlas.SYM[self.dom]:
            return
        count = int(m[3])
        lower_count = None
        if self.family in EMBEDDED_FAMILIES:
            try:
                candidate = load_rule(path)
                info = candidate["embedding"]
                count += len(info.get("extra_nodes",[]))
                lower_count = info["points"]
            except (OSError,ValueError,KeyError,TypeError):
                return
            if getattr(self, "embedding_limit", None) is not None and count > self.embedding_limit[0]:
                print(f"Rejected {path.name}: {count} distinct evaluations exceed independent cap {self.embedding_limit[0]}", flush=True)
                return
            if self.count is not None and (count,lower_count) >= (self.count,getattr(self,"embedded_lower_count",float("inf"))):
                return
        elif self.count is not None and count >= self.count:
            return
        if getattr(self,"max_points",None) is not None and count > self.max_points:
            print(f"Rejected {path.name}: requested maximum is {self.max_points} nodes", flush=True)
            return
        if self.quality != "PI" and count > self.upper:
            return
        if self.dominance_cap is not None and count > self.dominance_cap:
            return
        if self.boundary_cap is not None and count > self.boundary_cap:
            return
        if self.symmetric_cap is not None and count > self.symmetric_cap:
            return
        try:
            family_checks.check_file(self.folder, path, self.check)
        except (ValueError, KeyError, ArithmeticError, IndexError, TypeError) as error:
            print(f"Rejected {path.name}: {error}", file=sys.stderr)
            return
        self.best = path
        self.count = count
        if lower_count is not None:
            self.embedded_lower_count = lower_count
        print(f"Accepted {path.name}", flush=True)

    def fitted(self, x, w, method, reproduce=None):
        """Generate provenance for a fit performed by this driver."""
        rid = f"CA-{atlas.SYM[self.dom]}-{self.n:02d}-{len(w)}-{self.quality}-{self.meta['tag']}"
        script = f"rules/{ATLAS_FOLDERS[self.family]}/search.py"
        command = ["python", script, "--domain", self.dom, "--degree", str(self.n),
                   "--seed", str(self.args.seed), "--tries", str(self.args.tries)]
        command.extend(["--timeout", str(self.args.timeout), "--author", self.args.author, "--solver", getattr(self.args,"solver","auto"), "--starter", getattr(self.args,"starter","auto")])
        cap = getattr(self.args, "max_dense_elements", None)
        if cap is not None:
            command.extend(["--max-dense-elements", str(cap)])
        if getattr(self.args, "reproduce_command", None) is not None:
            script = self.args.reproduce_script
            command = None
        rule = dict(id=rid, family=self.family, domain=self.dom, degree=self.n,
                    dimension=atlas.DIM[self.dom], points=len(w), quality=self.quality,
                    nodes=x.tolist(), weights=w.tolist(), status="proposed", origin="found",
                    author=self.args.author, method=method,
                    reproduce=reproduce or dict(script=script, seed=self.args.seed, command=(self.args.reproduce_command if command is None else shlex.join(command))))
        if getattr(self,"max_points",None) is not None and len(w) > self.max_points:
            return
        if self.count is not None and len(w) >= self.count:
            return
        path = self.tmp/(rid+".json")
        write_rule(path, rule)
        self.consider(path)

    def run(self, script, *args, output="--out", retag=False):
        """Isolate legacy file writers, including Polyquad's secondary results."""
        self.timed_out = False
        timeout = min(self.args.timeout, getattr(self, "deadline", float("inf")) - time.monotonic())
        if timeout <= 0:
            self.timed_out = True
            return
        # Target count hints are bounded where a specialist exposes one.
        # Warm-rule paths are left intact; a solver may reduce a larger start.
        cap = getattr(self, "max_points", None)
        if cap is not None:
            bounded = list(args)
            count_flags = {"--target", "--max-target", "--max-points", "--max-nodes",
                           "--start-points", "--estimate", "--points"}
            for i, flag in enumerate(args):
                if flag not in count_flags:
                    continue
                j = i + 1
                while j < len(args):
                    try:
                        value = int(args[j])
                    except (ValueError, TypeError):
                        break
                    bounded[j] = min(value, cap)
                    j += 1
                    if flag != "--points":
                        break
            if "--min-points" in args and int(args[args.index("--min-points") + 1]) > cap:
                return
            args = tuple(bounded)
        if getattr(self, "quality", "PI") in ("NI","NO","PO"):
            timeout = min(timeout,getattr(self,"signed_deadline",float("inf"))-time.monotonic())
            if timeout <= 0:
                self.timed_out = True
                return
        if script == "sbp_collocated.py":
            self.facet_unavailable = False
            remaining = min(timeout, getattr(self, "boundary_deadline", float("inf")) - time.monotonic())
            if remaining <= 0:
                self.timed_out = True
                return
            timeout = remaining
            if "--compact-seconds" in args:
                i = args.index("--compact-seconds") + 1
                seconds = min(float(args[i]), max(.1, remaining - 5))
                args = tuple(seconds if j == i else arg for j, arg in enumerate(args))
                timeout = min(remaining, seconds + 5)
        if script == "neg_weight_search.py":
            remaining = min(timeout, getattr(self, "signed_deadline", float("inf")) - time.monotonic())
            if remaining <= 0:
                self.timed_out = True
                return
            if "--time-limit" in args:
                seconds = min(float(args[args.index("--time-limit")+1]), remaining*0.8)
                args = tuple(seconds if i == args.index("--time-limit")+1 else arg for i,arg in enumerate(args))
            else:
                seconds = remaining*0.8
                args = (*args, "--time-limit", seconds)
            # Leave startup and checkpoint time, without renewing the overall budget.
            timeout = min(remaining, seconds + max(2, seconds*0.15))
        self.calls += 1
        work = self.tmp/str(self.calls)
        work.mkdir()
        dest = work/"out"
        dest.mkdir()
        # Leave time for the eliminator to save its last successful reduction
        # before the hard subprocess deadline.
        if script == "minimal_sym_elim.py":
            args = (*args, "--time-limit", self.args.timeout*0.8)
        cmd = [sys.executable, str(CODE/script), *map(str, args)]
        if output is not None:
            cmd.append(output)
        cmd.append(str(dest))
        try:
            env = dict(os.environ)
            for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                env.setdefault(variable, "1")
            env["PYTHONUNBUFFERED"] = "1"
            result = subprocess.run(cmd, cwd=work, timeout=timeout, env=env,
                                    capture_output=True, text=True)
            success = result.returncode == 0 or (
                script == "minimal_sym_elim.py" and result.returncode == 1
                and "No orbit removal reduced" in result.stdout
            ) or (script in ("pyramid_po_search.py", "neg_weight_search.py")
                  and result.returncode == 1 and not result.stderr.strip())
            diagnostic = solver_diagnostic(result.stdout)
            if diagnostic:
                print(f"{script} output (exit {result.returncode}):\n{diagnostic}", flush=True)
            last_error = result.stderr.rstrip().splitlines()[-1] if result.stderr.strip() else ""
            if script == "sbp_collocated.py" and last_error.startswith((
                    "RuntimeError: failed to construct degree-", "RuntimeError: --lattice-start needs a proven")):
                self.facet_unavailable = True
                print(last_error.removeprefix("RuntimeError: ") +
                      "; changing the volume start cannot change the facet.", file=sys.stderr)
            elif script == "sbp_collocated.py" and last_error.startswith("RuntimeError: no tetra rule found"):
                print("Tetrahedral fit did not converge.", file=sys.stderr)
            elif script == "sbp_collocated.py" and last_error.startswith((
                    "RuntimeError: no square rule found", "RuntimeError: no triangle rule found",
                    "RuntimeError: no cube rule found")):
                # A budgeted nonlinear fit may legitimately return no rule. Keep
                # unexpected exceptions distinguishable from ordinary misses.
                print(last_error.removeprefix("RuntimeError: ") + ".", file=sys.stderr)
            elif script == "cubature_generic.py" and "--points" in args and "No solution found" in result.stdout:
                print(f"No fit at {args[args.index('--points')+1]} points.", flush=True)
            elif result.returncode and not success:
                print((result.stderr or result.stdout)[-400:], file=sys.stderr)
                if getattr(self.args, "strict_runtime", False):
                    # An ordinary no-fit exit (1 with no diagnostic error) is
                    # allowed; a crashed or misconfigured solver is not.
                    if result.returncode != 1 or result.stderr.strip():
                        raise RuntimeError(f"{script} failed (exit {result.returncode}): "
                                           + (result.stderr or result.stdout)[-400:])
        except subprocess.TimeoutExpired as exc:
            self.timed_out = True
            print(f"{script} timed out after {timeout:g}s", file=sys.stderr, flush=True)
            diagnostic = solver_diagnostic(exc.stdout)
            if diagnostic:
                print(f"{script} partial output before timeout:\n{diagnostic}", flush=True)
            diagnostic = solver_diagnostic(exc.stderr)
            if diagnostic:
                print(f"{script} partial stderr before timeout:\n{diagnostic}", file=sys.stderr, flush=True)
        if script == "ball_central_search.py":
            # The standalone solver saves compact [x,y,z,weight] rows.
            for path in sorted(dest.glob(f"ball_{self.n}_*.json")):
                rows = np.asarray(json.loads(path.read_text())["nodes"])
                self.fitted(rows[:, :3], rows[:, 3], "S3 start and antipodal pair deletion.")
        if script == "disk_search.py":
            for path in dest.glob("disk_*.json"):
                disk = json.loads(path.read_text())
                self.fitted(np.asarray(disk["nodes"]), np.asarray(disk["weights"]), "Dihedral disk orbit search.")
        if script in ("orbit_domain_search.py", "orbit_domain_lattice.py"):
            for path in sorted(dest.glob(f"{self.dom}-*-{self.n:02d}-*.json")):
                data = json.loads(path.read_text())
                rows = np.asarray(data["nodes"],dtype=float)
                if data["degree"] != self.n or len(rows) != data["points"]:
                    continue
                cap = getattr(self,"round_orbit_cap",None)
                if cap is not None and len(rows)>cap:
                    continue
                if atlas.quality(rows[:,-1].min(),atlas.margin(self.dom,rows[:,:-1])) != self.quality:
                    continue
                self.fitted(rows[:,:-1], rows[:,-1],
                            f"Search with {script}; complete orbit layouts and smaller point-count trials.")
        advanced = script in ("round_equal_search.py", "interpolatory_search.py", "collocated_4d.py", "ball_equal_free_search.py", "ball_equal_warm_thin.py", "ball_equal_gap_search.py", "ball_harmonic_search.py", "ball_lambert_pair_search.py", "sphere_grid_search.py", "disk_lambert_search.py", "prism_compact_extend.py", "prism_compact_fade.py", "tesseract_search.py", "pentatope_orbit_search.py", "four_d_warm_search.py")
        advanced = advanced or script in ("new_domain_symmetric.py", "ball_sbp_collocated.py", "disk_boundary_collocated_search.py", "hyperball_sbp.py", "prism_sbp_warm.py")
        advanced = advanced or script in ("equal_lm_4d.py", "tw4d_lm.py", "cone_tw_gap.py", "ball_tw_continue.py", "embedded_search.py",
                                "gaussian_search.py", "gaussian_symmetric_search.py", "gaussian_interpolation_search.py")
        for path in sorted(work.rglob("CA-*.json")):
            if self.family in SYMMETRIC_VARIANTS:
                rule = load_rule(path)
                if rule.get("domain") != self.dom or rule.get("degree") != self.n:
                    continue
                if self.family in SYMMETRIC_FIXED and rule.get("family") not in FIXED_WEIGHT_FAMILIES:
                    continue
                if rule.get("quality") != self.quality:
                    continue
                rule.pop("_symkey", None)
                rule.pop("_symorder", None)
                if not atlas.best_symmetric_rule(rule):
                    continue
                rid = f"CA-{atlas.SYM[self.dom]}-{self.n:02d}-{rule['points']}-{self.quality}-{self.meta['tag']}"
                rule["id"] = rid
                rule["family"] = self.family
                rule["status"] = "proposed"
                rule.pop("_symkey", None)
                rule.pop("_symorder", None)
                candidate = work / (rid+".json")
                write_rule(candidate, rule)
                self.consider(candidate)
            elif advanced or script == "pyramid_sbp.py":
                r = load_rule(path)
                if r.get("family") == self.family and r.get("domain") == self.dom and r.get("degree") == self.n:
                    # These native specialists already emit canonical family
                    # records, including literal-copy provenance where relevant.
                    self.consider(path)
            elif retag:
                rule = load_rule(path)
                if rule["domain"] != self.dom or rule["degree"] != self.n:
                    continue
                x = np.asarray(rule["nodes"])
                w = np.asarray(rule["weights"])
                if atlas.quality(w.min(), atlas.margin(self.dom, x)) != self.quality:
                    continue
                self.fitted(x, w, f"Search with {script} and smaller node or orbit trials.")
            elif self.family in FIXED:
                self.consider(path)
            else:
                # A solver command in a scratch directory is not a replay command.
                r = load_rule(path)
                if r["domain"] == self.dom and r["degree"] == self.n and r["family"] == self.family:
                    self.fitted(np.asarray(r["nodes"]), np.asarray(r["weights"]), r["method"])

    def formula(self):
        """The next smaller permitted grid has insufficient exact degree."""
        self.run("gauss_rules.py", "--domain", self.dom, "--orders", (self.n+1)//2)
        print(f"Smaller admissible grids cannot reach degree {self.n}.")

    def fit(self, count, starts=(), *, warm_only=False, source_labels=(), deadline=None, pin_negative=False):
        """Try the retained coordinates before seeded independent restarts."""
        if getattr(self, "max_points", None) is not None and count > self.max_points:
            return
        if time.monotonic() >= getattr(self, "deadline", float("inf")):
            return
        import gap_search
        tag = self.meta["tag"] if self.family in ("equal_weights", "theoretical_weights") else "MPC"
        result = gap_search.search(self.dom, self.n, tag, [count], self.args.seed+count,
                                   len(starts)+(0 if warm_only else self.args.tries), None, starts=starts, quality=self.quality,
                                   deadline=min(getattr(self,"signed_deadline",float("inf")), getattr(self,"deadline",float("inf")), deadline if deadline is not None else float("inf")),
                                   pin_negative=pin_negative)
        if result is not None:
            method = ("Neighboring atlas starts and projected Newton fits with normalized weights. "
                      "Refit after closest-pair merging and low-mass deletions.")
            if pin_negative:
                method += " One strictly negative mass remains fixed during this refinement."
            if source_labels:
                method += " Warm source rules: " + "; ".join(source_labels) + "."
            self.fitted(*result, method)

    def improved(self):
        """Use the specialist matching the actual family invariant; no fixed-weight relaxation."""
        if getattr(self.args, "solver", "auto") == "legacy" or self.quality != "PI":
            return False
        family, d, n = self.family, self.dom, self.n
        seconds = max(1, self.args.timeout-5)
        opts = ["--degree", n, "--family", family, "--seed", self.args.seed, "--tries", self.args.tries, "--seconds", seconds]
        eligible = [r for r in self.rows if r.quality == "PI"]
        if self.external_sym_source is not None:
            eligible.append(self.external_sym_source)
        if d == "disk" and family == "theoretical_weights":
            # Weights proportional to sqrt(1-r^2); nodes are lifted to a hemisphere.
            if size(d,n)**2 + size(d,n)*self.start <= dense_element_budget():
                self.run("fixed_weight_design_search.py", "--domain", "disk", "--weights", "theoretical",
                         "--budget", seconds, n)
            else:
                print("Disk theoretical-weight system exceeds dense budget.", file=sys.stderr)
            return True
        if d in ("prism", "pyramid") and family == "theoretical_weights":
            if size(d,n)**2 + size(d,n)*self.start*3 <= dense_element_budget():
                self.run("facet_theoretical_search.py", "--domain", d, "--degree", n,
                         "--target", self.start, "--tries", self.args.tries,
                         "--seed", self.args.seed, "--seconds", seconds)
            else:
                print("Facet theoretical-weight system exceeds dense budget.", file=sys.stderr)
            return True
        if d == "sphere" and family in ("equal_weights", "theoretical_weights"):
            # On the sphere, theoretical weights are exactly equal. A same-
            # or higher-degree sibling rule is a valid warm start; the
            # specialist still independently validates and reduces it.
            sibling = "theoretical_weights" if family == "equal_weights" else "equal_weights"
            eligible += [r for r in catalog(family_directory(RULES,sibling),d)
                         if r.quality == "PI" and r.degree >= n]
        eligible.sort(key=lambda r: (abs(r.degree-n),r.count))
        source = self.best or (eligible[0].path if eligible else None)
        if source is not None:
            opts += ["--from-rule", source]
        starter = getattr(self.args,"starter","auto")
        if d == "ball" and family == "equal_weights" and 13 <= n <= 20:
            # Exact common masses. Bound the
            # dense Cartesian Jacobian before invoking the adaptive solver.
            M = comb(n+3,3)-1
            if 3*M*max(self.start,ceil(M/3)) <= dense_element_budget(copies=5):
                self.run("ball_equal_free_search.py", *opts, "--points", self.start)
                return True
            print("Ball fixed-weight system exceeds dense budget.", file=sys.stderr)
        if d == "sphere" and family in (PI, *SYMMETRIC, "equal_weights", "theoretical_weights"):
            mode = "full" if family in SYMMETRIC else ("central" if n%2 else "free")
            # Central also supports even degrees, but preserve an explicit unrestricted alternative.
            if starter not in ("auto","lambert","qsc","fibonacci","healpix"):
                starter="auto"
            self.run("sphere_grid_search.py", *opts, "--mode", mode, "--grid", starter, "--points", self.start)
            cold_opts = opts[:-2] if source is not None else opts
            if self.best is None and source is not None:
                # A warm start may be incompatible with the required orbit
                # structure. Always give the independent grid a chance.
                self.run("sphere_grid_search.py", *cold_opts, "--mode", mode, "--grid", starter, "--points", self.start)
            if self.best is None and mode == "central" and family in (PI, "equal_weights", "theoretical_weights"):
                self.run("sphere_grid_search.py", *cold_opts, "--mode", "free", "--grid", starter, "--points", self.start)
            return True
        if d == "disk" and family in (PI,"minimal_fully_symmetric") and (n >= 7 or source is not None):
            if starter not in ("auto","rings","gauss","square","interleaved"):
                starter="auto"
            self.run("disk_lambert_search.py", *opts, "--starter", starter, "--target", self.start, "--max-nodes", max(self.upper, self.start+8))
            return True
        if d == "ball" and family in (*SYMMETRIC,PI):
            central = sum((l+1)*(l+2)//2 for l in range(0,n+1,2))
            if family == PI and starter in ("lambert-sc", "lambert-bcc", "lambert-fcc") and central*central+central*self.start*2 <= dense_element_budget():
                self.run("ball_lambert_pair_search.py", "--degree", n, "--points", self.start, "--starter", starter,
                         "--tries", self.args.tries, "--seed", self.args.seed, "--seconds", seconds)
                return True
            if family in SYMMETRIC or central*central+central*self.start*2 > dense_element_budget():
                if starter not in ("auto","mixed-shell","product","targeted","lambert-sc","lambert-bcc","lambert-fcc"):
                    starter="auto"
                # For PI this is an explicitly full-symmetric restricted candidate, not an unrestricted solution.
                if family == PI and source is not None:
                    r = load_rule(source)
                    if r.get("symmetry") != "full":
                        opts = opts[:-2]
                sphere_folder = self.folder if family in SYMMETRIC else family_directory(RULES,"minimal_fully_symmetric")
                self.run("ball_harmonic_search.py", *opts, "--starter", starter, "--start-points", self.start, "--sphere-family", sphere_folder)
                return True
        return False

    def facet_equal_search(self):
        """Warm-thin higher-degree prism supports; otherwise use the cold ladder."""
        if self.dom == "prism" and self.n >= 14 and (CODE / "prism_equal_thin.py").is_file():
            from prepare_pr_rules import is_proven_and_ready
            sources = [r for r in catalog(self.folder, self.dom)
                       if r.degree >= self.n and r.quality == "PI"
                       and is_proven_and_ready(r.path)]
            if sources:
                source = min(sources, key=lambda r: (r.degree-self.n,r.count))
                target = max(self.lower, min(self.start, self.upper, source.count-1))
                if target < source.count:
                    stride = max(1,min(100,(source.count-target)//4))
                    self.run("prism_equal_thin.py", "--source", source.path.resolve(),
                             "--degree", self.n, "--target", target, "--stride", stride,
                             "--seconds", max(1,int(self.args.timeout-5)), "--seed", self.args.seed,
                             "--nearest", "--separation", .0005,
                             "--stage-seconds", 45 if self.n >= 18 else 30)
                    if self.best is not None or self.timed_out:
                        return

        def attempt(count, *extra):
            print(f"{self.dom} {self.n} EQW trying {count} nodes", flush=True)
            self.run("facet_weight_search.py", self.dom, self.n, "EQW", count,
                     "--seed", self.args.seed, *extra)

        count = self.start
        for _ in range(self.args.tries):
            attempt(count)
            if self.best:
                break
            count = ceil(count*1.1)
        if not self.best:
            return
        stride = max(1, self.count//12)
        while stride:
            previous = self.count
            if previous-stride >= self.lower:
                attempt(previous-stride, "--reduce-from", self.best)
            if self.count == previous:
                stride //= 2

    def prism_compact_warm(self):
        """High-degree PI/full-symmetry searches use a compact D3h system.

        Above the ordinary dense-prism search budget, try degree elevation
        from nearby compatible full-symmetry rules in a compact orthogonal basis.
        Limit growth to 10% of the point estimate and never fall back to a
        much larger triangle x interval tensor construction.
        """
        from prepare_pr_rules import is_proven_and_ready

        cap = self.prism_compact_cap
        if self.symmetric_cap is not None:
            cap = min(cap, self.symmetric_cap)
        if self.count is not None:
            cap = min(cap, self.count-1)
        if cap < self.lower:
            if self.best is None:
                self.skip_reason = f"No admissible compact prism count below cap {cap}."
            return True
        candidates = []
        for path in domain_rule_files(RULES, "prism"):
            m = atlas.ID_RE.fullmatch(path.stem)
            if not m or m[1] != atlas.SYM["prism"] or m[4] != "PI":
                continue
            degree, count = int(m[2]), int(m[3])
            # An equal/higher-degree source can be reduced if it is already
            # compact; otherwise use the highest available lower-degree rule.
            if degree >= self.n and count <= cap + 12:
                rank = (0, count, -degree)
            elif degree < self.n and count < cap:
                rank = (1, -degree, count)
            else:
                continue
            candidates.append((rank, path))
        source = None
        source_count = 0
        source_kind = ""
        for _, path in sorted(candidates):
            try:
                row = load_rule(path)
                if (row.get("id"), row.get("domain"), row.get("quality"),
                        row.get("symmetry")) != (path.stem, "prism", "PI", "full"):
                    continue
                m = atlas.ID_RE.fullmatch(path.stem)
                if (row.get("degree"), row.get("points")) != (int(m[2]), int(m[3])):
                    continue
                if is_proven_and_ready(path):
                    source_kind = "proven"
                elif row.get("status") == "proposed" and int(m[2]) < self.n:
                    # A locally accepted earlier grade has not yet been
                    # submitted to CI. It is a useful coordinate start, not
                    # a proved incumbent or a source for an unchanged copy.
                    family = path_identity("rules/" + path.relative_to(RULES).as_posix())[0]
                    if family not in (PI, *SYMMETRIC) or row.get("family") != family:
                        continue
                    folder = family_directory(RULES, family)
                    stamp = path.stat()
                    if not numerical_prism_warm_ready(folder, path, stamp.st_mtime_ns, stamp.st_size):
                        continue
                    source_kind = "numerically checked, proof pending"
                else:
                    continue
                source = path
                source_count = row["points"] if row["degree"] < self.n else 0
                break
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
                continue
        if source is None:
            print("No compact compatible full-symmetric prism warm start; skipping dense/tensor fallback.",
                  file=sys.stderr)
            return True
        # A lower-degree start cannot be enlarged to a count below itself.
        target = min(cap, max(self.start, source_count))
        print(f"Compact D3h prism warm source {source.stem} ({source_kind}); target {target}, cap {cap}.",
              flush=True)
        incumbent = self.best
        self.run("prism_compact_extend.py", "--from-rule", source, "--family", self.family,
                 "--degree", self.n, "--target", target, "--max-target", cap,
                 "--tries", self.args.tries, "--seed", self.args.seed,
                 "--seconds", max(1, self.args.timeout*0.85))
        if self.n >= 29 and self.best is not None and self.best != incumbent:
            candidate = load_rule(self.best)
            if (candidate.get("domain"), candidate.get("degree"), candidate.get("family"),
                    candidate.get("quality"), candidate.get("symmetry")) == (
                    "prism", self.n, self.family, "PI", "full"):
                # The extension writes durable checkpoints. Continue only
                # from an actually accepted smaller candidate, with a modest
                # additional budget; consider() retains the incumbent on miss.
                self.run("prism_compact_fade.py", "--from-rule", self.best,
                         "--source-label", "results/" + self.best.name, "--family", self.family,
                         "--degree", self.n, "--tries", max(4, self.args.tries*3),
                         "--seconds", max(1, min(60, self.args.timeout*0.25)))
        # A miss is not permission to burn another full timeout on a giant,
        # unstructured fit or publish an inefficient tensor-grid result.
        return True

    def prism_pi_warm(self):
        """Use the globally best proven PI prism before a cold monomial fit."""
        from prepare_pr_rules import is_proven_and_ready

        self.compatible_symmetric_incumbent(require_full=False)
        if self.symmetric_cap is not None and self.symmetric_cap < self.lower:
            self.skip_reason = (f"No admissible count within the point-saving limit: at least {self.lower} "
                                f"nodes required ({self.lower_reason}); allowed maximum {self.symmetric_cap}.")
            print(self.skip_reason)
            return True
        if self.n >= 25:
            return self.prism_compact_warm()
        source = self.external_sym_source.path if self.external_sym_source else None
        if source is None:
            # Lower degrees supply coordinates only, never a relabelled rule.
            entries = []
            for path in domain_rule_files(RULES, "prism"):
                m = atlas.ID_RE.fullmatch(path.stem)
                if m and m[1] == atlas.SYM["prism"] and m[4] == "PI" and int(m[2]) < self.n:
                    entries.append(Entry(path, int(m[2]), int(m[3]), m[4]))
            for row in sorted(entries, key=lambda r: (-r.degree,r.count)):
                if is_proven_and_ready(row.path):
                    source=row.path;break
        if source is None:
            return False
        self.run("prism_pi_warm.py", "--from-rule", source, "--degree", self.n,
                 "--target", self.start, "--tries", self.args.tries,
                 "--seconds", max(1, self.args.timeout*0.85))
        # A compatible proof remains a valid incumbent even if every deletion
        # fails; a dominating higher-degree rule permits only a smaller result.
        return self.best is not None or self.external_sym_source is not None or getattr(self,"timed_out",False)

    def cross_quality_starts(self, count, rng):
        """Compact proved sibling starts for rare sign/containment classes.

        A positive exterior rule may be a much closer starting point for
        NO than an independent random cloud. For NI, projected PO starts or
        one-node reductions of PI rules are similarly useful. Keep the
        attempt budget small and never treat a source as an accepted rule.
        """
        from prepare_pr_rules import is_proven_and_ready
        preferences = {"NO": ("NO","PO","NI","PI"), "NI": ("NI","PO","PI","NO"),
                       "PO": ("PO","PI","NO","NI")}
        order=preferences.get(self.quality)
        if order is None:
            return [], []
        if not hasattr(self,"cross_quality_catalog"):
            self.cross_quality_catalog = []
            for path in domain_rule_files(RULES, self.dom, f"CA-{atlas.SYM[self.dom]}-*-*.json"):
                if path_identity("rules/" + path.relative_to(RULES).as_posix())[0] == self.family:
                    continue
                m=atlas.ID_RE.fullmatch(path.stem)
                if not m or m[1]!=atlas.SYM[self.dom] or m[4] not in order:
                    continue
                degree,nodes=int(m[2]),int(m[3])
                if abs(degree-self.n)<=2:
                    self.cross_quality_catalog.append((degree,nodes,m[4],path))
        candidates=[(abs(degree-self.n),order.index(q),abs(nodes-count),path)
                    for degree,nodes,q,path in self.cross_quality_catalog
                    if abs(nodes-count)<=max(4,count//10)]
        starts, labels=[],[]
        for _,_,_,path in sorted(candidates):
            if not is_proven_and_ready(path):
                continue
            rule=load_rule(path)
            if rule.get("domain")!=self.dom or rule.get("id")!=path.stem:
                continue
            x,w=np.asarray(rule["nodes"]),np.asarray(rule["weights"])
            if len(w)==count+1:
                from itertools import islice
                trials=list(islice(deletion_starts(x,w),2))
            else:
                trials=[resize(rule,count,rng)]
            # Keep one literal/merged positive start and one explicit
            # mixed-sign start; neither is accepted without the exact
            # family checker.
            for a,b in trials:
                starts.append((a.copy(),b.copy()))
                if self.quality.startswith("N") and np.min(b)>=0:
                    mass=b.copy()
                    k=int(np.argmin(mass))
                    mass[k]=-abs(mass[k])
                    if mass.sum()>0:
                        starts.append((a.copy(), mass*atlas.VOL[self.dom]/mass.sum()))
            labels.append("rules/"+path.relative_to(RULES).as_posix())
            if len(labels)>=2 or len(starts)>=4:
                break
        return starts[:4], labels

    def ni_continuation(self, rng, deadline):
        """Try the positive incumbent plus up to three new signed nodes."""
        from prepare_pr_rules import is_proven_and_ready
        if self.quality != "NI" or self.dom not in ("triangle", "square", "tetra", "cube"):
            return
        candidates = []
        code = atlas.SYM[self.dom]
        for path in domain_rule_files(RULES, self.dom, f"CA-{code}-{self.n:02d}-*.json"):
            m = atlas.ID_RE.fullmatch(path.stem)
            if m and m[1] == code and int(m[2]) == self.n and m[4] == "PI":
                candidates.append((int(m[3]), path))
        sources = []
        for count, path in sorted(candidates):
            if time.monotonic() >= deadline:
                return
            if count+1 > self.upper or not is_proven_and_ready(path):
                continue
            r = load_rule(path)
            if (r.get("domain"),r.get("degree"),r.get("quality")) != (self.dom,self.n,"PI"):
                continue
            x, w = np.asarray(r["nodes"]), np.asarray(r["weights"])
            if len(w) != count:
                continue
            if any(np.array_equal(x, old_x) and np.array_equal(w, old_w) for _,_,old_x,old_w in sources):
                continue
            sources.append((count, path, x, w))
            if len(sources) >= 2:
                break
        for extra in range(1,4):
            for count, path, x, w in sources:
                target = count+extra
                if target < self.lower or target > self.upper:
                    continue
                if time.monotonic() >= deadline:
                    return
                if size(self.dom,self.n)**2 + size(self.dom,self.n)*target*(atlas.DIM[self.dom]+1) > dense_element_budget():
                    continue
                starts = list(negative_addition_starts(self.dom,x,w,target,rng))
                if not starts:
                    continue
                label = "rules/"+path.relative_to(RULES).as_posix()
                print(f"Trying pinned negative continuation from {path.stem} at {target} nodes.",flush=True)
                try:
                    self.fit(target,starts,warm_only=True,source_labels=[label],deadline=deadline,pin_negative=True)
                except (np.linalg.LinAlgError,ValueError):
                    continue
                if self.best is not None:
                    return

    def pyramid_po_warm(self):
        """Try compact proved positive rules with a diagonal reflection."""
        if self.dom!="pyramid" or self.quality!="PO":
            return False
        from prepare_pr_rules import is_proven_and_ready
        paths=[]
        for family in (PI,"minimal_fully_symmetric","diallo_worku_2026"):
            paths.extend(row for row in catalog(family_directory(RULES,family),self.dom)
                         if row.degree==self.n and row.quality=="PI"
                         and self.upper < row.count <= self.upper+8
                         and size(self.dom,self.n)**2 + size(self.dom,self.n)*row.count*4 <= dense_element_budget())
        sources=[]
        for row in sorted(paths,key=lambda r:r.count):
            if is_proven_and_ready(row.path):
                sources.append(row.path)
                if len(sources)>=3:
                    break
        if not sources:
            return False
        args=["--degree",self.n,"--max-points",self.upper,
              "--seed",self.args.seed,"--seconds",max(0.1,self.args.timeout*0.25)]
        for source in sources:
            args += ["--from-rule",source]
        self.run("pyramid_po_search.py",*args)
        return self.best is not None

    def ball_pi_warm(self):
        """Try a compact proven sibling before a dense independent ball fit."""
        if (self.family != PI or self.dom != "ball" or self.n < 23
                or getattr(self.args, "solver", "auto") == "legacy"):
            return False
        self.compatible_symmetric_incumbent(require_full=False)
        if self.symmetric_cap is not None and self.symmetric_cap < self.lower:
            self.skip_reason = (f"No admissible count within the point-saving limit: at least {self.lower} "
                                f"nodes required ({self.lower_reason}); allowed maximum {self.symmetric_cap}.")
            print(self.skip_reason)
            return True
        source = self.external_sym_source
        if source is None or load_rule(source.path).get("symmetry") != "full":
            return False
        # A same-degree proven rule is already a legitimate incumbent; the
        # harmonic solver must perform a genuine orbit reduction to replace it.
        self.run("ball_harmonic_search.py", "--degree", self.n, "--family", self.family,
                 "--seed", self.args.seed, "--tries", max(4, self.args.tries),
                 "--seconds", max(1, self.args.timeout*0.85),
                 "--from-rule", source.path, "--starter", "auto",
                 "--start-points", self.start, "--sphere-family", family_directory(RULES,"minimal_fully_symmetric"))
        return self.best is not None or self.external_sym_source is not None

    def round_fixed_search(self):
        """Equal weights, and theoretical weights on closed surfaces: reuse an exact proven sibling."""
        from prepare_pr_rules import copy_rule_text, is_proven_and_ready

        if self.dom not in ("torus", "sphere3"):
            if self.family == "theoretical_weights":
                self.new_direct_search()   # non-constant density, no equal-weight sibling
                return
        sibling = "theoretical_weights" if self.family == "equal_weights" else "equal_weights"
        folder = family_directory(RULES, sibling) if self.folder.is_relative_to(RULES) else self.folder.parent / sibling
        rows = [r for r in catalog(folder,self.dom) if r.degree == self.n and r.quality == "PI"]
        for row in sorted(rows,key=lambda r:r.count):
            source = load_rule(row.path)
            if min(source["weights"]) != max(source["weights"]):
                continue
            if row.path.is_relative_to(RULES) and is_proven_and_ready(row.path):
                rid = f"CA-{atlas.SYM[self.dom]}-{self.n:02d}-{row.count}-PI-{self.meta['tag']}"
                candidate = self.tmp/(rid+".json")
                source_path = "rules/" + row.path.relative_to(RULES).as_posix()
                candidate.write_text(copy_rule_text(row.path.read_text(encoding="utf8"),source_path,rid,self.family),encoding="utf8")
                self.consider(candidate)
                if self.best:
                    print(f"Using proven equal-density sibling {source['id']}; no repeated search.",flush=True)
                    return
            elif source.get("status") == "proposed":
                print(f"Awaiting CI proof of equal-density sibling {source['id']}; not repeating its search.",flush=True)
                return
        if self.dom in ("shell","torus"):
            self.run("round_equal_search.py", "--domain", self.dom, "--degree", self.n,
                     "--family", self.family, "--seed", self.args.seed, "--tries", self.args.tries,
                     "--seconds", max(1,self.args.timeout-5))
        else:
            self.new_direct_search()

    def new_round_orbits(self, seconds, *, symmetric=False, boundary=False):
        """Dispatch the shell/torus orbit solver and validate its legacy output."""
        cap = min(self.count-1 if self.count is not None else self.start+self.args.tries*2+8,
                  self.symmetric_cap if self.symmetric_cap is not None else 10**12,
                  self.boundary_cap if self.boundary_cap is not None else 10**12)
        self.round_orbit_cap = cap
        if cap < self.lower:
            return
        if self.n>=9 and not symmetric and not boundary:
            self.run("orbit_domain_lattice.py", "--domain", self.dom, "--degrees", self.n,
                     "--seconds", max(.1,seconds*.8))
        else:
            group = (48 if self.dom=="shell" else 8) if symmetric or boundary else 1
            mode = ("--boundary",) if boundary else ()
            self.run("orbit_domain_search.py", "--domain", self.dom, "--degrees", self.n,
                     "--min-points", self.lower, "--max-points", cap, "--min-group", group,
                     "--seconds", max(.1,seconds*.6), "--tries", max(4,self.args.tries*2),
                     "--seed", self.args.seed, *mode)

    def new_direct_search(self, *, end=None):
        """Projected Newton warm and cold starts on the missing physical domains."""
        import gap_search
        deadline = end if end is not None else time.monotonic()+self.args.timeout
        rng = np.random.default_rng(self.args.seed)
        tag = self.meta["tag"] if self.family in ("equal_weights","theoretical_weights") else "MPC"
        if self.n==1 and self.quality=="PI" and self.dom in ("shell","torus","sphere3"):
            d = atlas.DIM[self.dom]
            p = np.zeros(d)
            p[0] = {"shell":.75,"torus":3.,"sphere3":1.}[self.dom]
            self.fitted(np.array([p,-p]),np.full(2,atlas.VOL[self.dom]/2),
                        "Exact equal-weight antipodal centroid pair.")
            return
        cap = min(self.upper, self.count-1 if self.count is not None else self.upper, self.symmetric_cap if self.symmetric_cap is not None else self.upper)
        # New PI rules can be copied from proven matching source families first.
        near = sorted(self.rows, key=lambda r: (abs(r.degree-self.n), r.count))
        if self.family == "theoretical_weights" and self.dom not in ("sphere", "sphere3", "torus"):
            # Equal-weight nodes are coordinates only; gap_search recomputes
            # every weight and fits the moments with the actual TW density.
            sibling = family_directory(RULES, "equal_weights")
            other = sorted(catalog(sibling, self.dom), key=lambda r: (abs(r.degree-self.n), r.count))
            near = near[:1] + other[:1] + near[1:2]
        for count in count_order(min(self.start,cap),self.lower,cap,self.args.tries):
            if time.monotonic()>=deadline:
                break
            if count>cap:
                continue
            if size(self.dom,self.n)**2 + size(self.dom,self.n)*count*(atlas.DIM[self.dom]+1)>dense_element_budget():
                continue
            central = self.dom in ("sphere3","torus","shell","ball","cylinder","hyperball") and self.n%2==1 and count%2==0 and self.quality.endswith("I")
            # Off-surface projected solutions must respect the algebraic surface,
            # and the available S3 proof supports antipodal or unisolvent systems.
            starts = [resize(load_rule(r.path),count,rng) for r in near[:2]]
            try:
                result = gap_search.search(self.dom,self.n,tag,[count],self.args.seed+count,
                                           self.args.tries+len(starts),None,central=central,starts=starts,
                                           quality=self.quality,deadline=deadline)
            except (ValueError,np.linalg.LinAlgError) as error:
                print(f"{self.dom} degree {self.n}: projected fit unavailable: {error}",flush=True)
                continue
            if result is not None:
                self.fitted(*result,"Projected moment fit with domain-aware surface/volume constraints and smaller point-count trials.")
                if self.best:
                    cap = min(cap,self.count-1)
                    if cap < self.lower:
                        break

    def theoretical_round_search(self):
        """Refit the new physical density, using previous coordinates first."""
        deadline = time.monotonic()+self.args.timeout
        near = sorted(self.rows, key=lambda row: (abs(row.degree-self.n), row.count))
        eqw = sorted(catalog(family_directory(RULES, "equal_weights"), self.dom),
                     key=lambda row: (abs(row.degree-self.n), row.count))
        if self.dom == "cone" and self.n > 1:
            source = ("--weighted-source", near[0].path) if near else ()
            equal = ("--source", eqw[0].path) if eqw else ()
            counts = list(count_order(self.start, self.lower, self.upper, self.args.tries))
            self.run("cone_tw_gap.py", "--degree", self.n, "--counts", *counts,
                     "--seed", self.args.seed, "--seconds", max(1, self.args.timeout*.6-5),
                     *source, *equal)
            if self.best:
                return
        if self.dom == "ball" and self.n > 1:
            # The pair eliminator requires genuinely antipodal input.
            # Even-degree jobs can release a higher odd-degree solution.
            warm = None
            for row in near[:8]:
                if row.count < 2:
                    continue
                x = np.asarray(load_rule(row.path)["nodes"])
                if np.max(cKDTree(x).query(-x)[0]) < 1e-8:
                    if self.n%2 or row.degree >= self.n:
                        warm = row
                        break
            if warm is not None:
                free = ("--free-warm",) if self.n%2 == 0 else ()
                start = self.start+(self.start%2)
                self.run("ball_tw_continue.py", "--degree", self.n, "--seed", self.args.seed,
                         "--start", start, "--source", warm.path,
                         "--seconds", max(1, self.args.timeout*.6-5), *free)
                if self.best:
                    return
        if time.monotonic() < deadline:
            self.new_direct_search(end=deadline)

    def new_pi_search(self):
        self.compatible_symmetric_incumbent(require_full=False)
        if self.symmetric_cap is not None and self.symmetric_cap < self.lower:
            return
        end = time.monotonic()+self.args.timeout
        if self.dom in ("shell","torus"):
            self.new_round_orbits(self.args.timeout*.65)
        # The axial continuation programs are particularly useful at high grades.
        if self.dom in ("cylinder","cone") and self.n>=5:
            rows = sorted((r for r in self.rows if r.degree<self.n and r.quality=="PI"),
                          key=lambda r:(-r.degree,r.count))
            if rows:
                cap = min(self.start+self.args.tries,self.count-1 if self.count is not None else self.upper)
                if cap>=max(self.lower,rows[0].count):
                    self.run(f"{self.dom}_degree_extend.py","--source",rows[0].path,"--degree",self.n,
                             "--points",cap,"--seed",self.args.seed,
                             "--seconds",max(1,(end-time.monotonic())*.65))
        if time.monotonic()<end:
            self.new_direct_search(end=end)

    def ball_fixed_search(self):
        """Use constant-density siblings and warm deletion before cold counts.

        The estimate is a starting guess, not an upper bound. Equal masses
        need more nodes than unrestricted weights, particularly near the
        boundary. A proven higher degree is the useful point-saving cap.
        """
        from prepare_pr_rules import copy_rule_text, is_proven_and_ready
        from ball_equal_warm_thin import paired_halves

        sibling = "theoretical_weights" if self.family == "equal_weights" else "equal_weights"
        sibling_folder = (family_directory(RULES, sibling) if self.folder.is_relative_to(RULES)
                          else self.folder.parent / sibling)
        rows = self.rows + catalog(sibling_folder, "ball")
        sources = []
        for row in sorted(rows, key=lambda r: (r.count, -r.degree, str(r.path))):
            if row.quality != "PI" or row.degree < self.n:
                continue
            if row.count < self.lower or not is_proven_and_ready(row.path):
                continue
            source = load_rule(row.path)
            if (source.get("id"), source.get("domain"), source.get("degree"),
                    source.get("points"), source.get("quality")) != (
                    row.path.stem, "ball", row.degree, row.count, "PI"):
                continue
            if max(source["weights"]) != min(source["weights"]):
                continue
            sources.append((row, source))
            if (row.degree == self.n
                    or (source.get("symmetry") == "full" and self.n <= 35)
                    or (paired_halves(np.asarray(source["nodes"])) is not None)):
                break
        # Same-degree compatible sibling: no numerical search is necessary.
        # Only adopt it if it also improves on any higher-degree incumbent.
        if sources and sources[0][0].degree == self.n:
            row, source = sources[0]
            if source.get("family") != self.family and row.path.is_relative_to(RULES):
                rid = f"CA-B3-{self.n:02d}-{row.count}-PI-{self.meta['tag']}"
                candidate = self.tmp / (rid + ".json")
                source_path = "rules/" + row.path.relative_to(RULES).as_posix()
                raw = row.path.read_text(encoding="utf8")
                candidate.write_text(copy_rule_text(raw, source_path, rid, self.family), encoding="utf8")
                self.consider(candidate)
                if self.best is not None:
                    print(f"Using proven equal-density sibling {source['id']}; no repeated search.", flush=True)
                    return
            elif source.get("family") == self.family:
                return
        if self.n < 13:
            self.free_search()
            return
        cap = min((row.count - 1 for row, _ in sources), default=None)
        if cap is not None:
            self.dominance_cap = cap
            if cap < self.lower:
                self.skip_reason = f"No admissible fixed-weight count below proven higher-degree cap {cap}."
                print(self.skip_reason, flush=True)
                return
        deadline = time.monotonic() + self.args.timeout
        # Reserve time for an independent adaptive ladder if warm fitting misses.
        # The specialist saves every successful reduction before its deadline.
        supported = []
        for row, source in sources:
            if source.get("symmetry") == "full" and self.n <= 35:
                supported.append((row, source, "full"))
            elif paired_halves(np.asarray(source["nodes"])) is not None:
                supported.append((row, source, "pairs"))
        if supported:
            row, source, mode = supported[0]
            seconds = max(1, int((deadline - time.monotonic()) * .8))
            print(f"Ball fixed-weight warm source {source['id']}; {mode} deletion, cap {cap}.", flush=True)
            opts = ("--degree", self.n, "--family", self.family, "--from-rule", row.path,
                    "--seed", self.args.seed, "--seconds", seconds,
                    "--max-removals", max(10, self.args.tries * 3))
            if mode == "full":
                self.run("ball_equal_gap_search.py", *opts, "--points", row.count, "--largest-first")
            else:
                counts = list(dict.fromkeys(
                    min(cap // 2 * 2, 2 * round(row.count * ratio / 2))
                    for ratio in (.885, .94, 1.0)))
                counts = [k for k in counts if k >= self.lower and k < row.count]
                if counts:
                    self.run("ball_equal_warm_thin.py", *opts, "--points", *counts, "--mode", "balanced")
            if self.best is not None:
                return
        seconds = int(deadline - time.monotonic()) - 3
        if seconds <= 0:
            return
        # A cold ladder explores materially different counts, not the old
        # estimate ±4 window. Start above the often-too-low estimate, and\n        # seek smaller counts only after giving viable ones a chance. The\n        # proven cap and real RAM limits still apply.
        counts = list(dict.fromkeys(2 * ceil(self.start * factor / 2)
                                   for factor in (1.40, 1.60, 2.0, 1.25, 1.1, 1.0)))
        if cap is not None:
            counts = list(dict.fromkeys(min(k, cap // 2 * 2) for k in counts))
        counts = [k for k in counts if k >= self.lower]
        if not counts:
            return
        common = ("--degree", self.n, "--family", self.family, "--points", *counts,
                  "--seed", self.args.seed, "--seconds", seconds,
                  "--max-removals", max(3, self.args.tries))
        if self.n <= 23:
            # A proven lower-degree rule can seed a split at a larger count.
            lower_source = next((r.path for r in sorted(rows, key=lambda r: (-r.degree,r.count))
                                 if r.degree < self.n and r.quality == "PI"
                                 and is_proven_and_ready(r.path)), None)
            opts = ("--from-rule", lower_source) if lower_source is not None else ()
            # The Cartesian solver performs its own available-RAM admission.
            self.run("ball_equal_free_search.py", *common, "--tries", self.args.tries, *opts)
        elif self.n <= 35:
            self.run("ball_equal_gap_search.py", *common, "--largest-first")
        else:
            print("Fixed-weight Ball search currently supports degree through 35; no dense fallback.", flush=True)

    def free_search(self):
        from itertools import islice
        if self.quality in ("NI","NO","PO"):
            self.signed_deadline = time.monotonic() + self.args.timeout
        if self.ball_pi_warm():
            return
        if self.family == PI and self.dom == "prism" and self.prism_pi_warm():
            return
        if self.pyramid_po_warm():
            return
        if self.improved() and self.best is not None:
            return
        rng = np.random.default_rng(self.args.seed)
        near = sorted(self.rows, key=lambda r: (abs(r.degree-self.n), r.count))
        d = self.dom
        n = self.n
        if d == "ball" and self.family == PI and n % 2 and 9 <= n <= 21:
            from ball_central_search import adaptive_pairs
            try:
                for x, w in adaptive_pairs(n, self.start, self.args.tries, self.args.seed):
                    self.fitted(x, w, "Projected S3 starts, scaled Legendre fit and antipodal pair deletion.")
            except np.linalg.LinAlgError as error:
                print(f"Ball pair fit lost numerical rank: {error}", file=sys.stderr)
            if self.best:
                return
        dense = size(d, n)**2 + size(d, n)*self.start*(atlas.DIM[d]+1)
        # Keep dense normal equations within a modest workspace per search.
        small = dense <= dense_element_budget() and (n <= 24 or self.quality in ("NI","NO","PO"))
        signed_small = self.quality.startswith("N") and small
        signed_completed = set()
        if small and self.quality == "NI" and n >= 11:
            self.ni_continuation(rng,min(self.signed_deadline,time.monotonic()+self.args.timeout*.2))
        deferred = {}
        # Probe nearby counts with the closest rule before spending the
        # restart budget on any one large ball fit.
        if small and near and self.family == "equal_weights" and d == "ball" and n >= 9:
            for count in count_order(self.start, self.lower, self.upper, self.args.tries):
                starts = [resize(load_rule(r.path), count, rng) for r in near[:2]]
                deferred[count] = starts[1:]
                try:
                    self.fit(count, starts[:1], warm_only=True)
                except np.linalg.LinAlgError:
                    small = False
                    break
                if self.best:
                    break
        schedule = [] if self.best is not None and self.quality == "NI" else list(count_order(self.start, self.lower, self.upper, self.args.tries))
        for index, count in enumerate(schedule):
            if time.monotonic() >= getattr(self, "signed_deadline", float("inf")):
                break
            count_deadline = getattr(self,"signed_deadline",float("inf"))
            if self.quality in ("NI","NO","PO"):
                now = time.monotonic()
                count_deadline = now + (count_deadline-now)/min(4,len(schedule)-index)
            if small and self.quality in ("NI","NO","PO"):
                starts, labels = self.cross_quality_starts(count,rng)
                if starts:
                    print(f"Trying {len(starts)} compact proved sibling starts at {count} nodes.",flush=True)
                    try:
                        warm_deadline = time.monotonic() + max(0,count_deadline-time.monotonic())*.4
                        self.fit(count,starts,warm_only=True,source_labels=labels,deadline=warm_deadline)
                    except (np.linalg.LinAlgError,ValueError):
                        pass
                    if self.best is not None:
                        break
            if signed_small:
                remaining = count_deadline - time.monotonic()
                if remaining <= 0:
                    continue
                # Spend the job budget across point counts as well as symmetry groups.
                seconds = max(.01,remaining*.6)
                self.run("neg_weight_search.py", "--domain", d, "--degree", n, "--points", count,
                         "--quality", self.quality, "--symmetry", "auto", "--seed", self.args.seed,
                         "--starts", self.args.tries, "--max-found", 1, "--time-limit", seconds)
                signed_completed.add(count)
                if getattr(self, "timed_out", False):
                    break
                if time.monotonic() >= self.signed_deadline:
                    break
            if self.count is None and small and time.monotonic()<count_deadline:
                starts = deferred.get(count)
                if starts is None:
                    starts = [resize(load_rule(r.path), count, rng) for r in near[:2]]
                try:
                    self.fit(count, starts, deadline=count_deadline)
                except np.linalg.LinAlgError:
                    # High-degree monomials can lose rank before orthogonal bases do.
                    small = False
            if self.count is not None or (not small and not signed_small):
                break
        if (self.count is None and min(self.start, self.upper) not in signed_completed
                and not (self.quality.startswith("N") and getattr(self,"timed_out",False))
                and time.monotonic() < getattr(self,"signed_deadline",float("inf"))):
            self.specialist()
        while self.count is not None and self.count > self.lower:
            if time.monotonic() >= getattr(self,"signed_deadline",float("inf")):
                break
            old = self.count
            if small:
                r = load_rule(self.best)
                drops = deletion_starts(np.asarray(r["nodes"]), np.asarray(r["weights"]))
                try:
                    if self.quality == "NI":
                        # Do not delete the only negative mass in the first
                        # warm deletion, then rediscover a positive rule.
                        drops = (z for z in drops if np.min(z[1])<0)
                        stop = time.monotonic() + max(0,self.signed_deadline-time.monotonic())*.35
                        self.fit(old-1, list(islice(drops,max(3,self.args.tries))),warm_only=True,
                                 pin_negative=True,deadline=stop)
                    else:
                        self.fit(old-1, list(islice(drops, max(3, self.args.tries))))
                except np.linalg.LinAlgError:
                    self.specialist(old-1)
            else:
                self.specialist(old-1)
            if self.count == old:
                # A failed single deletion need not exclude a smaller symmetric pair.
                if small and old-2 >= self.lower and old > 2:
                    x, w = next(deletion_starts(np.asarray(r["nodes"]), np.asarray(r["weights"])))
                    pairs = list(islice(deletion_starts(x, w), self.args.tries))
                    try:
                        if self.quality == "NI":
                            pairs = [z for z in pairs if np.min(z[1])<0]
                            stop = time.monotonic() + max(0,self.signed_deadline-time.monotonic())*.35
                            self.fit(old-2,pairs,warm_only=True,pin_negative=True,deadline=stop)
                        else:
                            self.fit(old-2, pairs)
                    except np.linalg.LinAlgError:
                        self.specialist(old-2)
                if self.count == old:
                    break

    def generic(self, count, symmetry):
        shape = {"triangle": "simplex", "tetra": "simplex", "pyramid": "pyramid"}.get(self.dom, "cube")
        self.run("cubature_generic.py", "--domain", shape, "--dim", atlas.DIM[self.dom],
                 "--degree", self.n, "--points", count, "--symmetry", symmetry,
                 "--seed", self.args.seed, retag=True)

    def specialist(self, target=None):
        """Use a structured solver when the dense fit stalls or becomes too large."""
        n = self.n
        d = self.dom
        count = target or min(self.start, self.upper)
        if d == "ball" and self.quality == "PI" and self.family not in ("equal_weights", "theoretical_weights"):
            central = sum((l+1)*(l+2)//2 for l in range(0,n+1,2))
            if central*central+central*count*2 > dense_element_budget():
                print("Central ball system exceeds dense budget.", file=sys.stderr)
                return
        if self.quality.startswith("N"):
            self.run("neg_weight_search.py", "--domain", d, "--degree", n, "--points", count,
                     "--quality", self.quality, "--symmetry", "auto", "--seed", self.args.seed, "--starts", self.args.tries, "--max-found", 1)
        elif self.family == "theoretical_weights" and d != "sphere":
            if d in ("disk", "prism", "ball", "shell", "cylinder", "cone", "hyperball"):
                self.run("gap_search.py", d, n, "TW", count, "--seed", self.args.seed)
            else:
                self.run("theoretical_weights.py", "--domain", d, "--degrees", n)
        elif self.family in ("equal_weights", "theoretical_weights"):
            if d in ("cube", "tetra"):
                self.run("equal_weights_search3d.py", d, "--degree", n, "--start", count,
                         "--max-points", target or self.upper)
            elif d == "square":
                self.run("equal_weights_square.py", "--degree", n, "--lattice", ceil(count**0.5))
            elif d == "triangle":
                self.run("equal_weights_triangle_sym.py", "--degree", n, "--m", ceil(count**0.5), "--reduce")
            elif d in ("disk", "sphere"):
                self.run(d+"_equal_search.py", n, count, retag=self.family == "theoretical_weights")
            else:
                self.run("gap_search.py", d, n, "EQW", count, "--seed", self.args.seed,
                         retag=self.family == "theoretical_weights")
        elif d == "prism":
            self.run("prism_search.py", n, count, "--attempts", self.args.tries, "--reduce")
        elif d == "ball":
            factor = count / ceil(size(d, n)/4)
            self.run("ball_central_search.py", "--degree", n, "--target", self.lower, "--s3", factor)
        elif d == "sphere":
            self.run("sphere_free_search.py", "--degree", n, "--fibonacci", count, output="--rule-dir")
        elif d == "disk":
            self.run("disk_search.py", "--degree", n, "--k", 2, "--max-nodes", target or self.upper)
        else:
            self.generic(count, "auto")

    def compatible_symmetric_incumbent(self, *, require_full=True, fixed=None):
        """Use only already-proven, family-compatible PI sources across the atlas.

        Higher exact degree is a point-saving bound and a possible warm start,
        never an excuse to relabel a rule with the requested degree. Same-grade
        copies keep the original numbers, source and reproduction metadata.
        """
        from prepare_pr_rules import copy_rule_text, is_proven_and_ready

        candidates = []
        for path in domain_rule_files(RULES, self.dom):
            m = atlas.ID_RE.fullmatch(path.stem)
            if m and m[1] == atlas.SYM[self.dom] and m[4] == "PI" and int(m[2]) >= self.n:
                candidates.append(Entry(path, int(m[2]), int(m[3]), m[4]))
        for row in sorted(candidates, key=lambda r: (r.count, -r.degree, str(r.path))):
            if self.prism_compact_cap is not None and row.count > self.prism_compact_cap:
                # The large-degree prism route deliberately avoids bloated
                # same-grade copies as well as oversized newly fitted rules.
                continue
            source = load_rule(row.path)
            # Most rules in the best-PI series are not fully symmetric; avoid
            # expensive proof/symmetry checks on those known mismatches.
            if require_full and self.dom not in ("disk","torus","cylinder","cone","plane_gauss") and source.get("symmetry") != "full":
                continue
            if fixed == "EQW" and np.ptp(source["weights"]) > 1e-15 * np.max(source["weights"]):
                continue
            if fixed == "TW" and not atlas.theoretical_weight_deviation(self.dom, np.asarray(source["nodes"]), np.asarray(source["weights"])) <= atlas.THEO_WEIGHT_TOL:
                continue
            if not is_proven_and_ready(row.path):
                continue
            raw = row.path.read_text(encoding="utf8")
            family = path_identity("rules/" + row.path.relative_to(RULES).as_posix())[0]
            if (source.get("id"), source.get("family"), source.get("domain"),
                    source.get("degree"), source.get("quality"), source.get("points")) != (
                    row.path.stem, family, self.dom, row.degree, "PI", row.count):
                continue
            if require_full and not atlas.best_symmetric_rule(source):
                continue
            if row.degree > self.n:
                self.symmetric_cap = row.count-1
                self.external_sym_source = row
                self.upper = min(self.upper, self.symmetric_cap)
                self.start = min(self.start, self.symmetric_cap)
                print(f"Proven higher-degree compatible rule {source['id']} sets a cap of {self.symmetric_cap} nodes.", flush=True)
                return
            if family == self.family:
                continue
            rid = f"CA-{atlas.SYM[self.dom]}-{self.n:02d}-{row.count}-PI-{self.meta['tag']}"
            exact = self.tmp/(rid+".json")
            source_path = "rules/" + row.path.relative_to(RULES).as_posix()
            exact.write_text(copy_rule_text(raw, source_path, rid, self.family), encoding="utf8")
            self.consider(exact)
            if self.best is not None:
                self.external_sym_source = row
                self.start = min(self.start, row.count-1)
                print(f"Using proven compatible {source['id']} incumbent; trying further orbit reduction.", flush=True)
                return

    def symmetric_signed_search(self):
        """Search full symmetry only; retain the normal quality and savings checks."""
        if self.dom not in BASIC and not (self.quality == "PO" and self.dom == "pyramid"):
            print("No dedicated full-symmetry signed/exterior solver for this domain yet.", flush=True)
            return
        self.signed_deadline = time.monotonic() + self.args.timeout
        for count in count_order(self.start, self.lower, self.upper, self.args.tries):
            if self.count is not None and count >= self.count:
                continue
            if time.monotonic() >= self.signed_deadline:
                break
            if self.quality == "PO":
                self.generic(count, "full")
            else:
                self.run("neg_weight_search.py", "--domain", self.dom, "--degree", self.n,
                         "--points", count, "--quality", self.quality, "--symmetry", "full",
                         "--seed", self.args.seed, "--starts", self.args.tries, "--max-found", 1)

    def symmetric_embedded_search(self):
        """Symmetry-constrained paired support search, distinct from unrestricted search."""
        d, q = self.dom, self.n
        seconds = max(1, self.args.timeout-5)
        if d in ("space_gauss", "hyperspace_gauss") and q in (3, 5, 7):
            self.run("gaussian_symmetric_embedded_joint.py", "--dim", atlas.DIM[d],
                     "--degree", q, "--cap", self.upper, "--seed", self.args.seed,
                     "--seconds", seconds)
        elif d in ("shell", "torus") and q == 3:
            self.run("embedded_shell_torus_low.py", "--domain", d)
        elif d == "shell" and q == 9:
            paths = [leaf for dom, leaf in domain_directories(RULES, "minimal_fully_symmetric") if dom == d]
            upper = next((p for leaf in paths for p in leaf.glob("CA-H3-09-58-PI-MSYM.json") if p.with_suffix(".proof").is_file()), None)
            lower = next((p for leaf in paths for p in leaf.glob("CA-H3-07-32-PI-MSYM.json") if p.with_suffix(".proof").is_file()), None)
            if upper is not None and lower is not None:
                self.run("embedded_shell_joint_orbits.py", "--upper", upper.resolve(),
                         "--lower", lower.resolve(), "--degree", q, "--seconds", int(seconds),
                         "--seed", self.args.seed, "--augment", "both")
        elif (d == "sphere3" and q == 5) or (d == "sphere" and q in (9, 11)):
            self.run("surface_embedded_orbits.py", "--domain", d, "--degree", q)
        if self.best is not None:
            return
        if (CODE / "embedded_symmetric_search.py").is_file():
            self.run("embedded_symmetric_search.py", "--domain", self.dom, "--degree", self.n,
                     "--seed", self.args.seed, "--seconds", max(1, self.args.timeout-5),
                     *(["--max-evaluations", self.embedding_max] if self.embedding_max is not None else []))
        else:
            print("No dedicated symmetric embedded solver for this domain yet.")

    def symmetric_interpolation_search(self):
        """Use a complete, unisolvent symmetric node set or report no fit."""
        if (CODE / "symmetric_interpolation_search.py").is_file() and (self.dom in ("triangle", "tetra", "pentatope") or (self.dom, self.n) in (("cone", 1), ("prism", 2))):

            self.run("symmetric_interpolation_search.py", "--domain", self.dom, "--degree", self.n,
                     "--seed", self.args.seed, "--seconds", max(1, self.args.timeout-5))
        elif (CODE / "symmetric_axial_interpolation.py").is_file() and (
                self.dom == "prism" and self.n >= 3 and self.n % 6 != 1
                or self.dom == "pyramid" and self.n in (4, 6)):
            self.run("symmetric_axial_interpolation.py", "--domain", self.dom, "--degree", self.n,
                     "--seed", self.args.seed, "--seconds", max(1, self.args.timeout-5))
        elif (CODE / "cone_symmetric_interpolation.py").is_file() and self.dom == "cone" and 2 <= self.n <= 5:
            self.run("cone_symmetric_interpolation.py", "--degree", self.n,
                     "--seed", self.args.seed, "--seconds", max(1, self.args.timeout-5))
        else:
            print("No dedicated symmetric interpolation solver for this domain yet.")

    def symmetric_fixed_search(self):
        """Only complete symmetry orbits; accept candidates with both fixed-weight and full symmetry checks."""
        equal = self.family == "symmetric_equal_weights" or self.dom in ("sphere", "sphere3", "torus")
        mode = "EQW" if equal else "TW"
        self.compatible_symmetric_incumbent(fixed=mode)
        cap = min(self.upper, self.count-1 if self.count is not None else self.upper,
                  self.symmetric_cap if self.symmetric_cap is not None else self.upper)
        if cap < self.lower:
            return
        d, q = self.dom, self.n
        seconds = max(1, self.args.timeout-5)
        if equal and d in GAUSSIAN_DOMAINS:
            self.run("gaussian_equal_orbits.py", "--domain", d, "--degree", q,
                     "--min-n", self.lower, "--max-n", cap, "--seed", self.args.seed,
                     "--seconds", int(seconds))
        elif equal and d == "triangle":
            self.run("equal_weights_triangle_sym.py", "--degree", q, "--m", ceil(cap**.5), "--reduce")
        elif equal and d == "square":
            self.run("equal_weights_square.py", "--degree", q, "--lattice", ceil(cap**.5), "--sym", "d4")
        elif equal and d == "cube" and symmetric_fixed_solver_available(self.family, d, q):
            self.run("cube_equal_orbit_layout.py", "--degree", q, "--max-points", cap,
                     "--seed", self.args.seed, "--seconds", seconds)
        elif equal and d == "hyperball" and symmetric_fixed_solver_available(self.family, d, q):
            self.run("hyperball_shell_equal_continue.py", "--degree", q, "--cap", cap,
                     "--seed", self.args.seed, "--seconds", seconds)
        elif equal and d == "ball":
            self.run("ball_equal_orbit_search.py", "--degree", q, "--points", cap,
                     "--seed", self.args.seed, "--seconds", int(seconds))
        elif equal and d == "torus" and q <= 19:
            # Try independent fixed-weight Fourier orbit layouts; spend the
            # bounded budget on counts near the estimate and the incumbent.
            counts = list(range(max(2, self.lower + self.lower % 2), cap + 1, 2))
            if len(counts) > 12:
                near = sorted(counts, key=lambda n: abs(n - self.start))[:6]
                counts = sorted(set(near + counts[-6:]))
            old_count = self.count
            if counts:
                self.run("torus_equal_d2h_rings.py", "--degree", q, "--seed",
                         self.args.seed, "--seconds", int(seconds), "--counts", *counts)
            if self.count == old_count and not self.timed_out:
                self.round_orbit_cap = cap
                self.run("orbit_domain_search.py", "--domain", d, "--degrees", q,
                         "--equal", "--min-group", 8, "--min-points", self.lower,
                         "--max-points", cap, "--seconds", seconds, "--seed", self.args.seed)
        elif equal and d in ("shell", "torus"):
            self.round_orbit_cap = cap
            self.run("orbit_domain_search.py", "--domain", d, "--degrees", q, "--equal",
                     "--min-group", 48 if d == "shell" else 8, "--min-points", self.lower,
                     "--max-points", cap, "--seconds", seconds, "--seed", self.args.seed)
        elif equal and d == "sphere" and symmetric_fixed_solver_available(self.family, d, q):
            self.run("sphere_equal_full_orbits.py", "--degree", q, "--min-n", self.lower,
                     "--max-n", cap, "--seed", self.args.seed, "--seconds", seconds, "--family", self.family)
        elif equal and d == "disk" and (CODE / "disk_mixed_regular_rings.py").is_file():
            self.run("disk_mixed_regular_rings.py", "--degree", q, "--max-points", cap,
                     "--seed", self.args.seed, "--seconds", seconds)
        elif equal and d == "cone" and 10 <= q <= 13 and (CODE / "cone_equal_rings_continue.py").is_file():
            warm = []
            sources = [r for r in catalog(self.folder, d) if r.degree <= q and r.quality == "PI"]
            for source in sorted(sources, key=lambda r: (q-r.degree, r.count)):
                rule = load_rule(source.path)
                if "horizontal" in rule.get("method", "").lower() and "ring" in rule.get("method", "").lower():
                    warm = ["--warm", source.path.resolve()]
                    break
            self.run("cone_equal_rings_continue.py", "--degrees", q, "--seconds", int(seconds),
                     "--max-points", cap, "--seed", self.args.seed, *warm)
        elif equal and d == "cylinder" and q in (15, 17, 19) and (CODE / "cylinder_equal_warm.py").is_file():
            sources = [r for r in catalog(self.folder, d)
                       if r.degree < q and r.count < cap and r.quality == "PI"]
            if sources:
                source = min(sources, key=lambda r: (q-r.degree, r.count))
                self.run("cylinder_equal_warm.py", "--source", source.path.resolve(),
                         "--degree", q, "--max-points", cap, "--seed", self.args.seed,
                         "--seconds", int(seconds))
        elif equal and d in ("cone", "cylinder") and symmetric_fixed_solver_available(self.family, d, q):
            self.run(d+"_equal_rings.py", "--degrees", q, "--seconds", seconds, "--seed", self.args.seed)
        elif d == "prism" and 3 <= q <= 8 and (CODE / "prism_fixed_product_search.py").is_file():
            layout = ("--dense-start",) if equal and q >= 7 else ()
            self.run("prism_fixed_product_search.py", "--degree", q, "--max-points", cap,
                     "--mode", mode, "--seed", self.args.seed, "--seconds", seconds, *layout)
        elif d in ("prism", "pyramid"):
            if d == "prism" and q >= 9 and (CODE / "prism_fixed_continue.py").is_file():
                # A higher degree needs more independent orbit parameters; a
                # fixed-orbit refit alone cannot create them. Warm from a
                # smaller proved fixed-weight rule, then add and thin full orbits.
                sources = [r for r in catalog(self.folder, d)
                           if r.degree < q and r.count < cap and r.quality == "PI"
                           and r.path.with_suffix(".proof").is_file()]
                if sources:
                    source = min(sources, key=lambda r: (q-r.degree, r.count))
                    slack = 33 if equal and q >= 10 else 24 if q >= 16 else 16 if q >= 14 else 0
                    # Larger systems need more than the equation-count minimum
                    # and longer fits; discourage coalescing complete orbits.
                    fit_seconds = min(45, 12 + 5 * max(0, q-12))
                    self.run("prism_fixed_continue.py", "--from-rule", source.path.resolve(),
                             "--degree", q, "--mode", mode, "--max-points", cap, "--seconds", int(seconds),
                             "--seed", self.args.seed, "--slack", slack, "--fit-seconds", fit_seconds,
                             "--orbit-sep", 0.00008 if q >= 16 else 0.0005 if q >= 14 else 0.)
                    return
            if equal and d == "pyramid" and q <= 8:
                # Independent layouts for low-degree gaps; retain the
                # existing warm refitter if time remains and no gain is found.
                old_count = self.count
                self.run("pyramid_eqw_orbit_layout_r31.py", "--degree", q,
                         "--min", self.lower, "--max", cap, "--seed", self.args.seed,
                         "--seconds", int(seconds), "--spread")
                if self.count != old_count or self.timed_out:
                    return
            # Both refitters hold the full orbit structure, with fixed node weights.
            sources = [p for p in domain_rule_files(RULES, d) if p.with_suffix(".proof").is_file()]
            for path in sorted(sources, key=lambda p: (abs(int(atlas.ID_RE.fullmatch(p.stem)[2])-q), abs(int(atlas.ID_RE.fullmatch(p.stem)[3])-cap))):
                rule = load_rule(path)
                if rule.get("quality") == "PI" and atlas.best_symmetric_rule(rule):
                    self.run(d+"_fixed_orbit_refit.py", "--from-rule", path.resolve(),
                             "--degree", q, "--mode", mode, "--seconds", seconds,
                             "--tries", self.args.tries)
                    break
        elif not equal and d == "disk" and symmetric_fixed_solver_available(self.family, d, q):
            self.run("disk_theoretical_orbits.py", "--degree", q, "--max-points", cap,
                     "--min-points", self.lower, "--seconds", seconds, "--seed", self.args.seed)
        elif not equal and d == "triangle" and symmetric_fixed_solver_available(self.family, d, q):
            self.run("triangle_theoretical_orbits.py", "--degree", q, "--max-n", cap,
                     "--min-n", self.lower, "--seed", self.args.seed, "--seconds", seconds, "--mixed-first")
        elif not equal and d in ("ball", "shell") and symmetric_fixed_solver_available(self.family, d, q):
            warm = []
            if q >= 13:
                sources = [r for r in catalog(self.folder, d)
                           if r.degree < q and r.count < cap and r.quality == "PI"]
                if sources:
                    source = min(sources, key=lambda r: (q-r.degree, r.count))
                    warm = ["--warm", source.path.resolve()]
            self.run("spherical_density_orbits.py", "--domain", d, "--degree", q,
                     "--min-points", self.lower, "--max-points", cap, "--seed", self.args.seed, "--seconds", seconds,
                     *(["--balanced"] if q>=11 else []), *warm)
        elif not equal and d == "hyperball" and symmetric_fixed_solver_available(self.family, d, q):
            warm = []
            for family in ("minimal_fully_symmetric", "symmetric_equal_weights", self.family):
                sources = [r for r in catalog(family_directory(RULES, family), d)
                           if r.degree <= q and r.quality == "PI" and r.path.with_suffix(".proof").is_file()]
                if sources:
                    source = min(sources, key=lambda r: (q-r.degree, abs(r.count-cap)))
                    warm.extend(("--source", source.path.resolve()))
            self.run("hyperball_shell_theoretical.py", "--degree", q, "--cap", cap,
                     "--seed", self.args.seed, "--seconds", seconds, *warm)
        elif not equal and d == "square":
            self.run("theoretical_weights_sym.py", "--domain", d, "--degrees", q)
        elif not equal and d == "cone" and (CODE / "cone_theoretical_orbits.py").is_file():
            self.run("cone_theoretical_orbits.py", "--degrees", q, "--min-points", self.lower, "--max-points", cap,
                     "--seed", self.args.seed, "--seconds", int(seconds))
        elif not equal and d == "cylinder" and (CODE / "cylinder_theoretical_rings.py").is_file():
            sources = [r for r in catalog(self.folder, d)
                       if r.degree < q and r.count < cap and r.quality == "PI"] if q >= 13 else []
            if sources and (CODE / "cylinder_theoretical_warm.py").is_file():
                source = min(sources, key=lambda r: (q-r.degree, r.count))
                self.run("cylinder_theoretical_warm.py", "--source", source.path.resolve(),
                         "--degree", q, "--max-points", cap, "--seed", self.args.seed,
                         "--seconds", int(seconds))
            else:
                self.run("cylinder_theoretical_rings.py", "--degree", q, "--max-points", cap,
                         "--seed", self.args.seed, "--seconds", int(seconds))
        elif not equal and d == "cube" and ((3 <= q <= 13 and cap <= 350) or (q == 15 and cap <= 450)) and (CODE / "cube_theoretical_orbit_layout.py").is_file():
            self.run("cube_theoretical_orbit_layout.py", "--degree", q, "--max-points", cap,
                     "--seed", self.args.seed, "--seconds", int(seconds))
        elif not equal and d in ("cube", "tetra"):
            # The legacy orbit fit accepts the output directory positionally.
            scale = ((q+1)/2)**3 if d == "cube" else ceil(comb(q+3,3)/4)
            self.run("theoretical_weights_oh.py" if d == "cube" else "theoretical_weights_s4.py",
                     q, cap/scale, .02, output=None)
        else:
            print("No dedicated full-symmetry fixed-weight solver for this domain yet.", flush=True)

    def symmetric(self):
        """Remove full orbits, with lower-dimensional specializations on stalled fits."""
        d = self.dom
        n = self.n
        if self.improved():
            if self.best is not None or d in ("sphere","ball","disk"):
                return
        if d == "disk":
            self.run("disk_search.py", "--degree", n, "--k", 2, "--max-nodes", self.upper)
            return
        if d == "prism":
            if n >= 25:
                self.prism_compact_warm()
                return
            # Start by reducing the closest proven compact prism rather than
            # repeatedly building a much larger triangle x interval product.
            warm = self.best or (self.external_sym_source.path if self.external_sym_source else None)
            if warm is None:
                from prepare_pr_rules import is_proven_and_ready
                nearby = sorted((r for r in self.rows if r.quality == "PI" and r.degree >= n),
                                key=lambda r: (r.degree-n, r.count))
                warm = next((r.path for r in nearby if is_proven_and_ready(r.path)), None)
            budget = ("--time-limit", max(1, self.args.timeout*0.85), "--max-attempts", max(8, self.args.tries*8))
            if warm is not None:
                self.run("prism_full_reduce.py", "--from-rule", warm, "--degree", n, *budget, retag=True)
                return
            triangles = catalog(self.folder, "triangle")
            candidates = [r for r in triangles if r.degree >= n and r.quality == "PI"]
            if candidates:
                order = (n+2)//2
                start = min(candidates, key=lambda r: abs(order*r.count-self.start))
                self.run("prism_full_reduce.py", start.path, "--degree", n, *budget, retag=True)
            else:
                print(f"Need a PI triangle rule of degree >= {n} in {self.family}.", file=sys.stderr)
            return
        eligible = [r for r in self.rows if r.degree >= n and r.quality == "PI"]
        if self.external_sym_source is not None:
            eligible.append(self.external_sym_source)
        source = min(eligible, key=lambda r: (abs(r.count-self.start), r.degree), default=None)
        if d == "sphere":
            if source is None:
                source = max((r for r in self.rows if r.quality == "PI"),
                             key=lambda r: r.degree, default=None)
            if source:
                self.run("sphere_orbit_search.py", "--degree", n, "--from-rule", source.path,
                         "--seed", self.args.seed, output="--rule-dir", retag=True)
            else:
                print(f"Need a PI sphere rule in {self.family}.", file=sys.stderr)
            return
        if d == "ball":
            if source:
                self.run("low_degree_orbits.py", source.path, "--degree", n, retag=True)
            if not self.best:
                self.run("ball_symmetric_search.py", "--degree", n, "--targeted",
                         "--start-points", self.start, retag=True)
            return
        if d == "pyramid" and 11 <= n <= 16:
            self.run("pyramid_orbits.py", n, "--estimate", self.start, "--tries", self.args.tries,
                     "--seed", self.args.seed, retag=True)
        if d in ("tetra", "cube"):
            # Only these remaining routes construct a dense full-symmetry
            # basis and dense Newton systems. A compatible incumbent was
            # already considered by solve(); preserve it on a budget miss.
            equations, elements = full_symmetric_workspace(d, n)
            cap = dense_element_budget(getattr(self.args, "max_dense_elements", None), copies=4)
            if elements > cap:
                print(f"Skipping dense {d} degree {n}: {equations} invariant equations, "
                      f"estimated largest matrix {elements:,} entries exceeds budget {cap:,}. "
                      "Estimated simultaneous matrices exceed the available RAM allowance.",
                      file=sys.stderr, flush=True)
                return
        if d == "tetra" and n >= 31:
            # Match the angular-layer grid to the family point estimate.
            layers = 2
            while comb(layers+2, 3) < self.start:
                layers += 1
            print(f"Trying {layers} angular layers ({comb(layers+2, 3)} nodes), "
                  f"timeout {self.args.timeout}s", flush=True)
            self.run("moment_ladder.py", d, layers, "--degree", n, "--reciprocal", retag=True)
            if self.timed_out and not source and not self.best:
                return
        if not self.best and source is None:
            for count in count_order(self.start, self.lower, self.upper, self.args.tries):
                self.generic(count, "full")
                if self.best or self.timed_out:
                    break
        start = self.best or (source.path if source else None)
        if start is None:
            return
        if d == "pyramid":
            self.run("pyramid_elim.py", start, "--degree", n, "--moves", "all",
                     "--seed", self.args.seed, retag=True)
        else:
            self.run("minimal_sym_elim.py", start, "--degree", n, "--moves", "all",
                     "--tries", self.args.tries, "--seed", self.args.seed, retag=True)
        if self.best is None and source and source.degree > n:
            # At the smallest layout a larger start can free enough parameters
            # to make a different orbit deletion feasible.
            for other in sorted(eligible, key=lambda r: r.count):
                if other.count <= source.count:
                    continue
                solver = "pyramid_elim.py" if d == "pyramid" else "minimal_sym_elim.py"
                self.run(solver, other.path, "--degree", n, "--moves", "all",
                         "--tries", self.args.tries, "--seed", self.args.seed, retag=True)
                break

    def recursive_boundary_cap(self):
        """A proven higher-degree collocated rule makes same/larger counts redundant."""
        from prepare_pr_rules import is_proven_and_ready

        for row in sorted(self.rows, key=lambda r: r.count):
            if row.degree <= self.n or row.quality != "PI" or not is_proven_and_ready(row.path):
                continue
            source = json.loads(row.path.read_text(encoding="utf8"))
            if (source.get("id"), source.get("family"), source.get("domain"),
                    source.get("degree"), source.get("quality"), source.get("points")) == (
                    row.path.stem, self.family, self.dom, row.degree, "PI", row.count):
                return row.count-1
        return None

    def recursive_boundary_incumbent(self):
        """For triangles and boxes, a proven compact SBP rule can also satisfy SBR.

        Keep the literal source decimals and provenance. The recursive family
        checker still checks the candidate, including corners and (in 3D)
        edge rules. A proven sibling's label alone is not sufficient. Tensor grids are not
        acceptable substitutes for a compact search result.
        """
        from prepare_pr_rules import copy_rule_text, is_proven_and_ready

        tensor_count = ((self.n+3)//2)**atlas.DIM[self.dom]
        for row in sorted(catalog(family_directory(RULES,BOUNDARY[0]), self.dom), key=lambda r: r.count):
            if row.degree != self.n or row.quality != "PI" or row.count >= tensor_count:
                continue
            if self.boundary_cap is not None and row.count > self.boundary_cap:
                continue
            if not is_proven_and_ready(row.path):
                continue
            raw = row.path.read_text(encoding="utf8")
            source = json.loads(raw)
            if (source.get("id"), source.get("family"), source.get("domain"),
                    source.get("degree"), source.get("quality"), source.get("points")) != (
                    row.path.stem, BOUNDARY[0], self.dom, self.n, "PI", row.count):
                continue
            source_path = "rules/" + row.path.relative_to(RULES).as_posix()
            rid = f"CA-{atlas.SYM[self.dom]}-{self.n:02d}-{row.count}-PI-{self.meta['tag']}"
            candidate = self.tmp/(rid+".json")
            candidate.write_text(copy_rule_text(raw, source_path, rid, self.family), encoding="utf8")
            self.consider(candidate)
            if self.best is not None:
                print(f"Using proven compact SBP incumbent ({self.count} nodes); trying further reduction.", flush=True)
                return row.path
        return None

    def four_dimensional_warm(self, cap):
        """Use proven full-symmetry sources and the bounded invariant solver."""
        from four_d_warm_search import budget_reason
        from prepare_pr_rules import is_proven_and_ready

        explicit = getattr(self.args, "max_dense_elements", None)
        reason = budget_reason(self.dom, self.n, cap, explicit)
        if reason:
            print(reason, flush=True)
            return
        candidates = []
        for path in domain_rule_files(RULES, self.dom):
            match = atlas.ID_RE.fullmatch(path.stem)
            if not match or match[1] != atlas.SYM[self.dom] or match[4] != "PI":
                continue
            degree, count = int(match[2]), int(match[3])
            # A higher-degree start is useful for actual orbit reduction.
            # Otherwise elevate the closest lower degree within the cap.
            orbit = 384 if self.dom == "tesseract" else 120
            if degree >= self.n and count <= cap + orbit:
                rank = (0, count, -degree)
            elif degree < self.n and count <= cap:
                rank = (1, -degree, count)
            else:
                continue
            candidates.append((rank,path))
        for _, source in sorted(candidates):
            row = load_rule(source)
            if (row.get("domain"),row.get("quality"),row.get("symmetry")) != (self.dom,"PI","full"):
                continue
            if not is_proven_and_ready(source):
                continue
            budget = ("--max-dense-elements",explicit) if explicit is not None else ()
            print(f"4D warm source {source.stem}; node cap {cap}.",flush=True)
            self.run("four_d_warm_search.py", "--domain", self.dom, "--degree", self.n,
                     "--family", self.family, "--from-rule", source,
                     "--source-label", source.relative_to(RULES.parent).as_posix(),
                     "--max-nodes", cap, "--seed", self.args.seed,
                     "--seconds", max(1, self.args.timeout*0.85),
                     "--tries", max(8,self.args.tries), *budget)
            return
        print("No compact proved full-symmetry 4D warm source within the point-saving budget.",flush=True)

    def four_d_fixed(self):
        """Use the native fixed-weight solvers, never the free-weight orbit fit."""
        from tw4d_lm import exponents, group_elements, CUBE_GROUPS, SIMPLEX_GROUPS
        from four_d_basis import fixed_workspace_bytes
        from search_memory import workspace_budget_bytes
        if self.n == 1:
            point = .2 if self.dom == "pentatope" else 0.
            self.fitted(np.full((1, 4), point), np.array([atlas.VOL[self.dom]]),
                        "Exact centroid rule with the prescribed weights.")
            return
        count = max(self.start, self.lower)
        simplex = self.dom == "pentatope"
        equal = self.family == "equal_weights"
        budget = max(1, self.args.timeout-5)
        if equal:
            from equal_lm_4d import group_matrices
            group = "central" if self.dom == "tesseract" and self.n%2 else (
                "c5" if simplex else "none")
            maps = group_matrices(self.dom, group)
        else:
            group = "s4" if self.dom == "tesseract" and self.n <= 3 else (
                "c" if self.dom == "tesseract" and self.n%2 else (
                    "c5" if simplex else "1"))
            maps = group_elements(simplex, (SIMPLEX_GROUPS if simplex else CUBE_GROUPS)[group])
        order = len(maps)
        if fixed_workspace_bytes(exponents(self.n), maps, simplex,
                                 ceil(count/order) + 1) > workspace_budget_bytes():
            print("4D fixed-weight system exceeds available workspace.")
            return
        if equal:
            start = ceil(count/order)*order
            self.run("equal_lm_4d.py", self.dom, self.n, "--group", group,
                     "--start", start, "--stop", self.lower, "--tries", self.args.tries,
                     "--seed", self.args.seed, "--seconds", budget, "--repo", ROOT)
        else:
            deadline = time.monotonic()+budget
            # Start at the forecast, then try a smaller orbit if one fits.
            orbits = ceil(count/order)
            for attempt in range(2):
                remaining = deadline-time.monotonic()
                if remaining < 1 or orbits*order < self.lower:
                    break
                self.run("tw4d_lm.py", self.dom, self.n, "--group", group,
                         "--orbits", orbits, "--seed", self.args.seed+attempt,
                         "--seeds", self.args.tries, "--budget", max(1, remaining*.48 if attempt == 0 else remaining))
                if self.best and group == "s4" and self.n == 2:
                    group, order = "1", 1
                    orbits = self.count-1
                else:
                    orbits += -1 if self.best else 1

    def four_dimensional(self):
        """Use only stock-proof-compatible native orbit solvers on 4D domains."""
        if self.family in ("equal_weights", "theoretical_weights"):
            self.four_d_fixed()
            return
        if self.family in BOUNDARY:
            if self.n > COLLOCATED_4D_MAX_DEGREE:
                print(f"The 4D collocated grid supports degrees through {COLLOCATED_4D_MAX_DEGREE}.")
                return
            mode = ("--recursive",) if self.family == BOUNDARY[1] else ()
            if self.dom == "tesseract" and self.n >= 4:
                self.run("collocated_4d.py", self.dom, "--degree", self.n, *mode, "--lobatto")
            sparse = ("--sparse",) if self.dom == "pentatope" and self.n >= 9 else ()
            self.run("collocated_4d.py", self.dom, "--degree", self.n, *mode, *sparse)
            return
        self.compatible_symmetric_incumbent(require_full=self.family in SYMMETRIC)
        cap = min(self.upper, self.count-1) if self.count is not None else self.upper
        if cap < self.lower:
            return
        if ((self.dom == "tesseract" and self.n > 15)
                or (self.dom == "pentatope" and self.n > 16)):
            self.four_dimensional_warm(cap)
            return
        if self.dom == "tesseract":
            self.run("tesseract_search.py", "--degree", self.n, "--family", self.family,
                     "--max-nodes", cap, "--seed", self.args.seed,
                     "--seconds", max(1, self.args.timeout-5),
                     "--strategy", "diverse" if self.n >= 9 else "small")
        else:
            # The small-degree route fits exact S5 orbits only.
            for count in count_order(self.start, self.lower, cap, self.args.tries):
                if self.count is not None and count >= self.count:
                    continue
                self.run("pentatope_orbit_search.py", "--degree", self.n, "--points", count,
                         "--seed", self.args.seed, "--starts", self.args.tries,
                         "--family", self.family)
                if self.count == self.lower or self.timed_out:
                    break

    def gaussian(self):
        """Use native unbounded Hermite solvers, not bounded-domain charts."""
        target = self.start
        if self.family == "interpolation":
            script = "gaussian_interpolation_search.py"
            target = size(self.dom, self.n)
        elif self.family in SYMMETRIC:
            script = "gaussian_symmetric_search.py"
            # This backend interprets its target as the maximum point count.
            # Keep an exact compatible copy if available, then genuinely
            # improve it; a higher-degree proven formula is only a cap.
            self.compatible_symmetric_incumbent()
            target = max(self.start + self.args.tries, ceil(1.25*self.start))
            if self.n == 1:
                target = 1
            if self.count is not None:
                target = min(target, self.count-1)
            if self.symmetric_cap is not None:
                target = min(target, self.symmetric_cap)
            if target < self.lower:
                if self.count is None and self.symmetric_cap is not None:
                    self.skip_reason = (f"No admissible count within the proven point-saving cap: "
                                        f"at least {self.lower} required ({self.lower_reason}), maximum {self.symmetric_cap}.")
                    print(self.skip_reason)
                return
        else:
            script = "gaussian_search.py"
        args = ("--domain", self.dom, "--degree", self.n, "--target", target,
                "--tries", self.args.tries, "--seconds", max(1, self.args.timeout-5),
                "--seed", self.args.seed, "--family", self.family)
        if script == "gaussian_search.py":
            # A missed heuristic count is not an impossibility proof. Give
            # the native solver room to grow, then thin its first exact fit.
            cap = self.upper if self.quality == "NI" else max(self.upper, ceil(1.15*target))
            args += ("--max-target", max(target, cap))
        if self.family != "interpolation":
            # A stock rule is only a warm start. Its records and degrees are
            # never changed, and the solver must actually fit the target.
            sources = []
            for path in domain_rule_files(RULES, self.dom):
                m = atlas.ID_RE.fullmatch(path.stem)
                if m and m[4] in ("PI", self.quality):
                    sources.append((abs(int(m[2])-self.n), abs(int(m[3])-self.start),
                                    m[4] != self.quality, int(m[3]), str(path), path))
            if self.family in SYMMETRIC and self.external_sym_source is not None:
                args += ("--from-rule", self.external_sym_source.path.resolve())
                self.run(script, *args)
                return
            for *_, path in sorted(sources):
                if self.family in SYMMETRIC:
                    try:
                        if not atlas.best_symmetric_rule(load_rule(path)):
                            continue
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
                args += ("--from-rule", path.resolve())
                break
        self.run(script, *args)

    def quality_reduction_request(self):
        """Use a free-class warm deletion for a bounded signed CI request.

        The local global/family sweep publishes all classes. A CI domain
        request keeps other classes as private starts and checkpoints only
        its requested family, preserving the per-family JSONL contract.
        """
        import random
        from quality_reduction_search import best_source, run_cell
        mode = "sym" if self.family in SYMMETRIC_SIGNED else "asym"
        source = best_source(self.dom, self.n, mode, RULES)
        if source is None:
            return False
        remaining = min(self.args.timeout, getattr(self.args, "deadline", float("inf"))-time.monotonic())
        if remaining <= 5:
            return False
        output = self.tmp / "free-quality"
        candidates = run_cell(self.dom, self.n, mode, source, output,
                              remaining-4, min(20, remaining-4), random.Random(self.args.seed),
                              strict_runtime=getattr(self.args, "strict_runtime", False))
        for candidate in candidates:
            if candidate.quality != self.quality:
                continue
            rule = load_rule(candidate.path)
            if rule.get("family") == self.family:
                self.consider(candidate.path)
        return True

    def solve(self):
        if self.skip_reason is not None:
            print(self.skip_reason)
            return None
        if self.dominance_source is not None:
            print(f"A proven higher-degree sphere rule sets a point-saving cap of {self.dominance_cap} nodes.")
        if (self.family in REDUCTION_FAMILIES and canonical_reduction_folder(self.folder)
                and getattr(self.args, "solver", "auto") != "legacy"
                and quality_reduction_supported(self.family, self.dom)):
            if not self.quality_reduction_request():
                print("No checked reduction source or remaining search budget.", flush=True)
            # Never silently fall back to a legacy sign-constrained solver.
            return self.best
        if self.family in SYMMETRIC_FIXED:
            self.symmetric_fixed_search()
        elif self.family in SYMMETRIC_SIGNED:
            self.symmetric_signed_search()
        elif self.family == "symmetric_embedded":
            self.symmetric_embedded_search()
        elif self.family == "symmetric_interpolation":
            self.symmetric_interpolation_search()
        elif self.family == "embedded":
            self.run("embedded_search.py", "--domain", self.dom, "--degree", self.n,
                     "--seed", self.args.seed, "--tries", self.args.tries,
                     "--seconds", max(1,self.args.timeout-5), "--estimate", self.start,
                     *(["--max-evaluations", self.embedding_max] if self.embedding_max is not None else []))
        elif self.dom in GAUSSIAN_DOMAINS:
            self.gaussian()
        elif self.family == "interpolation":
            self.run("interpolatory_search.py", "--domain", self.dom, "--degree", self.n,
                     "--seed", self.args.seed, "--tries", self.args.tries, "--seconds", max(1,self.args.timeout-5))
        elif self.dom in FOUR_D:
            self.four_dimensional()
        elif self.family == BOUNDARY[0] and self.dom == "hyperball":
            self.boundary_cap = self.recursive_boundary_cap()
            if self.n <= COLLOCATED_HYPERBALL_MAX_DEGREE:
                self.run("hyperball_sbp.py", "--degree", self.n)
            else:
                print("Compact hyperball boundary-collocated search is currently implemented through degree 7.")
        elif self.family == BOUNDARY[0] and self.dom in ("shell","ball","disk"):
            self.boundary_cap = self.recursive_boundary_cap()
            if self.dom=="shell":
                self.new_round_orbits(self.args.timeout,boundary=True)
            elif self.dom=="ball":
                self.run("ball_sbp_collocated.py","--degree",self.n,"--seed",self.args.seed,
                         "--tries",self.args.tries,"--seconds",max(1,self.args.timeout-5),"--eliminate")
            else:
                self.run("disk_boundary_collocated_search.py",self.n,"--budget",max(1,self.args.timeout-5))
        elif self.family in FIXED:
            self.formula()
        elif self.family == BOUNDARY[0] and self.dom == "prism":
            self.boundary_cap = self.recursive_boundary_cap()
            self.run("prism_sbp_warm.py", "--degree", self.n,
                     "--seconds", max(1, self.args.timeout-5))
        elif self.family == BOUNDARY[0] and self.dom == "pyramid":
            self.boundary_cap = self.recursive_boundary_cap()
            self.run("pyramid_sbp.py", "--degree", self.n, "--seed", self.args.seed,
                     "--tries", self.args.tries, "--seconds", max(1,self.args.timeout-5))
        elif self.family in BOUNDARY:
            mode = "recursive" if self.family == BOUNDARY[1] else "base"
            budget = getattr(self.args, "timeout", 180)
            self.boundary_deadline = time.monotonic() + budget
            self.facet_unavailable = False
            self.timed_out = False
            self.boundary_cap = self.recursive_boundary_cap()
            if self.boundary_cap is not None:
                print(f"A proven higher-degree collocated rule sets a point-saving cap of {self.boundary_cap} nodes.", flush=True)
                if self.boundary_cap < self.lower:
                    self.skip_reason = (f"No admissible count within the point-saving limit: at least {self.lower} "
                                        f"nodes required ({self.lower_reason}); allowed maximum {self.boundary_cap}.")
                    print(self.skip_reason)
                    return None
            if self.dom in ("triangle", "square", "cube") and mode == "recursive":
                self.recursive_boundary_incumbent()
            # A sibling is only an incumbent: still give smaller compact
            # structures a budgeted fit. Equal or larger results cannot replace it.
            start = min(self.start, self.count-1) if self.count is not None else self.start
            if self.boundary_cap is not None:
                start = min(start, self.boundary_cap)
            common = (self.dom, "--degree", self.n, "--family", mode, "--seed", self.args.seed,
                      "--starts", self.args.tries, "--start-points", start, "--eliminate")
            if self.dom == "cube" and mode == "base" and self.n >= 13:
                # A compact proven square face can be much smaller than a tensor face.
                common += ("--facet", "face")
            if self.dom == "tetra" and self.n >= 13:
                # A higher proved rule is a warm-start source, not a result;
                # the attempt must actually reduce below the proved cap.
                if self.boundary_cap is not None:
                    self.run("sbp_collocated.py", *common, "--compact-start", "--save-start",
                             "--compact-seconds", max(.1,budget*.55-5))
                    if self.best is not None or self.facet_unavailable or self.timed_out or time.monotonic() >= self.boundary_deadline:
                        return self.best
                # The fixed face uses degree 2*ceil(n/2). Reuse it before
                # fitting the interior on a tetrahedrally symmetric BCC grid.
                for step in range(self.args.tries):
                    if self.facet_unavailable or self.timed_out or time.monotonic() >= self.boundary_deadline:
                        break
                    ratio = round(1.4 + 0.2*step, 2)
                    print(f"Trying tetrahedral lattice ratio {ratio}", flush=True)
                    cap = ("--max-points",self.boundary_cap) if self.boundary_cap is not None else ()
                    self.run("sbp_collocated.py", *common, "--tetra-lattice", ratio,
                             "--weight-floor", 0.01, "--save-start", *cap)
                    if self.best:
                        break
            elif self.n >= 13 and self.dom in ("triangle", "square", "cube"):
                self.run("sbp_collocated.py", *common, "--compact-start", "--save-start",
                         "--compact-seconds", max(.1, min(budget-5, budget*.8)))
                if self.best is None and not (self.facet_unavailable or self.timed_out) and time.monotonic() < self.boundary_deadline:
                    self.run("sbp_collocated.py", *common)
            else:
                self.run("sbp_collocated.py", *common)
        elif self.family in SYMMETRIC:
            self.compatible_symmetric_incumbent()
            if self.symmetric_cap is not None and self.symmetric_cap < self.lower:
                self.skip_reason = (f"No admissible count within the point-saving limit: at least {self.lower} "
                                    f"nodes required ({self.lower_reason}); allowed maximum {self.symmetric_cap}.")
                print(self.skip_reason)
                return None
            if self.dom in ("shell","torus"):
                self.new_round_orbits(self.args.timeout,symmetric=True)
            elif self.dom in NEW_DOMAINS:
                cap = min(self.count-1 if self.count is not None else max(self.start*2,self.start+8),
                          self.symmetric_cap if self.symmetric_cap is not None else 10**12)
                if cap>=self.lower:
                    self.run("new_domain_symmetric.py","--domain",self.dom,"--degree",self.n,"--seed",self.args.seed,
                             "--tries",self.args.tries,"--seconds",max(1,self.args.timeout-5),"--max-points",cap)
            else:
                self.symmetric()
        elif self.family == "theoretical_weights" and self.dom in ("ball", "cone", "cylinder", "shell", "hyperball"):
            self.theoretical_round_search()
        elif self.dom in NEW_DOMAINS and self.family in ("equal_weights", "theoretical_weights"):
            self.round_fixed_search()
        elif self.dom in NEW_DOMAINS:
            if self.family==PI:
                self.new_pi_search()
            else:
                self.new_direct_search()
        elif (self.dom == "ball" and self.family == "equal_weights"
              and getattr(self.args, "solver", "auto") != "legacy"):
            self.ball_fixed_search()
        elif self.family == "equal_weights" and self.dom in ("prism", "pyramid") and self.n >= 9:
            self.facet_equal_search()
        else:
            self.free_search()
        if self.count == self.lower:
            print(f"No further deletion possible by the proven lower bound ({self.lower_reason}).")
        return self.best


def publish(folder, domain, degree, path):
    """Use a same-filesystem hard link so no concurrent writer can be overwritten."""
    dest = catalog_directory(folder, domain)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest/path.name
    if degree in {r.degree for r in catalog(folder, domain)}:
        raise FileExistsError(f"Degree {degree} already present in {dest}")
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        ready = Path(scratch)/path.name
        ready.write_bytes(path.read_bytes())
        os.link(ready, target)
    return target


def positive(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def canonical_reduction_folder(folder):
    """The cross-family reducer operates only on the canonical Atlas tree.

    Standalone family folders must not read or publish cross-family results
    in the live catalogue. The bounded CI domain request uses the canonical
    family folder and keeps its output in a temporary request directory.
    """
    return (RULES == ROOT / "rules"
            and (folder is None or folder.resolve().is_relative_to(RULES)))


def main(folder, argv=None):
    """Visit selected domain/family gaps; retry continuously by default."""
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="Without --degree or --max-degree, revisit prioritized degree gaps and probe higher degrees until interrupted.")
    family_id = None if folder is None else logical_family(folder)
    domain_choices = (tuple(d for d in atlas.DOMAINS if d not in ("interval", "line_gauss"))
                      if folder is None else tuple(d for d in atlas.DOMAINS if domain_supported(family_id, d)))
    parser.add_argument("--domain", "--gebiet", choices=domain_choices,
                        type=lambda s: {"tetrahedron":"tetra","hypersphere":"sphere3"}.get(s.lower(),s.lower()))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--degree", "--grad", type=positive)
    group.add_argument("--max-degree", type=positive, help="inclusive upper limit for the degree sweep")
    parser.add_argument("--tries", type=positive, default=4, help="start and deletion search budget")
    parser.add_argument("--seed", type=int, default=None, help="explicit replay seed (sequence start in continuous mode); fresh defaults for continuous and signed searches")
    parser.add_argument("--timeout", type=positive, default=180, help="seconds per external solver (shared across all attempts for one NI/NO/PO or boundary job)")
    parser.add_argument("--max-dense-elements", type=positive, default=None,
                        help="optional additional principal matrix entry limit for full-symmetry tetra/cube fits; default derives from half of available RAM")
    parser.add_argument("--author", default="Cubature Atlas numerical search")
    parser.add_argument("--solver", choices=("auto","legacy"), default="auto", help="specialized harmonic/Lambert solver or legacy route")
    parser.add_argument("--starter", default="auto", help="specialist starter: Lambert/QSC/Fibonacci/HEALPix, mixed-shell, product, rings or grid")
    parser.add_argument("--dry-run", action="store_true", help="list missing degrees and estimates only")
    options = parser.parse_args(argv)
    if options.seed is not None and not 0 <= options.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if family_id is not None and options.domain and not domain_supported(family_id, options.domain, options.solver):
        parser.error(f"Search is disabled for {family_id}/{options.domain} with solver {options.solver}")
    even = options.degree is not None and options.degree % 2 == 0
    if folder is None:
        # Only the Atlas-owned physical directories are search destinations.
        # Literature remains available as a read-only source of warm starts.
        folders = []
        for fid, relative in sorted(ATLAS_FOLDERS.items()):
            directory = RULES / relative
            metadata = directory / "family.json"
            if fid in DOMAINS and DOMAINS[fid] and metadata.is_file():
                family = json.loads(metadata.read_text(encoding="utf-8"))
                if family["id"] == fid and family["role"] != "literature":
                    folders.append(directory)
    else:
        if not DOMAINS[family_id]:
            print("Search is disabled for this family; existing rules are retained.")
            return 0
        if even and family_id in FIXED:
            parser.error("these canonical grids have odd exact degree")
        folders = [folder]

    # Local negative-weight searches are quality-independent: both classes
    # share the same degree reduction and the resulting class can change.
    # The per-domain CI request path still returns only the requested family.
    reduction_families = REDUCTION_FAMILIES
    use_reduction = canonical_reduction_folder(folder) and options.solver != "legacy"
    if use_reduction and family_id in reduction_families:
        from quality_reduction_search import run_missing_family
        mode, quality = reduction_families[family_id]
        # The new kernel covers all multidimensional domains, not only those
        # supported by the legacy sign-constrained solvers.
        domains = [options.domain] if options.domain else [d for d in atlas.DOMAINS if domain_supported(family_id, d)]
        return run_missing_family(domains, mode, quality, options)
    if use_reduction and folder is None:
        folders = [f for f in folders if logical_family(f) not in reduction_families]
    # Give every selected domain/family a turn before revisiting another gap.
    series = [(domain, family) for family in folders
              if not (even and logical_family(family) in FIXED)
              and not (logical_family(family) in EMBEDDED_FAMILIES and options.degree is not None and options.degree<3)
              for domain in DOMAINS[logical_family(family)]
              if (not options.domain or options.domain == domain)
              and not (even and domain in GAUSSIAN_DOMAINS and logical_family(family) in SYMMETRIC)]
    continuous = options.degree is None and options.max_degree is None and not options.dry_run
    if continuous and series:
        print("Continuous prioritized search; press Ctrl+C to stop.", flush=True)
    # A restarted signed/exterior search should explore fresh randomized
    # starts. Generate the seed once, lazily at the first actual signed job;
    # never consume the continuous job generator to look for one.
    signed_families = {PI[:-2]+q for q in ("NI", "NO", "PO")} | set(SYMMETRIC_SIGNED)
    signed_seed = None
    continuous_seed = None
    continuous_index = 0
    blocked = set()
    failed = 0
    attempted = False
    try:
        # For real Atlas checkouts the six requested families share the
        # exact same ranked plan as plan.py. Explicit --degree still permits
        # intentional experiments, and other families keep their own sweep.
        from search_plan import FAMILIES, scheduled_jobs
        preferred = [(dom, f) for dom, f in series
                     if RULES == ROOT / "rules" and f.is_relative_to(RULES)
                     and logical_family(f) in FAMILIES.values()]
        if preferred and options.degree is None:
            jobs = scheduled_jobs(preferred, ROOT, maximum=options.max_degree,
                                  continuous=continuous, blocked=blocked)
            rest = [key for key in series if key not in preferred]
            if not continuous:
                from itertools import chain
                jobs = chain(jobs, ((*key, None) for key in iter_jobs(
                    rest, maximum=options.max_degree)))
            elif rest:
                # The requested six families dominate the global search;
                # the other Atlas families still receive occasional turns.
                def interleave(ranked, other):
                    for i, candidate in enumerate(ranked, 1):
                        yield candidate
                        if i%32 == 0:
                            yield (*next(other), None)
                jobs = interleave(jobs, iter_jobs(rest, continuous=True, blocked=blocked))
        else:
            jobs = ((*key, None) for key in iter_jobs(
                series, options.degree, options.max_degree, continuous=continuous, blocked=blocked))
        if use_reduction and folder is None:
            import random
            from quality_reduction_search import ReductionJob, missing_quality_jobs, interleave_missing_quality_jobs, run_missing_job
            reduction_domains = [options.domain] if options.domain else [d for d in atlas.DOMAINS if d not in ("interval", "line_gauss")]
            reduction_seeds = random.Random(options.seed if options.seed is not None else secrets.randbits(32))
            jobs = interleave_missing_quality_jobs(jobs, lambda: missing_quality_jobs(
                reduction_domains, ("asym", "sym"), degree=options.degree, maximum=options.max_degree), continuous)
        for scheduled in jobs:
            if use_reduction and folder is None and isinstance(scheduled, ReductionJob):
                attempted = True
                run_missing_job(scheduled, options, reduction_seeds)
                continue
            degree, domain, job_folder, planned_estimate = scheduled
            try:
                if not options.dry_run and degree_present(job_folder, domain, degree):
                    # Planning is lazy, but another worker may have finished the grade.
                    continue
                attempted = True
                with tempfile.TemporaryDirectory(prefix="atlas-search-") as directory:
                    if (not continuous and options.seed is None and not options.dry_run
                            and logical_family(job_folder) in signed_families and signed_seed is None):
                        signed_seed = secrets.randbits(31)
                        print(f"Signed/exterior search seed: {signed_seed} (use --seed to replay)", flush=True)
                    job_options = argparse.Namespace(**vars(options))
                    job_options.planned_estimate = planned_estimate
                    if continuous:
                        if continuous_seed is None:
                            continuous_seed = options.seed if options.seed is not None else secrets.randbits(31)
                        # Unique deterministic seeds until the 32-bit sequence wraps.
                        # Replay any single job with --degree and its logged seed.
                        job_options.seed = (continuous_seed + continuous_index) % 2**32
                        continuous_index += 1
                    else:
                        job_options.seed = options.seed if options.seed is not None else (
                            signed_seed if logical_family(job_folder) in signed_families and signed_seed is not None else 42)
                    job = Search(job_folder, domain, degree, job_options, Path(directory))
                    suffix = f" seed={job_options.seed}" if continuous else ""
                    print(f"{logical_family(job_folder)}/{domain} degree={degree} estimate={job.start}{suffix}", flush=True)
                    if options.dry_run:
                        if job.skip_reason is not None:
                            print(job.skip_reason, flush=True)
                        continue
                    try:
                        path = job.solve()
                    except MemoryError:
                        # Other concurrent searches can consume RAM between the
                        # preflight and allocation. Keep any checked incumbent.
                        print("Insufficient available RAM during fit; continuing search.", file=sys.stderr)
                        path = job.best
                    if path is None:
                        if continuous and job.skip_reason is not None:
                            # Bounds and point-saving caps cannot be improved by a
                            # different random start. Replan on the next invocation.
                            blocked.add((degree, domain, job_folder))
                        if job.skip_reason is None:
                            print("No valid candidate found.", file=sys.stderr)
                            failed += 1
                    else:
                        try:
                            print(publish(job_folder, domain, degree, path), flush=True)
                        except FileExistsError:
                            if not degree_present(job_folder, domain, degree):
                                raise
                            print(f"{logical_family(job_folder)}/{domain} degree={degree} already published concurrently.", flush=True)
            except (ValueError, ArithmeticError, OSError, ImportError, RuntimeError, np.linalg.LinAlgError) as error:
                print(f"{logical_family(job_folder)}/{domain} {degree}: {error}", file=sys.stderr)
                failed += 1
    except KeyboardInterrupt:
        print("Search interrupted; published rules retained.", file=sys.stderr, flush=True)
        return 130
    if not attempted and not failed:
        print("No missing degrees in the selection.")
    return int(failed != 0)

