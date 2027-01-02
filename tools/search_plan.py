"""Plan missing Atlas rules in the Atlas families without starting a solver.

The priority is all useful degrees <=20, then increasing predicted nodes.
Plans distinguish an exact-degree gap from coverage by a higher degree,
and distinguish an implementable search from an unsupported solver.
"""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, fields
from functools import lru_cache
import json
from math import ceil, comb
from pathlib import Path
import statistics
import sys
import time

import build_atlas as atlas
import efficiency_reference as eff
import family_search as search
from add_interpolation import space_dimension
from rule_io import unpack_rule, content_sha
from rule_paths import INTRINSIC_DIMENSION, family_directories, domain_directories, literature_folders

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from gaussian_equal_rank_bound import certified_bound as gaussian_eqw_bound
FAMILIES = {
    "symmetric": "minimal_fully_symmetric",
    "embedded": "embedded",
    "symmetric_embedded": "symmetric_embedded",
    "interpolation": "interpolation",
    "symmetric_interpolation": "symmetric_interpolation",
    "boundary-collocated": "boundary_collocated",
    "equal_weights": "equal_weights",
    "symmetric_equal_weights": "symmetric_equal_weights",
    "theoretical_weights": "theoretical_weights",
    "symmetric_theoretical_weights": "symmetric_theoretical_weights",
}
CENTRAL = {"square", "disk", "sphere", "torus", "cube", "ball", "shell",
           "cylinder", "sphere3", "tesseract", "hyperball", *search.GAUSSIAN_DOMAINS}
# The boundary requirement can differ between even and odd degrees on
# domains where the boundary traces are not centrally symmetric.
CENTRAL_FACETS = CENTRAL - {"cylinder", "torus", "sphere", "sphere3"}
CLOSED_SURFACES = {"sphere", "sphere3", "torus"}
UNIFORM_WEIGHTS = CLOSED_SURFACES
DOMAINS = tuple(atlas.DOMAINS)


@dataclass(frozen=True)
class Record:
    family: str
    domain: str
    degree: int
    count: int
    path: Path
    proof_exists: bool


@dataclass(frozen=True)
class Job:
    phase: int
    family: str
    domain: str
    degree: int
    estimate: int
    existing: int | None
    cover: int | None
    own_cover: int | None
    action: str
    model: str
    source: str = ""


def inventory(root):
    """Use canonical directories and filenames, even for local proposals.

    A proof sidecar is only an inventory hint; copies additionally check
    the exact stored proof digest before suggesting a source.
    """
    rules = root / "rules"
    result = defaultdict(list)
    metadata = {}
    leaves = defaultdict(list)
    for family, dom, leaf in literature_folders(rules):
        leaves[family].append((dom, leaf))
    for family, folder in family_directories(rules):
        path = folder / "family.json"
        if not path.is_file():
            continue
        metadata[family] = json.loads(path.read_text(encoding="utf-8"))
        for dom, leaf in domain_directories(rules, family, literature_leaves=leaves[family]):
            if dom not in DOMAINS:
                continue
            for path in leaf.glob("CA-*.json"):
                m = atlas.ID_RE.fullmatch(path.stem)
                if m and m[1] == atlas.SYM[dom] and m[4] == "PI":
                    result[family, dom].append(
                        Record(family, dom, int(m[2]), int(m[3]), path,
                               path.with_suffix(".proof").is_file()))
    return result, metadata


def meaningful(family, dom, q):
    # The existing interval generators are deliberately not numerical jobs.
    if dom in ("interval", "line_gauss"):
        return False
    if dom in search.GAUSSIAN_DOMAINS and family in ("boundary-collocated", "theoretical_weights", "symmetric_theoretical_weights"):
        return False
    if family == "boundary-collocated" and dom in CLOSED_SURFACES:
        return False
    if family in ("embedded", "symmetric_embedded") and q < 3:
        return False
    if family == "symmetric_embedded" and dom in ("sphere", "sphere3") and q == 3:
        return False  # every full signed-permutation rule on the unit sphere integrates degree 3
    if family == "symmetric_interpolation" and (dom in CENTRAL or dom == "pyramid" and q % 2 == 1 or dom == "prism" and q % 6 == 1):
        return False  # polynomial parity trace excludes a full symmetric unisolvent set
    if q % 2 == 0:
        if family in ("symmetric", "symmetric_embedded", "symmetric_equal_weights", "symmetric_theoretical_weights") and dom in CENTRAL:
            return False
        if family == "boundary-collocated" and dom in CENTRAL_FACETS:
            return False
    return True


def dim(dom, q):
    return space_dimension(dom, q) if q >= 0 else 0


@lru_cache(maxsize=None)
def symmetric_base(dom, q):
    if q < 1:
        return 1.
    if dom in search.GAUSSIAN_DOMAINS:
        d = atlas.DIM[dom]
        if q == 1:
            return 1.
        if q <= 3:
            return float(2*d)
        # Unbounded signed-permutation formulas have cheap short orbits;
        # use the parity moment count as a scale, not a feasibility bound.
        even = sum(dim(dom, j)-dim(dom, j-1) for j in range(0, q+1, 2))
        return max(float(2*d), 2*even/(d+1))
    model = "ball" if dom == "shell" else dom
    if model in eff.DIM:
        return max(1., eff.symmetry_estimate(model, q) or 1.)
    # D2 about the axis, and z reflection where applicable. Count independent
    # invariant monomials; the torus quotient eliminates z^4. A generic
    # orbit contributes 8/4 nodes per 3/4 free unknowns (torus/volume).
    if dom == "torus":
        equations = sum(comb((q-z)//2+2, 2) for z in (0, 2) if z <= q)
        return max(2., 8*equations/3)
    if dom == "cylinder":
        return 2.*comb(q//2+3, 3)
    if dom == "cone":
        equations = sum(comb((q-z)//2+2, 2) for z in range(q+1))
        return float(equations)
    return dim(dom, q)/(int(INTRINSIC_DIMENSION[dom][0])+1)


@lru_cache(maxsize=None)
def fixed_base(dom, q, equal):
    d = int(INTRINSIC_DIMENSION[dom][0])
    base = (dim(dom, q)-1)/d
    if dom in CENTRAL:
        even = sum(dim(dom, j)-dim(dom, j-1) for j in range(0, q+1, 2))
        base = min(base, 2*(even-1)/d)
    if equal and dom in search.GAUSSIAN_DOMAINS:
        # Exact Gaussian tail bound through degree 20; higher degrees
        # inherit at least this bound by monotonicity of degree.
        base = max(base, gaussian_eqw_bound(d, min(q, 20)))
    if equal and dom == "cone":
        # z has normalized density 3*z**2 on the unit cone; the tiny
        # edge Gauss-Jacobi mass drives high-degree equal-weight counts.
        base = max(base, eff.jacobi_outer((q+1)//2, 2, 0))
    if equal and dom == "cylinder":
        # x and y marginals are semicircular; z is uniform.
        base = max(base, eff.jacobi_outer((q+1)//2, .5, .5))
    if equal and dom == "shell":
        # The spherical shell is not a ball, so use the ball endpoint
        # projection only as a model; same-family data calibrates it.
        base = max(base, eff.equal_reference("ball", q))
    if equal and dom in eff.DIM:
        # Numerical projection estimate (Bernstein / design cardinality);
        # this is a planning value, not used as a proof or search rejection.
        base = max(base, eff.equal_reference(dom, q))
    return max(1., base, dim(dom, q//2))


@lru_cache(maxsize=None)
def boundary_base(dom, q):
    d = int(INTRINSIC_DIMENSION[dom][0])
    # Surface nodes shared by multiple facets are counted only once in the
    # box formula. For other polyhedra the independent facet estimates are
    # approximate, with overlap allowances calibrated below.
    if dom in ("square", "cube", "tesseract"):
        m = ceil((q+3)/2)
        b = m**d - max(m-2, 0)**d
        bubble = 2*d
    elif dom in ("triangle", "tetra", "pentatope"):
        facet = {"triangle": "interval", "tetra": "triangle", "pentatope": "tetra"}[dom]
        qf = 2*((q+1)//2)
        b = (d+1)*symmetric_base(facet, qf)
        if dom == "triangle":
            b = max(3, 3*ceil((qf+1)/2))
        bubble = d+1
    elif dom == "disk":
        b, bubble = 2*ceil((q+1)/2), 2
    elif dom in ("ball", "shell", "hyperball"):
        b = (2 if dom == "shell" else 1)*symmetric_base("sphere3" if dom == "hyperball" else "sphere", q)
        bubble = 4 if dom == "shell" else 2
    elif dom == "prism":
        b, bubble = .8*(2*symmetric_base("triangle", q)+3*symmetric_base("square", q)), 5
    elif dom == "pyramid":
        b, bubble = .8*(symmetric_base("square", q)+4*symmetric_base("triangle", 2*((q+1)//2))), 5
    elif dom in ("cylinder", "cone"):
        # Disk caps plus a curved two-dimensional side. A generic surface
        # node has two coordinates and one independent trace weight.
        b = (2 if dom == "cylinder" else 1)*symmetric_base("disk", q)+(q+1)**2/3
        bubble = 4 if dom == "cylinder" else 3
    else:
        return symmetric_base(dom, q)
    return max(symmetric_base(dom, q), b+dim(dom, (q-bubble)//2),
               (dim(dom, q)+b)/(d+1))


@lru_cache(maxsize=None)
def baseline(family, dom, q):
    if family in ("interpolation", "symmetric_interpolation"):
        return float(dim(dom, q))
    if family == "symmetric":
        return symmetric_base(dom, q)
    if family in ("embedded", "symmetric_embedded"):
        from embedded_search import expected_counts
        return float(expected_counts(dom,q)[0])
    if family == "boundary-collocated":
        return boundary_base(dom, q)
    return fixed_base(dom, q, family in ("equal_weights", "symmetric_equal_weights") or dom in UNIFORM_WEIGHTS)


@lru_cache(maxsize=16384)
def _own_pair_cost(path,mtime_ns,size):
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        return data["points"]+len(data.get("embedding",{}).get("extra_nodes",[]))
    except (OSError,ValueError,TypeError,KeyError):
        return None


def row_cost(row):
    # Filenames always identify the high rule's count, not the pair's total.
    if getattr(row,"family",None) in ("embedded", "symmetric_embedded"):
        try:
            stat = row.path.stat()
            return _own_pair_cost(row.path,stat.st_mtime_ns,stat.st_size) or row.count
        except OSError:
            pass
    return row.count


def best_by_degree(rows):
    counts = {}
    for row in rows:
        cost = row_cost(row)
        counts[row.degree] = min(cost, counts.get(row.degree,cost))
    return counts


@lru_cache(maxsize=None)
def lower_bound(family, dom, q):
    # This planner lists only positive families. Its shared proven floor
    # includes the certified spherical cap bound; the empirical forecast
    # below remains an independent search-start estimate.
    low = search.admissible_lower_bound(FAMILIES[family], dom, q, "PI")[0]
    if family in ("symmetric", "symmetric_equal_weights", "symmetric_theoretical_weights", "boundary-collocated"):
        # The smallest nonzero orbit of B3/B4 is axial. The centre
        # is forbidden on the shell and both spherical surfaces.
        low = max(low, {"shell": 6, "sphere": 6, "sphere3": 8}.get(dom, 1))
    if family == "boundary-collocated":
        # At least one positive boundary rule on every closed surface.
        low = max(low, {"ball": 6, "shell": 12, "hyperball": 8}.get(dom, 1))
    return low


def forecast(family, dom, q, rows):
    """Analytic scale plus recent observed best counts.

    For fixed weights, projection/Bernstein estimates capture expensive
    corners, not merely the moment dimension. For symmetric and boundary
    families count invariant equations/orbit and facet DOF. Calibrate with
    a median of up to five nearest exact-degree ratios; avoid low-degree
    trivial rules when there are at least three nontrivial observations.
    """
    base = baseline(family, dom, q)
    if family in ("interpolation", "symmetric_interpolation"):
        return dim(dom, q), "exact dim(P_n)"
    counts = best_by_degree(rows)
    available = [n for n in counts if n != q]
    useful = [n for n in available if n >= 5]
    if q >= 5 and len(useful) >= 3:
        available = useful
    nearest = sorted(available, key=lambda n: (abs(n-q)+(n-q)%2, -n))[:5]
    if nearest:
        ratios = [counts[n]/baseline(family, dom, n) for n in nearest]
        factor = statistics.median(ratios)
        name = f"model x {factor:.2f} ({len(nearest)} grades)"
    else:
        factor = 1.
        name = "structural model (no samples)"
        if dom in eff.DIM:
            geometry = 5 if family == "boundary-collocated" else 2 if family in ("symmetric_equal_weights", "symmetric_theoretical_weights") else 0
            weights = 2 if family in ("equal_weights", "symmetric_equal_weights") or dom in UNIFORM_WEIGHTS and family in ("theoretical_weights", "symmetric_theoretical_weights") else 1
            if family in ("boundary-collocated", "equal_weights", "symmetric_equal_weights") or (
                    family in ("theoretical_weights", "symmetric_theoretical_weights") and dom in UNIFORM_WEIGHTS):
                empirical = eff.applicable_factor(dom, q, geometry, weights)
                if empirical is not None:
                    factor = empirical
                    name = f"published atlas calibration x {factor:.2f}"
    n = max(lower_bound(family, dom, q), ceil(base*factor))
    if family in ("equal_weights", "symmetric_equal_weights") and dom in search.GAUSSIAN_DOMAINS:
        bound = gaussian_eqw_bound(int(INTRINSIC_DIMENSION[dom][0]), min(q, 20))
        n = max(n, bound)
        name += f"; certified Gaussian minimum {bound}"
    # Preserve the nonconstant fixed-weight equation counting scale where
    # sparse observations would otherwise extrapolate an unrealistically
    # tiny count. This is just a start estimate, never a feasibility cut.
    return n, name


@lru_cache(maxsize=None)
def proven_properties(path):
    """Check exact proof digest, then derive eligibility using stored data."""
    try:
        text = path.read_text(encoding="utf-8")
        proof = json.loads(path.with_suffix(".proof").read_text(encoding="utf-8"))
        if proof.get("sha") != content_sha(text) or not proof.get("ok_stored") or not proof.get("ok_exist"):
            return None
        rule = unpack_rule(json.loads(text))
        if rule.get("status") != "proven" or rule.get("quality") != "PI" or proof.get("exist", {}).get("quality_proved") != "PI":
            return None
        spec = atlas.rule_filter_base(rule)
        interp = rule.get("interpolation")
        exact_interp = (atlas.valid_interpolation(interp) and interp["degree"] == rule["degree"]
                        and rule["points"] == dim(rule["domain"], rule["degree"]))
        # Purpose is not equivalent to interpolation metrics. The website
        # groups explicitly interpolatory rules and collocated rules.
        return spec["geometry"] >= 2, tuple(spec["weights"]), exact_interp
    except (OSError, ValueError, KeyError, TypeError):
        return None


def declared_geometry(row, metadata):
    spec = metadata.get(row.family, {}).get("filter", {})
    return spec.get("geometryByDomain", {}).get(row.domain, spec.get("geometry", 0))


@lru_cache(maxsize=16384)
def _embedded_at(path, mtime_ns, size, proof_mtime_ns):
    """Inspect persisted metadata once per file revision, not every plan sweep.

    This is an inventory hint; the numerical checker and proof independently
    verify metadata before publication. A stale proof is not accepted here.
    """
    try:
        text = path.read_text(encoding="utf-8")
        if '"embedding"' not in text:
            return False
        rule = json.loads(text)
        info = rule.get("embedding", {})
        if (info.get("status") != "found" or info.get("degree") != rule["degree"]-2
                or not 0 < info.get("points", 0) < rule["points"]
                or info.get("quality") != "PI"):
            return False
        proof = json.loads(path.with_suffix(".proof").read_text(encoding="utf-8"))
        from verify_embedding import valid_certificate
        if (proof.get("sha") == content_sha(text) and proof.get("ok_stored")
                and proof.get("ok_exist") and proof.get("exist", {}).get("quality_proved") == "PI"
                and valid_certificate(rule,path=path)):
            return rule["points"]+len(info.get("extra_nodes",[]))
        return False
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        return False


def embedded_record(row):
    if not row.proof_exists:
        return False
    try:
        stat = row.path.stat()
        proof_stat = row.path.with_suffix(".proof").stat()
        return _embedded_at(row.path, stat.st_mtime_ns, stat.st_size, proof_stat.st_mtime_ns)
    except OSError:
        return False


def category_coverage(catalog, metadata, maximum, categories=None):
    """Minimum known count for each filter category, at each exact degree.

    Use the site's cumulative geometry semantics (except Embedded): a declared interpolation
    or boundary rule covers the corresponding broader filter. Equal and
    theoretical weights are independent. Other candidates use verified
    stored numerical properties; do not assume arbitrary positive rules
    satisfy a family guarantee. No expensive facet solve is launched.
    """
    exact = defaultdict(dict)
    relevant = defaultdict(list)
    categories = set(FAMILIES) if categories is None else set(categories)
    want_embedded = "embedded" in categories
    want_sym_embedded = "symmetric_embedded" in categories
    for (_, dom), rows in catalog.items():
        # Include the least-count rule above the horizon from each family,
        # since it still covers lower degrees on the Home matrix.
        above = [r for r in rows if r.degree > maximum]
        selected = [r for r in rows if r.degree <= maximum]
        if above:
            selected.append(min(above, key=lambda r: (r.count, r.degree)))
        for r in selected:
            relevant[dom,r.degree].append(r)
    for (dom, degree), rows in relevant.items():
        remaining = categories-{"embedded", "symmetric_embedded"}
        for row in sorted(rows, key=lambda r: (r.count, r.family)):
            own = [key for key, fid in FAMILIES.items() if row.family == fid and key not in ("embedded", "symmetric_embedded")]
            flags = set(own)
            if row.family == "symmetric_interpolation":
                flags.update(("symmetric", "interpolation"))
            elif row.family == "symmetric_equal_weights":
                flags.update(("symmetric", "equal_weights"))
            elif row.family == "symmetric_theoretical_weights":
                flags.update(("symmetric", "theoretical_weights"))
            # A partial pair's cost depends on extra low-only nodes. A rule
            # with fewer upper nodes may still cost more evaluations.
            best_pair = exact["embedded",dom].get(degree)
            if want_embedded and degree>=3 and degree<=maximum and (best_pair is None or row.count<best_pair):
                cost = row_cost(row) if row.family in ("embedded", "symmetric_embedded") else embedded_record(row)
                if cost:
                    exact["embedded",dom][degree] = min(cost,best_pair or cost)
            if want_sym_embedded and degree >= 3 and degree <= maximum:
                current = exact["symmetric_embedded", dom].get(degree)
                if current is None or row.count < current:
                    cost = row_cost(row) if row.family == "symmetric_embedded" else embedded_record(row)
                    if cost:
                        from symmetric_embedding import is_symmetric_embedded
                        try:
                            rule = unpack_rule(json.loads(row.path.read_text(encoding="utf8")))
                            if row.family == "symmetric_embedded" or is_symmetric_embedded(rule):
                                exact["symmetric_embedded",dom][degree] = min(cost, current or cost)
                        except (OSError, ValueError, TypeError, KeyError):
                            pass
            geo = declared_geometry(row, metadata)
            if geo >= 4 or "interpolation" in row.path.parts:
                flags.update(("symmetric", "interpolation"))
            if geo == 5 or row.family == "boundary_collocated_recursive":
                flags.add("boundary-collocated")
            # Fast path from guaranteed fixed-weight families.
            if dom in UNIFORM_WEIGHTS and flags.intersection(("equal_weights", "theoretical_weights")):
                flags.update(("equal_weights", "theoretical_weights"))
                if "symmetric" in flags:
                    flags.update(("symmetric_equal_weights", "symmetric_theoretical_weights"))
            need = remaining-flags
            if row.proof_exists and need.intersection(("symmetric", "equal_weights", "symmetric_equal_weights", "theoretical_weights", "symmetric_theoretical_weights", "symmetric_interpolation")):
                props = proven_properties(row.path)
                if props:
                    sym, weights, interp = props
                    if sym:
                        flags.add("symmetric")
                        if interp:
                            flags.add("symmetric_interpolation")
                    if "equal" in weights:
                        flags.add("equal_weights")
                        if sym:
                            flags.add("symmetric_equal_weights")
                    if "theoretical" in weights:
                        flags.add("theoretical_weights")
                        if sym:
                            flags.add("symmetric_theoretical_weights")
            for family in remaining.intersection(flags):
                exact[family,dom][degree] = row.count
            remaining.difference_update(flags)
            best_pair = exact["embedded",dom].get(degree)
            sym_pair = exact["symmetric_embedded",dom].get(degree)
            regular_done = not want_embedded or degree < 3 or degree > maximum or best_pair is not None and row.count >= best_pair
            sym_done = not want_sym_embedded or degree < 3 or degree > maximum or sym_pair is not None and row.count >= sym_pair
            if not remaining and regular_done and sym_done:
                break
    return exact


def source_for(family, candidates, metadata, maximum):
    """A same-degree proven rule that really meets the target family.

    A boundary flag is accepted only from a guaranteed collocated family.
    An interpolation rule must have exactly dim(P_n) unisolvent nodes;
    ordinary interpolation metrics alone do not make it interchangeable.
    """
    if family in ("embedded", "symmetric_embedded"):
        # The existing-rule backfill already exposes the subset. Do not copy
        # the same high rule into another family merely to mark the property.
        return None
    for row in candidates:
        if row.count > maximum or row.family == FAMILIES[family] or not row.proof_exists:
            continue
        if family == "boundary-collocated" and row.family != "boundary_collocated_recursive":
            continue
        props = proven_properties(row.path)
        if not props:
            continue
        sym, weights, interp = props
        if (family == "symmetric" and sym or family == "boundary-collocated" and sym
                or family == "interpolation" and interp or family == "equal_weights" and "equal" in weights
                or family == "symmetric_interpolation" and sym and interp
                or family == "symmetric_equal_weights" and sym and "equal" in weights
                or family == "symmetric_theoretical_weights" and sym and "theoretical" in weights
                or family == "theoretical_weights" and "theoretical" in weights):
            return row
    return None


def solver_available(family, dom, q):
    fid = FAMILIES[family]
    if fid in search.SYMMETRIC_FIXED:
        return search.symmetric_fixed_solver_available(fid, dom, q)
    if family == "symmetric_embedded":
        return (search.CODE / "embedded_symmetric_search.py").is_file()
    if family == "symmetric_interpolation":
        return ((search.CODE / "symmetric_interpolation_search.py").is_file() and (dom in ("triangle", "tetra", "pentatope") or (dom, q) in (("cone", 1), ("prism", 2)))
                or (search.CODE / "symmetric_axial_interpolation.py").is_file() and (
                    dom == "prism" and q >= 3 and q % 6 != 1
                    or dom == "pyramid" and q in (4, 6))
                or (search.CODE / "cone_symmetric_interpolation.py").is_file() and dom == "cone" and 2 <= q <= 5)
    return (dom in search.DOMAINS.get(fid, ()) and not (
        family == "boundary-collocated" and (
            (dom in search.FOUR_D and q > search.COLLOCATED_4D_MAX_DEGREE)
            or (dom == "hyperball" and q > search.COLLOCATED_HYPERBALL_MAX_DEGREE))))


def plan(root=ROOT, maximum=51, priority=20, families=tuple(FAMILIES),
         domains=DOMAINS, improvements=False, copies=True, coverage_only=False,
         exact_family=False, selected=None):
    catalog, metadata = inventory(root)
    included_domains = set(domains)
    included_families = set(families)
    if selected is not None:
        included_domains.intersection_update(dom for _,dom in selected)
        included_families.intersection_update(family for family,_ in selected)
    subset = {(family,dom):rows for (family,dom),rows in catalog.items() if dom in included_domains}
    coverage = category_coverage(subset, metadata, maximum, included_families)
    exact_sources = defaultdict(list)
    for (_, dom), rows in catalog.items():
        for row in rows:
            if row.degree <= maximum:
                exact_sources[dom, row.degree].append(row)
    for rows in exact_sources.values():
        rows.sort(key=lambda r: (r.count, r.family, str(r.path)))
    jobs = []
    for family in families:
        fid = FAMILIES[family]
        for dom in domains:
            if selected is not None and (family, dom) not in selected:
                continue
            rows = catalog[fid, dom]
            pool = rows
            if dom in UNIFORM_WEIGHTS and family in ("equal_weights", "theoretical_weights"):
                other = "theoretical_weights" if family == "equal_weights" else "equal_weights"
                pool = rows+catalog[other, dom]
            counts = best_by_degree(rows)
            for q in range(1, maximum+1):
                if not meaningful(family, dom, q):
                    continue
                have = counts.get(q)
                higher = None if family in ("embedded", "symmetric_embedded") else min((n for degree, n in counts.items() if degree > q), default=None)
                if have is not None and not improvements:
                    continue
                visible = (coverage[family,dom].get(q) if family in ("embedded", "symmetric_embedded") else
                           min((value for degree,value in coverage[family,dom].items() if degree >= q), default=None))
                if coverage_only and visible is not None:
                    continue
                est, model = forecast(family, dom, q, pool)
                cap = min([n for n in (have, higher) if n is not None], default=None)
                if cap is not None and cap <= est:
                    continue
                # A covered filter cell only needs numerical work if there
                # is a realistic saving, except in explicit family mode.
                if have is not None and est >= .90*have:
                    continue  # optional improvements should offer material savings
                # A higher-degree rule is useful coverage, not an exact-degree
                # entry. Only plan a lower-degree search if it could save nodes.
                src = source_for(family, exact_sources[dom, q], metadata,
                                 min(cap-1 if cap else est*1.35, est*1.35)) if copies else None
                if not src and not exact_family and visible is not None and visible <= est:
                    continue
                if src:
                    est, model = src.count, "verified same-degree source"
                    action = "copy/check"
                elif not solver_available(family, dom, q):
                    action = "needs solver"
                else:
                    action = "search"
                if family == "boundary-collocated" and metadata.get(fid, {}).get("filter", {}).get(
                        "geometryLimitByDomain", {}).get(dom, 5) < 5:
                    action += " [web hidden]"
                jobs.append(Job(1 if q <= priority else 2, family, dom, q, est,
                                have, visible, higher, action, model, str(src.path.relative_to(root)) if src else ""))
    order = {f:i for i,f in enumerate(FAMILIES)}
    # All low-degree jobs first, increasing expected cost within each phase.
    return sorted(jobs, key=lambda j: (j.phase, int(j.cover is not None) if j.phase == 1 else 0,
                                         j.estimate, j.degree, order[j.family], j.domain))


def scheduled_jobs(series, root=ROOT, *, maximum=None, continuous=False, blocked=None):
    """Use exactly the planning order for the selected Atlas families.

    Refresh after a short batch, skip concurrently completed files, and give
    every fresh target a turn before repeating failed fits. A continuous
    search gradually extends the horizon rather than stopping at degree 51.
    """
    inverse = {fid: name for name, fid in FAMILIES.items()}
    mapping = {(inverse[search.logical_family(folder)], dom): folder
               for dom, folder in series if search.logical_family(folder) in inverse}
    if not mapping:
        return
    blocked = blocked if blocked is not None else set()
    horizon = maximum or 51
    visits = defaultdict(int)
    while True:
        jobs = plan(root=root, maximum=horizon, selected=mapping,
                    copies=False, exact_family=False)
        candidates = []
        for rank, job in enumerate(jobs):
            folder = mapping[job.family, job.domain]
            key = job.degree, job.domain, folder
            if job.action.startswith("needs solver") or key in blocked:
                continue
            candidates.append((visits[key], rank, key, job.estimate))
        candidates.sort()
        fresh = [row for row in candidates if row[0] == 0]
        if not continuous:
            for _, _, key, estimate in fresh:
                yield (*key, estimate)
            return
        if not fresh:
            # Retry a bounded batch at the current frontier before expanding.
            # No permanent artificial degree limit or endlessly repeated gap.
            if not candidates:
                time.sleep(1)
            horizon += 2
        for _, _, key, estimate in (fresh or candidates)[:16]:
            if search.degree_present(key[2], key[1], key[0]):
                continue
            visits[key] += 1
            yield (*key, estimate)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-degree", type=int, default=51)
    parser.add_argument("--priority-degree", type=int, default=20)
    parser.add_argument("--family", choices=FAMILIES, action="append")
    parser.add_argument("--domain", choices=DOMAINS, action="append")
    parser.add_argument("--improvements", action="store_true", help="also seek substantial savings in already populated exact degrees")
    parser.add_argument("--coverage-only", action="store_true", help="only list cells without a known rule meeting the filter")
    parser.add_argument("--exact-family", action="store_true", help="include exact family gaps even if another family covers the filter")
    parser.add_argument("--no-copies", action="store_true", help="omit cross-family eligibility checks")
    parser.add_argument("--limit", type=int, help="show only the first N jobs")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--searchable-only", action="store_true", help="omit targets requiring a new solver")
    parser.add_argument("--summary", action="store_true", help="show open targets through priority degree by family and domain")
    args = parser.parse_args(argv)
    if args.max_degree < 1 or args.priority_degree < 1 or args.limit is not None and args.limit < 1:
        parser.error("degrees and limit must be positive")
    jobs = plan(maximum=args.max_degree, priority=args.priority_degree,
                families=args.family or tuple(FAMILIES), domains=args.domain or DOMAINS,
                improvements=args.improvements, copies=not args.no_copies, coverage_only=args.coverage_only, exact_family=args.exact_family)
    if args.searchable_only:
        jobs = [job for job in jobs if not job.action.startswith("needs solver")]
    if args.summary:
        header = ["domain", *FAMILIES, "total"]
        table = []
        for dom in args.domain or DOMAINS:
            counts = [sum(job.domain == dom and job.family == family and job.phase == 1 for job in jobs)
                      for family in FAMILIES]
            table.append([dom, *counts, sum(counts)])
        table.append(["total", *[sum(row[i] for row in table) for i in range(1,len(header))]])
        if args.csv:
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(table)
        else:
            rows = [header]+table
            widths = [max(len(str(row[i])) for row in rows) for i in range(len(header))]
            for row in rows:
                print("  ".join(str(x).ljust(widths[i]) for i,x in enumerate(row)))
        return 0
    header = ["rank"]+[f.name for f in fields(Job)]
    rows = [[rank, *[getattr(job, f.name) for f in fields(Job)]] for rank, job in enumerate(jobs, 1)]
    if args.limit:
        rows = rows[:args.limit]
    if args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    else:
        print(f"{len(jobs)} open targets; {sum(j.phase == 1 for j in jobs)} through degree {args.priority_degree}.")
        print("Interval and Gaussian line numerical search excluded; no boundary jobs on closed surfaces or Gaussian spaces.")
        print("Low-degree uncovered filter cells first; then savings or family gaps. Above the priority degree, increasing estimate.")
        print("cover = best known filter count; own_cover = higher degree in exact family.")
        print("Estimates guide starts only; 'needs solver' = not currently dispatched.")
        rows = [header]+[[str(x) if x is not None else "-" for x in row] for row in rows]
        widths = [max(len(str(row[i])) for row in rows) for i in range(len(header))]
        for row in rows:
            print("  ".join(str(x).ljust(widths[i]) for i,x in enumerate(row)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
