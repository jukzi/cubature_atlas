"""Find lower-degree companion rules on a fixed upper-degree node set.

The fixed-node scan seeks a *proper* subset of the existing nodes, with
independently chosen weights. Validation also supports complete or partial
embedding: one or more shared nodes and optional additional low-only nodes.
Except for the exact closed-grid Newton-Cotes construction, the search
results here are numerical. In particular a rank test
and two independent quadrature proofs do not prove the existence of an exact
pair sharing the same perturbed coordinates. ``no_reduction`` merely means
that this search found no admissible proper subset at the stored coordinates.
Even full column rank cannot exclude a partially embedded pair with additional
lower-only coordinates.
"""
from __future__ import annotations

import json
import math
import os
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

# Also apply when imported directly by the command-line backfill, before
# NumPy initializes BLAS. The build already establishes these settings.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy import linalg, optimize, spatial

from add_interpolation import (Unavailable, dimension_cap, evaluation_matrix,
                               memory_budget, space_dimension, valid_metrics,
                               preferred_reduction, character_groups, RADIAL)
from rule_io import unpack_rule


# The same normalized moment tolerance as the Atlas. The fit additionally
# controls the orthonormal-basis residual, which is much harder to satisfy
# accidentally than the monomial residual for high polynomial degrees.
# Import build_atlas lazily because its validator imports this module.
def _atlas():
    import build_atlas
    return build_atlas


def _arrays(rule):
    if "weights" not in rule:
        rule = unpack_rule(rule)
    x = np.asarray(rule["nodes"], dtype=np.float64)
    w = np.asarray(rule["weights"], dtype=np.float64)
    dom = rule["domain"]
    degree = rule["degree"]
    n = rule["points"]
    if (dom not in _atlas().DIM or type(degree) is not int or degree < 1
            or type(n) is not int or n < 1 or x.shape != (n, _atlas().DIM[dom])
            or w.shape != (n,) or not np.isfinite(x).all() or not np.isfinite(w).all()
            or len(np.unique(x, axis=0)) != n):
        raise ValueError("invalid upper rule dimensions, nodes or weights")
    return rule, x, w


def _meta(degree, status, **values):
    return {"degree": degree, "status": status, **values}


def _field_span(raw, field):
    """Find one top-level JSON field without reserializing any other token."""
    decoder = json.JSONDecoder()
    start = end = None

    def ws(i):
        while i < len(raw) and raw[i].isspace():
            i += 1
        return i

    i = ws(0)
    if i == len(raw) or raw[i] != '{':
        raise ValueError("rule must be a JSON object")
    object_start = i
    i = ws(i+1)
    while raw[i] != '}':
        key, i = decoder.raw_decode(raw, i)
        i = ws(i)
        if raw[i] != ':':
            raise ValueError("invalid JSON key")
        first = ws(i+1)
        _, i = decoder.raw_decode(raw, first)
        if key == field:
            if start is not None:
                raise ValueError(f"duplicate {field} key")
            start, end = first, i
        i = ws(i)
        if raw[i] == '}':
            break
        if raw[i] != ',':
            raise ValueError("invalid JSON separator")
        i = ws(i+1)
    insertion = i
    while insertion and raw[insertion-1].isspace():
        insertion -= 1
    empty = not raw[object_start+1:insertion].strip()
    return start, end, insertion, empty


def exact_json(value):
    """JSON preserving Decimal values as number tokens, never strings.

    This is needed for signed Newton-Cotes companions: ordinary binary64
    serialization would destroy their high-order moment cancellations.
    Other primitive values retain the usual compact JSON representation.
    """
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError('nonfinite Decimal embedding value')
        return str(value)
    if isinstance(value, (tuple,list)):
        return '[' + ','.join(exact_json(v) for v in value) + ']'
    if isinstance(value,dict):
        return '{' + ','.join(json.dumps(k,ensure_ascii=True)+':'+exact_json(v) for k,v in value.items()) + '}'
    return json.dumps(value,allow_nan=False,separators=(',',':'))


def _replace_field(raw, field, value):
    start, end, insertion, empty = _field_span(raw, field)
    payload = exact_json(value)
    if start is not None:
        return raw[:start] + payload + raw[end:]
    newline = '\r\n' if '\r\n' in raw else '\n'
    comma = '' if empty else ','
    return raw[:insertion] + comma + newline + ' ' + json.dumps(field) + ': ' + payload + raw[insertion:]


def replace_embedding(raw, info):
    """Edit only the top-level embedding object; preserve other decimal tokens."""
    return _replace_field(raw, 'embedding', info)


def replace_embedding_certificate(raw, result):
    """Add or replace only the nested certificate, preserving lower weights.

    Literature lower weights can have considerably more digits than a
    float64. CI must never parse and dump the embedding object to attach
    a certificate: doing so would silently change its exact proof core.
    """
    a, b, _, _ = _field_span(raw, 'embedding')
    if a is None:
        raise ValueError('cannot certify absent embedding')
    original = raw[a:b]
    info = json.loads(original)
    if not isinstance(info, dict) or info.get('status') != 'found':
        raise ValueError('cannot certify an embedding without a found companion')
    updated = _replace_field(original, 'certificate', result)
    return raw[:a] + updated + raw[b:]


def validate(rule):
    """Return validation errors for optional companion metadata (empty if valid).

    This is the fast family/build check; it independently verifies every
    declared subset and every lower monomial moment without moving points.
    Stored diagnostics are not trusted, and no global optimality is asserted.
    The separate lower quality may be positive or signed even when the
    upper rule is positive. Only the dedicated Atlas PI family requires
    positivity in both rules.
    """
    info = rule.get("embedding")
    if info is None:
        return []
    try:
        n, upper_degree = rule["points"], rule["degree"]
        if type(n) is not int or n < 1 or type(upper_degree) is not int or upper_degree < 1:
            raise ValueError("invalid upper rule count or degree")
        degree = upper_degree - 2
        if not isinstance(info, dict):
            raise ValueError("embedding must be an object")
        status = info.get("status")
        if degree < 1:
            if status != "not_applicable" or set(info) != {"status"}:
                raise ValueError("embedding requires upper degree at least 3")
            return []
        if type(info.get("degree")) is not int or info["degree"] != degree:
            raise ValueError("embedded degree must be exactly upper degree minus two")
        count = info.get("points")
        if status == "unavailable":
            if count is not None or "weights" in info or "quality" in info or "extra_nodes" in info:
                raise ValueError("unavailable embedding must not claim a node count or weights")
            if "reason" in info and not isinstance(info['reason'], str):
                raise ValueError("invalid unavailability reason")
            return []
        if type(count) is not int:
            raise ValueError("embedding node count must be an integer")
        if status == "no_reduction":
            if count != n or "weights" in info or "quality" in info or "extra_nodes" in info:
                raise ValueError("no-reduction record must contain just the unchanged upper count")
            return []
        if status != "found" or not 1 <= count < n:
            raise ValueError("embedding needs a nonempty lower rule with fewer nodes than the upper rule")
        # Closed Newton-Cotes source coordinates and signed weights can
        # contain hundreds of significant decimal digits. The build's
        # ordinary float parser is insufficient; reload the exact input
        # from its verified path rather than trusting rounded coefficients.
        nc = (rule.get('family')=='newton_cotes' and rule.get('domain')=='interval'
              and not info.get('extra_nodes'))
        if nc and rule.get('_path'):
            text = Path(rule['_path']).read_text(encoding='utf-8')
            file_rule = unpack_rule(json.loads(text))
            source_rule = rule if 'weights' in rule else unpack_rule(rule)
            if (file_rule.get('id')!=source_rule.get('id') or file_rule.get('embedding')!=info
                    or not np.array_equal(file_rule['nodes'],source_rule['nodes'])
                    or not np.array_equal(file_rule['weights'],source_rule['weights'])):
                raise ValueError('Newton-Cotes validation input disagrees with the stored file')
            rule = unpack_rule(json.loads(text,parse_float=Decimal))
            info = rule['embedding']
        # Only a claimed companion needs the full point data. The other
        # statuses are conservative and never enable an Embedded filter.
        rule, x, w = _arrays(rule)
        if np.any(w == 0):
            raise ValueError("upper rule cannot contain zero weights")
        raw = info.get("weights")
        extra = info.get("extra_nodes", [])
        if not isinstance(raw, list) or not raw or len(raw) > n:
            raise ValueError("embedding needs at least one shared index/weight pair")
        if not isinstance(extra, list) or len(raw) + len(extra) != count:
            raise ValueError("lower node count must equal shared plus extra nodes")
        indices = []
        weights = []
        for row in raw:
            if not isinstance(row, (tuple, list)) or len(row) != 2:
                raise ValueError("embedding entries must be [node index, weight] pairs")
            i, weight = row
            if type(i) is not int or not 0 <= i < n or (indices and i <= indices[-1]):
                raise ValueError("embedding indices must be unique, sorted and in range")
            if type(weight) not in (int, float, Decimal) or not math.isfinite(weight) or weight == 0:
                raise ValueError("embedding weights must be finite nonzero numbers")
            indices.append(i)
            weights.append(weight)
        lower_x = x[indices]
        lower_w = np.asarray(weights,dtype=float)
        if extra:
            dim = x.shape[1]
            for row in extra:
                if (not isinstance(row, (tuple,list)) or len(row) != dim+1
                        or any(type(v) not in (int,float,Decimal) or not math.isfinite(v) for v in row)
                        or row[-1] == 0):
                    raise ValueError("extra lower nodes must contain finite coordinates and a nonzero weight")
            arr = np.asarray(extra,dtype=float)
            # Extra means low-only. A coincident point anywhere in the
            # upper array must instead be represented by its shared index.
            if len(np.unique(np.vstack((x,arr[:,:-1])),axis=0)) != n+len(extra):
                raise ValueError("extra lower node duplicates an upper or another extra node")
            lower_x = np.vstack((lower_x,arr[:,:-1]))
            lower_w = np.r_[lower_w,arr[:,-1]]
        atlas = _atlas()
        quality = atlas.quality(float(lower_w.min()), atlas.margin(rule["domain"], lower_x))
        if info.get("quality") != quality:
            raise ValueError("stored embedding quality must agree with the lower rule")
        if rule.get("family") == "embedded" and quality != "PI":
            raise ValueError("Atlas embedded PI family requires positive closed-domain lower weights")
        if nc:
            from newton_cotes_embedding import certify as certify_nc
            def frac(v):
                return Fraction(str(v)) if type(v) is float else Fraction(v)
            # Independently check the exact canonical witness and stored
            # decimal rounding bound, including the nonzero next moment.
            certify_nc(upper_degree,[[frac(p[0])] for p in rule['nodes']],
                       [frac(v) for v in rule['weights']],indices,[frac(v) for v in weights],
                       rule['quality'],quality)
            return []
        residual = atlas.moment_residual(rule["domain"], degree, lower_x, lower_w)
        if not math.isfinite(residual) or residual > atlas.RES_TOL:
            raise ValueError(f"embedded rule moment residual {residual:.3g} exceeds {atlas.RES_TOL:.0e}")
        # A lower rule that integrates the next degree at the stock
        # tolerance is not a defensibly distinct d−2 companion.  This is
        # conservative for very high-degree monomial bases: we never claim
        # a specific lower degree based on a smaller observed difference.
        next_residual = atlas.moment_residual(rule["domain"], degree + 1, lower_x, lower_w)
        # Absolute monomial moments of high degree are far below the stock
        # tolerance (triangle, degree >= 18), so also measure the next
        # degree in the L2-orthonormal basis; this only ever makes a
        # distinct companion easier to recognise, never weakens exactness.
        next_residual = max(next_residual, _orthonormal_residual(rule["domain"], degree + 1, lower_x, lower_w))
        if not math.isfinite(next_residual) or next_residual <= atlas.RES_TOL:
            raise ValueError("embedded lower rule also integrates the next degree; expected precise gap two")
        if rule["domain"] == "interval":
            # Monomial tests alone are too weak on high one-dimensional grades.
            from family_checks import legendre_error
            orthogonal_error = float(legendre_error(lower_x[:, 0], lower_w, degree)) / atlas.VOL['interval']
            if not math.isfinite(orthogonal_error) or orthogonal_error > atlas.RES_TOL:
                raise ValueError(f"embedded interval Legendre residual {orthogonal_error:.3g} exceeds {atlas.RES_TOL:.0e}")
    except (ValueError, KeyError, TypeError, ArithmeticError, IndexError, OSError) as error:
        return [str(error)]
    return []


def _orthonormal_residual(domain, degree, x, w):
    """Residual of all moments through `degree` in the orthonormal basis (0.0 if unavailable)."""
    try:
        if len(x) * space_dimension(domain, degree) > 3e7:
            return 0.0
        a = _matrix(domain, degree, x, None, None)
        b = _targets_exact(a)
        r = float(np.max(np.abs(a @ (np.asarray(w, dtype=float) / _atlas().VOL[domain]) - b)))
        return r if math.isfinite(r) else 0.0
    except (Unavailable, ValueError, ArithmeticError, MemoryError, IndexError, FloatingPointError):
        return 0.0


def _targets_exact(a):
    b = np.zeros(a.shape[0])
    b[0] = math.copysign(1.0, a[0, 0])
    return b


def _cardinal_bound(domain, degree, x):
    """A product Lagrange basis spans the node deltas at total degree <= bound.

    This sufficient condition doesn't assume a full tensor grid or symmetry:
    a subset of a Cartesian product already has this property. It is most
    useful for interval formulas and multidimensional Gaussian grids.
    """
    return sum(len(np.unique(col)) - 1 for col in x.T) <= degree


def _interpolation_full_rank(rule, degree, count):
    """Reuse a numerically checked *square* interpolation matrix.

    A condition number for a merely tall interpolation matrix says nothing
    about independence of all the nodes. Stored metrics are numerical
    evidence, not an interval certificate, and a borderline condition
    number is deliberately left to a fresh rank calculation.
    """
    meta = rule.get("interpolation")
    if not valid_metrics(meta):
        return False
    p = meta["degree"]
    return (p <= degree and space_dimension(rule["domain"], p) == count
            and meta["condition"] * count * np.finfo(float).eps < 0.1)


def _reduced_full_rank(domain, degree, x, budget, max_work, reduction):
    """Check all singular-value blocks of an exact reflection group.

    Within each group character, orbit rows differ by known signs; the
    weighted representative matrix has the same nonzero singular values.
    Rank is the sum of character ranks, but thresholds use the maximum
    singular value of the *whole* matrix. A rank-deficient or unresolved
    block cannot establish absence of a proper fixed-node subset.
    """
    (reps, factors, axes), swapped = reduction
    if not axes:
        return False
    groups = character_groups(domain, degree, axes)
    nr, N, M = len(reps), len(x), space_dimension(domain, degree)
    work = sum(nr*len(cols)*min(nr,len(cols)) for cols in groups)
    if max_work is not None and work > max_work:
        raise Unavailable("reflection blocks exceed requested work limit")
    if sum(min(nr, len(cols)) for cols in groups) < N:
        return False
    values = []
    for cols in groups:
        nc = len(cols)
        # Radial basis generates all solid harmonics, even if a selected
        # character has few columns. Other bases keep only O(degree^2)
        # recurrence tables per row. Account for the temporaries as well
        # as LAPACK storage, and stream feature rows when the tall matrix
        # fits only with a smaller column block.
        dim = x.shape[1]
        if domain in RADIAL:
            intermediate = math.comb(degree+dim,dim)
            if degree >= 2:
                intermediate -= math.comb(degree+dim-2,dim)
        else:
            intermediate = (degree+1)**2 * dim
        base = 8*nr*intermediate
        need = base + 8*(7*nr*nc+3*min(nr,nc)**2)
        if need <= budget:
            a = evaluation_matrix(domain, degree, reps, cols, swapped)
            a *= factors[:, None]
            if not np.all(np.isfinite(a)):
                raise Unavailable("nonfinite reflection block")
            values.append(linalg.svdvals(a, overwrite_a=True, check_finite=False))
            del a
        else:
            # Accumulate R from transposed basis blocks: the QR is applied
            # to feature rows, not evaluation nodes. Every compression
            # preserves the singular values without forming normal equations.
            reserve = base + 8*8*nr*nr
            chunk = min(nc, (budget-reserve)//(8*12*nr))
            if chunk < 1:
                raise Unavailable("reflection block exceeds available RAM")
            if max_work is not None and (math.ceil(nc/chunk)*nr**3+work > max_work):
                raise Unavailable("streamed reflection QR exceeds requested work limit")
            r = np.empty((0,nr),order='F')
            for i in range(0,nc,chunk):
                a = evaluation_matrix(domain,degree,reps,cols[i:i+chunk],swapped)
                a *= factors[:,None]
                if not np.all(np.isfinite(a)):
                    raise Unavailable("nonfinite reflection block")
                a = np.asfortranarray(np.vstack((r,a.T)))
                r, = linalg.qr(a,mode='r',overwrite_a=True,check_finite=False)
                # The full mode-r return has some all-zero trailing rows.
                r = np.asfortranarray(r[:nr])
            values.append(linalg.svdvals(r,overwrite_a=True,check_finite=False))
    s = np.concatenate(values)
    if not len(s) or not np.isfinite(s).all() or s.max() <= 0:
        raise Unavailable("invalid reflection singular values")
    threshold = max(N,M)*np.finfo(float).eps*float(s.max())
    return np.count_nonzero(s > threshold) == N



def _matrix(domain, degree, x, budget, max_work):
    n, m = len(x), space_dimension(domain, degree)
    # The matrix, its QR workspace and basis intermediate arrays need to fit.
    # Conservative reserve avoids trying an oversized LAPACK factorization.
    need = 8 * (7 * n * m + 3 * min(n, m)**2)
    if budget is not None and need > budget:
        raise Unavailable(f"degree {degree}: {m} x {n} basis, estimated workspace {need / 2**20:.0f} MiB exceeds {budget / 2**20:.0f} MiB available")
    if max_work is not None and n * m * min(n, m) > max_work:
        raise Unavailable(f"degree {degree}: requested work limit exceeded")
    a = np.asfortranarray(evaluation_matrix(domain, degree, x).T)
    a *= math.sqrt(_atlas().VOL[domain])
    if not np.all(np.isfinite(a)) or a.shape != (m, n):
        raise Unavailable("nonfinite or incomplete basis")
    # The first basis function is a normalized constant, all others have
    # zero integral for the uniform reference measure. QR sign can be −1.
    constant = float(a[0, 0])
    if abs(abs(constant) - 1.0) > 1e-10 or not np.allclose(a[0], constant, rtol=0, atol=1e-12):
        raise Unavailable("basis is not normalized by the domain volume")
    return a


def _qr(a):
    r, piv = linalg.qr(a, mode="r", pivoting=True, overwrite_a=False, check_finite=False)
    diag = np.abs(np.diag(r))
    if len(diag) == 0 or not math.isfinite(diag[0]) or diag[0] == 0:
        raise Unavailable("zero or nonfinite Vandermonde rank")
    # Only numerical rank is claimed. Near singular cases are checked again
    # against all basis equations after fitting the subset.
    tol = max(a.shape) * np.finfo(float).eps * diag[0]
    rank = int(np.count_nonzero(diag > tol))
    return r[:rank, :], piv, rank


def _targets(a, w):
    # w uses normalized physical weights. A is L2-orthonormal up to the
    # sqrt(volume) scale; constant integrates to its sign, nonconstants to 0.
    b = np.zeros(a.shape[0])
    b[0] = math.copysign(1.0, a[0, 0])
    # Some basis implementations evaluate restrictions (sphere/torus) after
    # a tiny projection onto the surface. Exact reference b is preferable;
    # a badly conditioned or incorrect upper residual will not seed a claim.
    if np.max(np.abs(a @ w - b)) > 1e-8:
        raise Unavailable("upper rule or numerical basis does not reproduce the lower orthogonal moments reliably")
    return b


def _candidate(rule, a, b, x, support, positive):
    """Polish on the exact moment RHS and check the whole lower system."""
    indices = np.unique(np.asarray(support, dtype=np.intp))
    if not len(indices) or len(indices) >= len(x):
        return None
    atlas = _atlas()
    v = atlas.VOL[rule["domain"]]
    tol = atlas.RES_TOL
    try:
        weights, _, _, _ = linalg.lstsq(a[:, indices], b, cond=max(a.shape)*np.finfo(float).eps,
                                        check_finite=False, lapack_driver="gelsy")
    except linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(weights)):
        return None
    # Try removing all cancellation-sized weights before considering them
    # valid nodes. Refit and check, never silently truncate a needed weight.
    tiny = np.abs(weights) <= max(1e-14, np.max(np.abs(weights)) * 1e-13)
    if np.any(tiny) and not np.all(tiny):
        trimmed = _candidate(rule, a, b, x, indices[~tiny], positive)
        if trimmed is not None:
            return trimmed
    if np.any(weights == 0) or (positive and np.any(weights <= 0)):
        return None
    residual = float(np.max(np.abs(a[:, indices] @ weights - b)))
    if not math.isfinite(residual) or residual > tol:
        return None
    lower = weights * v
    quality = atlas.quality(float(lower.min()), atlas.margin(rule["domain"], x[indices]))
    result = _meta(rule["degree"] - 2, "found", points=int(len(indices)), quality=quality,
                   weights=[[int(i), float(w)] for i, w in zip(indices, lower)])
    if validate(dict(rule, embedding=result)):
        return None
    return result


def _nullspace_support(r, piv, w, rank):
    """Cheap first removal in both directions along each trial null vector.

    No node positions are changed. Return candidates dropping one or more
    weights simultaneously; the LP search can produce much sparser supports.
    """
    ws = w[piv]
    for col in range(rank, len(piv)):
        c = np.zeros(len(piv))
        c[col] = 1
        c[:rank] = linalg.solve_triangular(r[:, :rank], -r[:, col], check_finite=False)
        for sign in (1, -1):
            direction = sign * c
            mask = direction > 0
            if not mask.any():
                continue
            step = np.min(ws[mask] / direction[mask])
            if not np.isfinite(step) or step < 0:
                continue
            new = ws - step * direction
            # The hitting coordinate is mathematically zero; possible tied
            # hits get removed together, then checked by a complete refit.
            hit = np.flatnonzero(mask)[np.argmin(ws[mask] / direction[mask])]
            new[hit] = 0
            support = piv[np.abs(new) > max(1e-14, np.max(np.abs(new)) * 1e-13)]
            yield support


def tableau_support(r, piv, w, seconds=12):
    """Positive basic feasible support via QR-tableau pivots.

    Numerical heuristic only. Relabel columns without ever moving a node:
    R11^{-1} R12 represents extra moment columns in an independent basis.
    Decrease an extra weight until it or a basis weight reaches zero.
    The latter event replaces a basis column and updates the tableau.
    A caller must refit against all exact target moments and validate the
    candidate; instability or deadline expiry is not a rank claim.
    """
    import time
    from scipy.linalg.blas import dger
    if np.any(w <= 0):
        return None
    rank = r.shape[0]
    if rank >= len(w) or rank == 0:
        return None
    basis = piv[:rank].copy()
    free = piv[rank:].copy()
    wb = np.asarray(w[basis],dtype=float)
    wf = np.asarray(w[free],dtype=float)
    try:
        table = np.asfortranarray(linalg.solve_triangular(
            r[:rank,:rank], r[:rank,rank:], check_finite=False))
        if not np.all(np.isfinite(table)):
            return None
        start = time.monotonic()
        for j in range(len(free)-1,-1,-1):
            if time.monotonic()-start > seconds:
                return None
            c = table[:,j].copy()
            mask = c < -1e-14
            ratio = np.full(rank,np.inf)
            ratio[mask] = -wb[mask]/c[mask]
            i = int(np.argmin(ratio))
            step = min(wf[j],max(0.,ratio[i]))
            wb += step*c
            wf[j] -= step
            if ratio[i] < step+1e-14 and wf[j] > 1e-14:
                if abs(c[i]) < 1e-12:
                    return None
                if j:
                    row = table[i,:j].copy()/c[i]
                    block = dger(-1.,c,row,a=np.asfortranarray(table[:,:j]),overwrite_a=1)
                    block[i,:] = row
                    table[:,:j] = block
                basis[i] = free[j]
                wb[i] = wf[j]
            if np.min(wb) < -1e-9 or not np.all(np.isfinite(wb)):
                return None
        return basis[wb > 1e-14]
    except (linalg.LinAlgError,ValueError,MemoryError,ArithmeticError):
        return None


def _weight_rank(meta):
    # First the actual number of lower nodes, then the squared weights for a
    # predictable tie-break (the same minimisation principle as the Atlas).
    return meta['points'], math.fsum(w*w for _, w in meta['weights'])


def compute(rule, budget=None, max_work=None, trials=4, trusted_interpolation=False):
    """Search proper lower subsets for degree exactly two below `rule.degree`.

    `budget` defaults to half of currently available RAM. `max_work` is an
    optional *retry* budget, not a mathematical limit. `trials` controls LP
    objectives and bounded attempts at further deletion; the result is the
    best found, not a certified cardinality minimum. A positive high-degree
    rule is used as a known feasible point for reduced-space LP constraints.
    Only the backfill of unchanged, proved source files may pass
    `trusted_interpolation=True`, reusing the measured reconstruction rank.
    """
    rule, x, W = _arrays(rule)
    d, N, domain = rule['degree'] - 2, len(x), rule['domain']
    if d < 1:
        return {"status": "not_applicable"}
    if domain=='interval' and rule.get('family')=='newton_cotes':
        from newton_cotes_embedding import compute as nc_compute
        try:
            if not np.allclose(x[:,0],np.linspace(-1.,1.,N),rtol=0.,atol=1e-14):
                raise ValueError('Newton-Cotes source is not on its canonical grid')
            return nc_compute(rule['degree'],N,rule['quality'])
        except (ValueError,ArithmeticError,MemoryError) as error:
            return _meta(d,"unavailable",reason=str(error))
    unchanged = _meta(d, "no_reduction", points=N, reason="no proper subset with the requested lower degree found numerically")
    if N == 1 or _cardinal_bound(domain, d, x):
        return _meta(d, "no_reduction", points=N, reason="cardinal polynomials span all fixed-node evaluations")
    if trusted_interpolation and _interpolation_full_rank(rule, d, N):
        return _meta(d, "no_reduction", points=N,
                     reason="stored square interpolation matrix of degree %d has numerical full column rank"
                     % rule["interpolation"]["degree"])
    try:
        available = memory_budget()
        if budget is None:
            budget = available
        elif available is not None:
            budget = min(budget, available)
        if budget is None:
            raise Unavailable("available RAM unknown; specify --memory-mib")
        # For a full-column-rank node set, evaluating only a smaller space
        # already proves numerical independence at degree d. This avoids
        # allocating a tall high-degree Vandermonde for the majority of
        # compact rules. Do not infer independence from row rank alone.
        cap = min(d, dimension_cap(domain, N) + 1)
        # Symmetry rank needs no full dense matrix: the exact reflection
        # character decomposition already used in interpolation is usable
        # for rank of the transpose as well. If it is deficient, keep the
        # original general algorithm (which can search asymmetric subsets).
        if N >= 256:
            reduction = preferred_reduction(domain, x)
            M = space_dimension(domain, cap)
            dense_cost = N*M*min(N,M)
            dense_mem = 8*(7*N*M+3*min(N,M)**2)
            axes = reduction[0][2]
            # For small dense problems, a two-character decomposition
            # can cost more than LAPACK directly. Try it when resources
            # demand it, when more symmetry is present, or at larger N.
            if axes and (len(axes) >= 4 or N >= 1024 or dense_mem > budget
                         or max_work is not None and dense_cost > max_work):
                for p in dict.fromkeys((cap, min(d, cap+1), d)):
                    try:
                        if _reduced_full_rank(domain,p,x,budget,max_work,reduction):
                            return _meta(d, "no_reduction", points=N,
                                         reason="numerically full column rank at degree %d in exact reflection character blocks" % p)
                    except Unavailable:
                        break
        a = _matrix(domain, cap, x, budget, max_work)
        r, piv, rank = _qr(a)
        if rank == N:
            return _meta(d, "no_reduction", points=N, reason="numerically full column rank at degree %d" % cap)
        if cap != d:
            del a, r, piv
            a = _matrix(domain, d, x, budget, max_work)
            r, piv, rank = _qr(a)
            if rank == N:
                return _meta(d, "no_reduction", points=N, reason="numerically full column rank at degree %d" % d)
        w = W / _atlas().VOL[domain]
        b = _targets(a, w)
        positive = rule.get('quality', '').startswith('P') or np.all(W > 0)
        best = None

        def consider(support):
            nonlocal best
            if best is not None and len(support) > best['points']:
                return
            candidate = _candidate(rule, a, b, x, support, positive)
            if candidate is not None and (best is None or _weight_rank(candidate) < _weight_rank(best)):
                best = candidate

        if d == 1:
            # Exact integral of a linear function is its value at the
            # centroid. Test the one-point lower bound directly: a generic
            # LP basic solution often misses this degenerate vertex. Then
            # identify two-point candidates on lines through the centre.
            atlas = _atlas()
            exponents, moments = atlas.monomials(domain, 1)
            center = np.array([moments[np.where(exponents[:, axis] == 1)[0][0]]
                               for axis in range(x.shape[1])]) / atlas.VOL[domain]
            dx = x - center
            lengths = np.linalg.norm(dx, axis=1)
            i = int(np.argmin(lengths))
            if lengths[i] <= 1e-10:
                consider([i])
                if best is not None:
                    return best
            valid = np.flatnonzero(lengths > 1e-14)
            if len(valid):
                directions = dx[valid] / lengths[valid, None]
                tree = spatial.cKDTree(directions)
                for sign in (-1,) if positive else (-1, 1):
                    for i, neighbors in enumerate(tree.query_ball_point(sign*directions, r=1e-10)):
                        for j in neighbors:
                            if i < j:
                                consider([valid[i], valid[j]])
                        if best is not None:
                            return best
        lower_bound = space_dimension(domain, d // 2)
        if not positive:
            consider(piv[:rank])
            if best is None or best['points'] > lower_bound:
                # Alternative pivot supports: diagonal column scaling
                # changes pivot priorities but not the row space or rank.
                rng = np.random.default_rng(20261230)
                for k in range(max(1, trials)-1):
                    _, selected, k_rank = _qr(a * np.exp(rng.uniform(-1, 1, N)))
                    consider(selected[:k_rank])
                    if best is not None and best['points'] == lower_bound:
                        break
        else:
            # Solve in the compressed independent equation space rather
            # than handing thousands of redundant nearly singular rows to
            # HiGHS. Preserve the existing upper moments in this LP, then
            # polish its support to the exact lower RHS with all equations.
            rs = np.maximum(np.max(np.abs(r), axis=1), np.finfo(float).tiny)
            eq = r / rs[:, None]
            rhs = eq @ w[piv]
            rng = np.random.default_rng(20261230)
            for k in range(max(1, trials)):
                # Prefer larger weights first (removing tiny ones), then
                # deterministic random linear objectives to explore other
                # vertices of the positive polytope.
                cost = -w[piv] / max(np.max(w), 1e-30) if k == 0 else rng.standard_normal(N)
                lp = optimize.linprog(cost, A_eq=eq, b_eq=rhs, bounds=(0, None), method='highs',
                                      options={'primal_feasibility_tolerance':1e-10,
                                               'dual_feasibility_tolerance':1e-10})
                if lp.success and lp.x is not None:
                    support = piv[lp.x > max(1e-14, float(lp.x.max()) * 1e-13)]
                    consider(support)
                    if best is not None and best["points"] == lower_bound:
                        break
            # LP may fail near a degenerate feasible face. Positive descent
            # along an explicit QR null vector is an independent fallback.
            if best is None:
                for j, support in enumerate(_nullspace_support(r, piv, w, rank)):
                    consider(support)
                    if j + 1 >= 2 * max(1, trials):
                        break
        # Attempt further point removal on every successful result. Try the
        # smallest lower weights first and restart after a successful drop.
        attempts = 0
        while best is not None and best['points'] > lower_bound and attempts < max(1, trials):
            old = best['points']
            order = sorted(best['weights'], key=lambda row: abs(row[1]))
            for i, _ in order:
                consider([j for j, _ in best['weights'] if j != i])
                attempts += 1
                if best['points'] < old or attempts >= max(1, trials):
                    break
            if best['points'] == old:
                break
        return best if best is not None else unchanged
    except (Unavailable, MemoryError, linalg.LinAlgError, ArithmeticError) as error:
        return _meta(d, "unavailable", reason=str(error))
