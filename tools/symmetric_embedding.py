"""Numerical symmetry eligibility for both formulas of an embedded pair.

The usual embedding validator still checks degrees, moments, quality and
coordinates. This helper checks symmetry independently using the Atlas'
existing finite-group conventions, never caller- or file-supplied cache keys.
"""
import numpy as np

from atlas_symmetry import best_symmetric_rule
from rule_io import unpack_rule


def subrules(rule):
    """Return fresh upper/lower records including their independent weights."""
    if "weights" not in rule:
        rule = unpack_rule(rule)
    x = np.asarray(rule["nodes"], dtype=float)
    w = np.asarray(rule["weights"], dtype=float)
    n = rule["points"]
    info = rule.get("embedding")
    if not isinstance(info, dict) or info.get("status") != "found":
        raise ValueError("symmetric embedding needs a found lower rule")
    k = info.get("points")
    if type(n) is not int or type(k) is not int or not 0 < k < n:
        raise ValueError("lower rule must have strictly fewer nodes")
    if x.ndim != 2 or x.shape[0] != n or w.shape != (n,):
        raise ValueError("invalid upper node/weight arrays")
    if len(np.unique(x, axis=0)) != n:
        raise ValueError("duplicate upper node")
    pairs = info.get("weights", [])
    extra = info.get("extra_nodes", [])
    if not isinstance(pairs, list) or not isinstance(extra, list) or not pairs or len(pairs) + len(extra) != k:
        raise ValueError("invalid shared/extra node count")
    ids = []
    lw = []
    for row in pairs:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ValueError("invalid embedded index/weight pair")
        i, v = row
        if type(i) is not int or not 0 <= i < n or (ids and i <= ids[-1]):
            raise ValueError("invalid shared node index")
        ids.append(i)
        lw.append(float(v))
    y = x[ids]
    v = np.asarray(lw, dtype=float)
    if extra:
        e = np.asarray(extra, dtype=float)
        if e.shape != (len(extra), x.shape[1] + 1):
            raise ValueError("invalid extra node size")
        if len(np.unique(np.vstack((x, e[:, :-1])), axis=0)) != n + len(extra):
            raise ValueError("extra node overlaps upper or another extra node")
        y = np.vstack((y, e[:, :-1]))
        v = np.r_[v, e[:, -1]]
    if not all(np.isfinite(a).all() for a in (x, w, y, v)):
        raise ValueError("nonfinite embedded pair")
    if min(w.min(), v.min()) <= 0:
        raise ValueError("symmetric embedded PI family requires positive weights")
    upper = dict(domain=rule["domain"], nodes=x.tolist(), weights=w.tolist())
    lower = dict(domain=rule["domain"], nodes=y.tolist(), weights=v.tolist())
    return upper, lower


def symmetric_embedding_errors(rule):
    """Return messages for symmetry/structural errors, not moment proofs."""
    try:
        upper, lower = subrules(rule)
        errors = []
        if not best_symmetric_rule(upper):
            errors.append("symmetric embedded upper rule requires full Atlas symmetry")
        if not best_symmetric_rule(lower):
            errors.append("symmetric embedded lower rule requires full Atlas symmetry")
        return errors
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        return [f"invalid symmetric embedded pair: {error}"]


def is_symmetric_embedded(rule):
    return not symmetric_embedding_errors(rule)
