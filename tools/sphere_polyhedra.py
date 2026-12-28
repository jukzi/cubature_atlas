"""Orientation-invariant weighted symmetry test for polyhedral sphere rules.

The regular Atlas symmetry field uses the 48 signed coordinate permutations.
This module is independent: an orthogonal map with determinant -1 may have
arbitrary orientation. It deliberately does not alter the stored symmetry key.
"""

from itertools import product

import numpy as np


COORD_TOL = 1e-9
WEIGHT_REL_TOL = 1e-9


def has_improper_symmetry(nodes, weights):
    """Whether an orientation-reversing orthogonal map preserves the weighted set.

    A pair of nonparallel unit vectors and their images determine exactly one
    orientation-reversing isometry. Enumerate images with compatible weights and
    inner product, then require a bijection of the entire weighted set. This
    numerical classification is independent of the cubature moment proof.
    """
    x = np.asarray(nodes, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) != len(w) or not len(x):
        raise ValueError("expected nonempty sphere nodes and weights")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(w)):
        raise ValueError("nonfinite sphere data")
    radii = np.linalg.norm(x, axis=1)
    if np.max(abs(radii - 1)) > COORD_TOL:
        raise ValueError("nodes are not on the unit sphere")
    wt = WEIGHT_REL_TOL * max(float(np.max(abs(w))), np.finfo(float).tiny)
    # Retain exact original coordinates for all set comparisons; the normalized
    # copies are used only to construct orthonormal reference frames.
    unit = x / radii[:, None]
    order = np.argsort(w, kind="stable")
    sorted_weights = w[order]
    lo = np.searchsorted(sorted_weights, w - wt, side="left")
    hi = np.searchsorted(sorted_weights, w + wt, side="right")
    # Prefer the rarest weight to minimize candidate images.
    i = int(np.argmin(hi - lo))
    a = unit[i]
    dots = unit @ a
    j = int(np.argmin(abs(dots)))
    if np.linalg.norm(np.cross(a, unit[j])) < 1e-14:
        # All nodes lie on one diameter: a reflection fixing that diameter
        # preserves each point and its weight, irrespective of weights.
        return True

    def frame(v, u):
        h = u - np.dot(v, u) * v
        h /= np.linalg.norm(h)
        return np.column_stack((v, h, np.cross(v, h)))

    ref = frame(a, unit[j])
    normal = ref[:, 2]
    # Coplanar sets have the plane reflection fixing each node.
    if np.max(abs(unit @ normal)) < COORD_TOL / 4:
        return True

    # Spatial buckets avoid rounding-boundary failures of a single sorted key.
    # A true match within COORD_TOL is in the same or an adjacent bucket.
    offsets = tuple(product((-1, 0, 1), repeat=3))
    buckets = {}
    for q, p in enumerate(x):
        key = tuple(np.floor(p / COORD_TOL).astype(np.int64))
        buckets.setdefault(key, []).append(q)

    def matches(p, weight):
        key = np.floor(p / COORD_TOL).astype(np.int64)
        out = []
        for off in offsets:
            k = tuple(key + off)
            for q in buckets.get(k, ()):
                if abs(w[q] - weight) <= wt and np.linalg.norm(x[q] - p) <= COORD_TOL:
                    out.append(q)
        return out

    def bijection(graph):
        # Usually each list contains exactly one point (polyhedral vertices
        # are well separated). If ambiguous, find an actual perfect matching.
        owner = {}
        def assign(i, visited):
            for j in graph[i]:
                if j in visited:
                    continue
                visited.add(j)
                if j not in owner or assign(owner[j], visited):
                    owner[j] = i
                    return True
            return False
        return all(assign(k, set()) for k in sorted(range(len(graph)), key=lambda k: len(graph[k])))

    # Reject false candidates cheaply with a third point far from the span.
    k = int(np.argmax(abs(unit @ normal)))
    probe = [i, j, k]
    candidates_j = order[lo[j]:hi[j]]
    for i1 in order[lo[i]:hi[i]]:
        v = unit[i1]
        qdots = unit[candidates_j] @ v
        for j1 in candidates_j[abs(qdots - dots[j]) <= 4 * COORD_TOL]:
            if np.linalg.norm(np.cross(v, unit[j1])) < 1e-14:
                continue
            image = frame(v, unit[j1])
            image[:, 2] *= -1
            g = image @ ref.T
            if not all(matches(g @ x[q], w[q]) for q in probe):
                continue
            graph = [matches(p, weight) for p, weight in zip(x @ g.T, w)]
            if all(graph) and bijection(graph):
                return True
    return False
