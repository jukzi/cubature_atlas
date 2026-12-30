"""Search for minimal-node negative-weight cubature rules (NI and NO).

Searches for cubature rules with unconstrained real weights (requiring at least
one strictly negative weight) on the triangle, square, tetrahedron, and cube,
either with all nodes in the closed domain (quality NI) or with at least one
node outside the domain (quality NO).

Usage:
    OPENBLAS_NUM_THREADS=1 python code/neg_weight_search.py \
        --domain tetra --degree 3 --points 5 --quality NI --symmetry full \
        --seed 0 --out results

Algorithm:
    1. Build the orthonormal polynomial basis and symmetry-reduced Reynolds
       projection from code/cubature_generic.py.
    2. Reject counts below the positive moment rank plus one negative node.
       Enumerate orbit-count partitions, preferring enough unknowns for the
       invariant moment equations and trying near-deficit small layouts.
    3. For each seeded start, run unconstrained variable-projection
       Levenberg-Marquardt (solving linearly for real weights at every step),
       followed by joint Levenberg-Marquardt on coordinates and real weights
       with domain-containment (NI) or bounding-leash (NO) penalties.
       Some NO starts deliberately seed an exterior orbit and signed masses
       directly into the joint optimization.
    4. Polish converged candidates with pure unweighted minimum-norm
       Gauss-Newton steps on the exact moment equations, verify the full
       monomial residual and quality strictly, and write every accepted rule
       to --out with its seed and replay command.
"""
import argparse
import math
import os
import shlex
import sys
import time
from pathlib import Path

# Keep BLAS/OpenMP single-threaded before importing NumPy (see docs/DEVELOPMENT.md).
for _blas_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_blas_var] = "1"

import numpy as np
from atlas_kernels import compiled
from scipy.linalg import lstsq
from scipy.linalg import qr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOOLS = ROOT / "tools"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import atlas_symmetry as asym
import build_atlas
import cubature_generic as cg
from rule_io import dumps_rule

DOMAIN_SPECS = {
    "triangle": ("simplex", 2, "T2", 0.5),
    "square": ("cube", 2, "C2", 4.0),
    "tetra": ("simplex", 3, "T3", 1.0 / 6.0),
    "cube": ("cube", 3, "C3", 8.0),
}

FAMILY_BY_QUALITY = {
    "NI": ("minimal_pointcount_for_degree_n_NI", "MPCNI"),
    "NO": ("minimal_pointcount_for_degree_n_NO", "MPCNO"),
}

DEFAULT_SYMMETRIES = {
    "triangle": ("full", "chiral", "mirror", "none"),
    "square": ("full", "demi", "chiral", "central", "mirror", "none"),
    "tetra": ("full", "chiral", "c3", "central", "mirror", "none"),
    "cube": ("full", "demi", "chiral", "central", "mirror", "none"),
}

# Canonical prototype points used with compute_orbit_subspace to discover all
# orbit types (size, origin, fixed-subspace basis) for each domain and group.
PROTOTYPE_POINTS = {
    ("triangle", "full"): (
        (1.0 / 3.0, 1.0 / 3.0),
        (0.2, 0.2),
        (0.13, 0.29),
    ),
    ("triangle", "chiral"): (
        (1.0 / 3.0, 1.0 / 3.0),
        (0.13, 0.29),
    ),
    ("triangle", "mirror"): (
        (0.2, 0.2),
        (0.13, 0.29),
    ),
    ("triangle", "central"): (
        (0.4, 0.3),
        (0.13, 0.29),
    ),
    ("triangle", "none"): (
        (0.13, 0.29),
    ),
    ("square", "full"): (
        (0.0, 0.0),
        (0.4, 0.0),
        (0.4, 0.4),
        (0.23, 0.57),
    ),
    ("square", "demi"): (
        (0.0, 0.0),
        (0.4, 0.4),
        (0.4, -0.4),
        (0.23, 0.57),
    ),
    ("square", "chiral"): (
        (0.0, 0.0),
        (0.23, 0.57),
    ),
    ("square", "central"): (
        (0.0, 0.0),
        (0.23, 0.57),
    ),
    ("square", "mirror"): (
        (0.4, 0.4),
        (0.23, 0.57),
    ),
    ("square", "none"): (
        (0.23, 0.57),
    ),
    ("tetra", "full"): (
        (0.25, 0.25, 0.25),
        (0.15, 0.15, 0.15),
        (0.15, 0.15, 0.35),
        (0.13, 0.13, 0.31),
        (0.11, 0.19, 0.29),
    ),
    ("tetra", "chiral"): (
        (0.25, 0.25, 0.25),
        (0.15, 0.15, 0.15),
        (0.15, 0.15, 0.35),
        (0.11, 0.19, 0.29),
    ),
    # Three cyclically permuted barycentric coordinates, fourth fixed.
    ("tetra", "c3"): (
        (0.2, 0.2, 0.2),
        (0.11, 0.19, 0.29),
    ),
    ("tetra", "central"): (
        (0.15, 0.15, 0.35),
        (0.11, 0.19, 0.29),
    ),
    ("tetra", "mirror"): (
        (0.15, 0.15, 0.31),
        (0.11, 0.19, 0.29),
    ),
    ("tetra", "none"): (
        (0.11, 0.19, 0.29),
    ),
    ("cube", "full"): (
        (0.0, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.0),
        (0.3, 0.3, 0.7),
        (0.3, 0.7, 0.0),
        (0.17, 0.37, 0.71),
    ),
    ("cube", "demi"): (
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (-0.5, -0.5, -0.5),
        (0.5, 0.0, 0.0),
        (0.3, 0.3, 0.7),
        (0.17, 0.37, 0.71),
    ),
    ("cube", "chiral"): (
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (0.17, 0.37, 0.71),
    ),
    ("cube", "central"): (
        (0.0, 0.0, 0.0),
        (0.17, 0.37, 0.71),
    ),
    ("cube", "mirror"): (
        (0.3, 0.3, 0.7),
        (0.17, 0.37, 0.71),
    ),
    ("cube", "none"): (
        (0.17, 0.37, 0.71),
    ),
}

MONOMIAL_TOL = 1e-13
MERGE_TOL = 1e-6


def build_basis_and_group(domain, degree, symmetry_name):
    """Build symmetry group transforms and invariant basis for (domain, degree, symmetry)."""
    if domain not in DOMAIN_SPECS:
        raise ValueError(f"Unsupported domain: {domain}")
    kind, dim, _, _ = DOMAIN_SPECS[domain]
    if kind == "simplex":
        base_basis = cg.SimplexBasis(dim, degree)
    else:
        base_basis = cg.CubeBasis(dim, degree)
    if domain == "tetra" and symmetry_name == "c3":
        # The tetrahedral A4 chiral group is not C3. Rotate three vertices
        # around the axis through the fourth vertex and opposite face centre.
        G = [cg.AffineTransform(np.roll(np.eye(3), i, axis=0), np.zeros(3)) for i in range(3)]
        return G, cg.SymmetricBasis(base_basis, symmetry_name, G)
    if symmetry_name == "c3":
        raise ValueError("C3 mode here is specific to the tetrahedron")
    prepared = cg.prepare_symmetry(base_basis, symmetry_name)
    if prepared is None:
        raise ValueError(
            f"Symmetry '{symmetry_name}' is not supported for domain '{domain}'"
        )
    return prepared


def orbit_catalog(domain, symmetry_name, group_transforms):
    """Return list of (size, origin, basis, dof) orbit types for (domain, symmetry)."""
    key = (domain, symmetry_name)
    if key not in PROTOTYPE_POINTS:
        raise ValueError(f"No orbit prototypes defined for {key}")
    catalog = []
    for proto in PROTOTYPE_POINTS[key]:
        point = np.asarray(proto, dtype=float)
        size, origin, basis, _ = cg.compute_orbit_subspace(
            point, group_transforms, tol=1e-7
        )
        dof = int(basis.shape[1])
        catalog.append((int(size), origin, basis, dof))
    return catalog


def enumerate_orbit_structures(catalog, target_points, min_unknowns, max_structures=128):
    """Enumerate orbit-count tuples summing to target_points with unknowns >= min_unknowns."""
    num_types = len(catalog)
    sizes = [item[0] for item in catalog]
    dofs = [item[3] for item in catalog]
    max_counts = [
        1 if dofs[idx] == 0 else target_points // sizes[idx]
        for idx in range(num_types)
    ]
    # Suffix bounds on maximum unknowns per point to prune infeasible branches.
    max_ratio = [0.0] * (num_types + 1)
    for idx in range(num_types - 1, -1, -1):
        ratio = float(dofs[idx] + 1) / float(sizes[idx])
        max_ratio[idx] = max(ratio, max_ratio[idx + 1])

    results = []
    current = [0] * num_types

    def backtrack(idx, rem_points, cur_unknowns):
        if rem_points == 0:
            if cur_unknowns >= min_unknowns:
                results.append(tuple(current))
            return
        if idx == num_types:
            return
        optimistic = cur_unknowns + math.ceil(rem_points * max_ratio[idx] + 1e-12)
        if optimistic < min_unknowns:
            return
        size = sizes[idx]
        unk = dofs[idx] + 1
        limit = min(max_counts[idx], rem_points // size)
        for count in range(limit + 1):
            current[idx] = count
            backtrack(idx + 1, rem_points - count * size, cur_unknowns + count * unk)
        current[idx] = 0

    backtrack(0, target_points, 0)

    # Prefer structures with a small positive unknown surplus and high total spatial DOF.
    def sort_key(counts):
        total_unk = sum(counts[i] * (dofs[i] + 1) for i in range(num_types))
        total_orbits = sum(counts)
        high_dof = sum(counts[i] * dofs[i] for i in range(num_types))
        has_centre = 1 if (dofs[0] == 0 and counts[0] == 1) else 0
        return (total_unk - min_unknowns, -has_centre, -high_dof, total_orbits, counts)

    results.sort(key=sort_key)
    if max_structures > 0 and len(results) > max_structures:
        return results[:max_structures]
    return results


def signed_point_lower_bound(domain, degree):
    """Rank/inertia bound: >= dim(P_floor(degree/2)) positive nodes plus one negative."""
    dim = DOMAIN_SPECS[domain][1]
    return math.comb(dim + degree // 2, dim) + 1


def exterior_ray_point(domain, point, margin):
    """Extend a noncentral ray to a point with prescribed negative face margin.

    All affine orbit subspaces contain the domain centre, so this preserves
    orbit membership without a random chance of crossing the boundary.
    """
    kind, dim, _, _ = DOMAIN_SPECS[domain]
    center = np.zeros(dim) if kind == "cube" else np.full(dim, 1.0 / (dim + 1))
    direction = np.asarray(point) - center
    if kind == "cube":
        face_slope = np.max(np.abs(direction))
        radius = 1.0
    else:
        face_slope = max(-np.min(direction), np.sum(direction))
        radius = 1.0 / (dim + 1)
    if face_slope <= 1e-12:
        return None
    return center + direction * ((radius + margin) / face_slope)


def sign_start_indices(orbits, max_negative_nodes):
    """Eligible single negative orbits by the exact positive-node rank bound.

    This is only start selection: the subsequent unrestricted solver may
    freely change signs and is accepted only by the independent rule checker.
    """
    return [i for i, orbit in enumerate(orbits) if max_negative_nodes is None or orbit.size <= max_negative_nodes]


def mixed_negative_start(orbits, rng, max_negative_nodes):
    """Start NI with one eligible strictly negative mass, all nodes unchanged."""
    eligible = sign_start_indices(orbits, max_negative_nodes)
    if len(orbits) < 2 or not eligible:
        return None
    fixed = [i for i in eligible if orbits[i].spatial_dof == 0]
    negative = int(rng.choice(fixed or eligible)) if rng.random() < .75 else int(rng.choice(eligible))
    sizes = np.asarray([o.size for o in orbits], dtype=float)
    weights = np.full(len(orbits), 1.2/(sizes.sum()-sizes[negative]))
    weights[negative] = -.2/sizes[negative]
    return pack_unconstrained(orbits, weights)


def mixed_exterior_start(domain, orbits, rng, bound, max_negative_nodes=None):
    """Exterior/sign-mixed joint start; coordinates and weights are independent.

    At least one representative is genuinely exterior; the negative orbit
    can be a different orbit. Keep one negative mass and normalize the rest
    to total mass one. No quality constraint is relaxed during acceptance.
    """
    if len(orbits) < 2 or bound <= 0:
        return None
    eligible = sign_start_indices(orbits, max_negative_nodes)
    if not eligible:
        return None
    movable = [i for i, o in enumerate(orbits) if o.spatial_dof > 0]
    for i in rng.permutation(movable):
        o = orbits[i]
        point = o.subspace_origin + o.subspace_basis @ o.subspace_coords
        exterior = exterior_ray_point(domain, point, min(0.25, 0.5 * bound))
        if exterior is None:
            continue
        o.subspace_coords = o.subspace_basis.T @ (exterior - o.subspace_origin)
        # A negative centroid is natural for many centrally symmetric
        # rules. Otherwise vary the negative orbit independently, favoring
        # a different orbit from the exterior one.
        fixed = [j for j in eligible if orbits[j].spatial_dof == 0]
        other = [j for j in eligible if j != i]
        if rng.random() < .75:
            negative = int(rng.choice(fixed or other or eligible))
        elif max_negative_nodes is None:
            negative = int(rng.integers(len(orbits)))  # historical replay stream
        else:
            negative = int(rng.choice(eligible))
        sizes = np.asarray([o.size for o in orbits], dtype=float)
        weights = np.full(len(orbits), 1.2 / (sizes.sum() - sizes[negative]))
        weights[negative] = -0.2 / sizes[negative]
        return pack_unconstrained(orbits, weights)
    return None


def sample_random_point(domain, rng, exterior_scale=0.0):
    """Draw a random point inside the domain (or slightly outside if exterior_scale > 0)."""
    kind, dim, _, _ = DOMAIN_SPECS[domain]
    if kind == "cube":
        radius = 0.92 + exterior_scale
        return rng.uniform(-radius, radius, size=dim)
    # Simplex: Dirichlet sampling in barycentric coordinates.
    alpha = np.full(dim + 1, 1.3, dtype=float)
    bary = rng.dirichlet(alpha)
    point = bary[1:].copy()
    if exterior_scale > 0.0:
        center = np.full(dim, 1.0 / float(dim + 1), dtype=float)
        point = center + (1.0 + exterior_scale) * (point - center)
    return point


def build_initial_orbits(domain, catalog, counts, rng, allow_outside=False):
    """Instantiate SymmetryOrbit objects with seeded random coordinates on their subspaces."""
    orbits = []
    ext_scale = 0.25 if allow_outside else 0.0
    for (size, origin, basis, dof), count in zip(catalog, counts):
        for _ in range(count):
            if dof == 0:
                coords = np.zeros(0, dtype=float)
            else:
                # Project a random domain point onto the orbit's fixed subspace.
                chosen = None
                for _attempt in range(16):
                    raw = sample_random_point(domain, rng, exterior_scale=ext_scale)
                    candidate_coords = basis.T @ (raw - origin)
                    proj = origin + basis @ candidate_coords
                    marg = point_margin(domain, proj)
                    if allow_outside or marg >= 0.02:
                        chosen = candidate_coords
                        break
                if chosen is None:
                    raw = sample_random_point(domain, rng, exterior_scale=0.0)
                    chosen = basis.T @ (raw - origin)
                coords = chosen
            orbits.append(
                cg.SymmetryOrbit(
                    size=size,
                    subspace_origin=origin.copy(),
                    subspace_basis=basis.copy(),
                    subspace_coords=coords.copy(),
                    weight_sqrt=1.0,
                )
            )
    return orbits


def point_margin(domain, point):
    """Signed distance of one point to the domain boundary (negative = outside)."""
    kind, _, _, _ = DOMAIN_SPECS[domain]
    if kind == "cube":
        return float(np.min(1.0 - np.abs(point)))
    return float(min(float(np.min(point)), 1.0 - float(np.sum(point))))


def decode_unconstrained(orbits, param_vector):
    """Decode flat vector [spatial_coords..., weights...] into (reps, weights, sizes)."""
    layout = cg.orbit_layout(orbits)
    reps = layout.origins.copy()
    for _, indices, bases, columns in layout.groups:
        coords = param_vector[columns]
        shift = np.matmul(bases, coords[:, :, None])[:, :, 0]
        reps[indices] += shift
    weights = param_vector[layout.weight_columns].astype(float)
    return reps, weights, layout.sizes.copy()


def pack_unconstrained(orbits, weights):
    """Pack orbit spatial coordinates and unconstrained real weights into one flat vector."""
    parts = []
    for orbit, weight in zip(orbits, weights):
        if orbit.spatial_dof > 0:
            parts.append(np.asarray(orbit.subspace_coords, dtype=float))
        parts.append(np.array([float(weight)], dtype=float))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=float)


def boundary_violation_and_grad(domain, reps, margin_floor):
    """Return smooth exterior violation vector and its Jacobian wrt representatives.

    Penalizes any face coordinate violating margin >= margin_floor.
    """
    num_orbits, dim = reps.shape
    kind, _, _, _ = DOMAIN_SPECS[domain]
    if kind == "cube":
        # Faces: x_j <= 1 - margin_floor and -x_j <= 1 - margin_floor.
        limit = 1.0 - margin_floor
        pos_viol = np.maximum(0.0, reps - limit)
        neg_viol = np.maximum(0.0, -reps - limit)
        viol = np.concatenate((pos_viol.ravel(), neg_viol.ravel()))
        grad = np.zeros((viol.size, num_orbits, dim), dtype=float)
        idx = 0
        for i in range(num_orbits):
            for c in range(dim):
                if reps[i, c] > limit:
                    grad[idx, i, c] = 1.0
                idx += 1
        for i in range(num_orbits):
            for c in range(dim):
                if -reps[i, c] > limit:
                    grad[idx, i, c] = -1.0
                idx += 1
        return viol, grad

    # Simplex faces: x_c >= margin_floor and 1 - sum(x) >= margin_floor.
    rows = []
    grads = []
    for i in range(num_orbits):
        for c in range(dim):
            gap = margin_floor - reps[i, c]
            if gap > 0.0:
                rows.append(gap)
                g = np.zeros((num_orbits, dim), dtype=float)
                g[i, c] = -1.0
                grads.append(g)
        last = 1.0 - float(np.sum(reps[i]))
        gap_last = margin_floor - last
        if gap_last > 0.0:
            rows.append(gap_last)
            g = np.zeros((num_orbits, dim), dtype=float)
            g[i, :] = 1.0
            grads.append(g)
    if not rows:
        return np.zeros(0, dtype=float), np.zeros((0, num_orbits, dim), dtype=float)
    return np.asarray(rows, dtype=float), np.asarray(grads, dtype=float)


def boundary_penalty_jacobian(orbits, grad_reps, include_weights):
    """Project representative boundary gradients onto the orbit parameter vector."""
    num_rows = grad_reps.shape[0]
    layout = cg.orbit_layout(orbits)
    num_cols = layout.num_unknowns if include_weights else len(layout.spatial_columns)
    jac = np.zeros((num_rows, num_cols), dtype=float)
    if num_rows == 0:
        return jac
    for _, indices, bases, columns in layout.groups:
        if not include_weights:
            columns = columns - np.searchsorted(layout.weight_columns, columns)
        for pos, orbit_idx in enumerate(indices):
            jac[:, columns[pos]] = grad_reps[:, orbit_idx, :] @ bases[pos]
    return jac


def _packed_boundary_layout(layout, include_weights):
    """Pack the small fixed-subspace bases once, not at every residual call."""
    num_orbits, dim = layout.origins.shape
    bases = np.zeros((num_orbits, dim, dim))
    columns = np.full((num_orbits, dim), -1, dtype=np.intp)
    for dof, indices, group_bases, group_columns in layout.groups:
        bases[indices, :, :dof] = group_bases
        if not include_weights:
            group_columns = group_columns - np.searchsorted(layout.weight_columns, group_columns)
        columns[indices, :dof] = group_columns
    num_cols = layout.num_unknowns if include_weights else len(layout.spatial_columns)
    return bases, columns, num_cols


def _boundary_system_kernel(reps, margin_floor, cube, bases, columns, num_cols):
    """Directly assemble penalty residuals/Jacobian in orbit coordinates.

    The previous code allocated one mostly-zero representative-gradient
    tensor and projected it with a Python loop over orbits at every LM step.
    Each boundary face acts on only one orbit, so write its columns in place.
    Preserve the cube's zero rows and the simplex's active-only row order.
    """
    num_orbits, dim = reps.shape
    if cube:
        num_rows = 2 * num_orbits * dim
    else:
        num_rows = 0
        for i in range(num_orbits):
            total = 0.0
            for c in range(dim):
                total += reps[i, c]
                if margin_floor - reps[i, c] > 0.0:
                    num_rows += 1
            if margin_floor - (1.0 - total) > 0.0:
                num_rows += 1
    viol = np.zeros(num_rows)
    jac = np.zeros((num_rows, num_cols))
    if cube:
        limit = 1.0 - margin_floor
        half = num_orbits * dim
        for i in range(num_orbits):
            for c in range(dim):
                row = i * dim + c
                positive = reps[i, c] - limit
                negative = -reps[i, c] - limit
                if positive > 0.0:
                    viol[row] = positive
                    for j in range(dim):
                        col = columns[i, j]
                        if col >= 0:
                            jac[row, col] = bases[i, c, j]
                if negative > 0.0:
                    viol[half + row] = negative
                    for j in range(dim):
                        col = columns[i, j]
                        if col >= 0:
                            jac[half + row, col] = -bases[i, c, j]
    else:
        row = 0
        for i in range(num_orbits):
            total = 0.0
            for c in range(dim):
                total += reps[i, c]
                gap = margin_floor - reps[i, c]
                if gap > 0.0:
                    viol[row] = gap
                    for j in range(dim):
                        col = columns[i, j]
                        if col >= 0:
                            jac[row, col] = -bases[i, c, j]
                    row += 1
            gap = margin_floor - (1.0 - total)
            if gap > 0.0:
                viol[row] = gap
                for j in range(dim):
                    col = columns[i, j]
                    if col >= 0:
                        value = 0.0
                        for c in range(dim):
                            value += bases[i, c, j]
                        jac[row, col] = value
                row += 1
    return viol, jac


_boundary_fast = compiled(_boundary_system_kernel)


def _boundary_system(domain, reps, margin_floor, orbits, include_weights, packed):
    if _boundary_fast is not None:
        return _boundary_fast(reps, margin_floor, DOMAIN_SPECS[domain][0] == "cube", *packed)
    viol, grads = boundary_violation_and_grad(domain, reps, margin_floor)
    return viol, boundary_penalty_jacobian(orbits, grads, include_weights)


def solve_varpro_stage(
    domain,
    sym_basis,
    orbits,
    theta0,
    margin_floor,
    penalty_weight,
    max_iter=50,
    weight_cap=4.0,
    deadline=math.inf,
):
    """Stage 1: unconstrained variable-projection LM over spatial coordinates."""
    layout = cg.orbit_layout(orbits)
    spatial_cols = layout.spatial_columns
    packed = _packed_boundary_layout(layout, include_weights=False) if penalty_weight > 0.0 else None
    if len(spatial_cols) == 0:
        reps = layout.origins.copy()
        vals = sym_basis.evaluate_values(reps)
        mat = vals * layout.sizes[None, :]
        w, _, _, _ = lstsq(mat, sym_basis.exact_moments)
        return theta0.copy(), w

    theta = theta0.copy()
    lam = 1e-2

    def eval_state(th):
        full = np.zeros(layout.num_unknowns, dtype=float)
        full[spatial_cols] = th
        reps, _, sizes = decode_unconstrained(orbits, full)
        vals, grads = sym_basis.evaluate_values_and_gradients(reps, copy=False)
        mat = vals * sizes[None, :]
        # Mild Tikhonov fallback if columns become nearly dependent.
        u_mat, s_vals, vt_mat = np.linalg.svd(mat, full_matrices=False)
        if s_vals.size == 0 or s_vals[0] == 0.0:
            w_sol = np.zeros(len(orbits), dtype=float)
        else:
            cutoff = max(1e-12 * s_vals[0], 1e-14)
            # np.where evaluates both branches, including reciprocals of zero.
            inv_s = np.zeros_like(s_vals)
            np.divide(1.0, s_vals, out=inv_s, where=s_vals > cutoff)
            w_sol = vt_mat.T @ (inv_s * (u_mat.T @ sym_basis.exact_moments))
        # Clamp extreme initial weights to keep VarPro well-conditioned.
        max_abs = float(np.max(np.abs(w_sol))) if w_sol.size else 0.0
        if max_abs > weight_cap:
            w_sol = w_sol * (weight_cap / max_abs)
        res_mom = mat @ w_sol - sym_basis.exact_moments
        jac_spatial = cg.assemble_orbit_jacobian(
            orbits, vals, grads, sizes * w_sol, None
        )
        # Kaufman projection removes the component in the column space of mat.
        if s_vals.size > 0 and s_vals[0] > 0.0:
            rank = int(np.sum(s_vals > max(1e-12 * s_vals[0], 1e-14)))
            if rank > 0:
                q_basis = u_mat[:, :rank]
                jac_vp = jac_spatial - q_basis @ (q_basis.T @ jac_spatial)
            else:
                jac_vp = jac_spatial
        else:
            jac_vp = jac_spatial
        if penalty_weight > 0.0:
            viol, jac_pen = _boundary_system(domain, reps, margin_floor, orbits, False, packed)
        else:
            viol = np.zeros(0)
        if viol.size > 0:
            res_all = np.concatenate((res_mom, penalty_weight * viol))
            jac_all = np.vstack((jac_vp, penalty_weight * jac_pen))
        else:
            res_all = res_mom
            jac_all = jac_vp
        cost = 0.5 * float(np.dot(res_all, res_all))
        return cost, float(np.linalg.norm(res_mom)), w_sol, res_all, jac_all

    cost, mom_norm, best_w, res_all, jac_all = eval_state(theta)
    for _ in range(max_iter):
        if time.monotonic() >= deadline or (mom_norm < 1e-11 and cost < 1e-22):
            break
        jtj = jac_all.T @ jac_all
        jtr = jac_all.T @ res_all
        diag = np.maximum(np.diag(jtj), 1e-8)
        accepted = False
        for _try in range(8):
            if time.monotonic() >= deadline:
                break
            lhs = jtj + lam * np.diag(diag)
            try:
                step = np.linalg.solve(lhs, -jtr)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            if float(np.linalg.norm(step)) > 0.5:
                step = step * (0.5 / float(np.linalg.norm(step)))
            cand_theta = theta + step
            c_cost, c_mom, c_w, c_res, c_jac = eval_state(cand_theta)
            if c_cost < cost:
                theta = cand_theta
                cost = c_cost
                mom_norm = c_mom
                best_w = c_w
                res_all = c_res
                jac_all = c_jac
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                break
            lam = min(lam * 4.0, 1e8)
        if not accepted:
            break
    return theta, best_w


def solve_joint_lm(
    domain,
    sym_basis,
    orbits,
    param0,
    margin_floor,
    penalty_weight,
    weight_leash=3.0,
    max_iter=200,
    deadline=math.inf,
):
    """Stage 2: joint Marquardt-scaled LM over coordinates and unconstrained real weights."""
    layout = cg.orbit_layout(orbits)
    packed = _packed_boundary_layout(layout, include_weights=True) if penalty_weight > 0.0 else None
    param = param0.copy()
    lam = 1e-3

    def eval_state(vec):
        reps, weights, sizes = decode_unconstrained(orbits, vec)
        vals, grads = sym_basis.evaluate_values_and_gradients(reps, copy=False)
        res_mom = vals @ (sizes * weights) - sym_basis.exact_moments
        jac_mom = cg.assemble_orbit_jacobian(
            orbits, vals, grads, sizes * weights, sizes
        )
        res_parts = [res_mom]
        jac_parts = [jac_mom]
        if penalty_weight > 0.0:
            viol, jac_pen = _boundary_system(domain, reps, margin_floor, orbits, True, packed)
            if viol.size > 0:
                res_parts.append(penalty_weight * viol)
                jac_parts.append(penalty_weight * jac_pen)
        # Soft leash on total orbit weight magnitude to prevent ill-conditioned cancellation.
        if weight_leash > 0.0:
            excess = np.maximum(0.0, np.abs(sizes * weights) - weight_leash)
            active = np.flatnonzero(excess > 0.0)
            if active.size > 0:
                w_scale = 0.25
                res_w = w_scale * excess[active]
                jac_w = np.zeros((active.size, layout.num_unknowns), dtype=float)
                signs = np.where(weights[active] >= 0.0, 1.0, -1.0)
                jac_w[np.arange(active.size), layout.weight_columns[active]] = w_scale * signs * sizes[active]
                res_parts.append(res_w)
                jac_parts.append(jac_w)
        res_all = np.concatenate(res_parts)
        jac_all = np.vstack(jac_parts)
        cost = 0.5 * float(np.dot(res_all, res_all))
        return cost, float(np.linalg.norm(res_mom)), res_all, jac_all

    cost, mom_norm, res_all, jac_all = eval_state(param)
    prev_cost = cost
    stall = 0
    for _ in range(max_iter):
        if time.monotonic() >= deadline or (mom_norm < 1e-14 and cost < 1e-27):
            break
        jtj = jac_all.T @ jac_all
        jtr = jac_all.T @ res_all
        diag = np.maximum(np.diag(jtj), 1e-10)
        accepted = False
        for _try in range(10):
            if time.monotonic() >= deadline:
                break
            lhs = jtj + lam * np.diag(diag)
            try:
                step = np.linalg.solve(lhs, -jtr)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            step_norm = float(np.linalg.norm(step))
            if step_norm > 0.6:
                step = step * (0.6 / step_norm)
            cand = param + step
            c_cost, c_mom, c_res, c_jac = eval_state(cand)
            if c_cost < cost:
                param = cand
                cost = c_cost
                mom_norm = c_mom
                res_all = c_res
                jac_all = c_jac
                lam = max(lam * 0.3, 1e-14)
                accepted = True
                break
            lam = min(lam * 5.0, 1e10)
        if not accepted:
            break
        if prev_cost > 0.0 and (prev_cost - cost) / prev_cost < 1e-9 and mom_norm > 1e-9:
            stall += 1
            if stall >= 25:
                break
        else:
            stall = 0
        prev_cost = cost
    return param, mom_norm


def polish_moment_equations(sym_basis, orbits, param0, max_iter=25, deadline=math.inf):
    """Stage 3: pure unweighted minimum-norm Gauss-Newton polishing on exact moments."""
    param = param0.copy()
    best_param = param.copy()
    reps, weights, sizes = decode_unconstrained(orbits, param)
    best_norm = float(
        np.linalg.norm(
            sym_basis.evaluate_values(reps) @ (sizes * weights) - sym_basis.exact_moments
        )
    )
    for _ in range(max_iter):
        if time.monotonic() >= deadline or best_norm < 1e-15:
            break
        reps, weights, sizes = decode_unconstrained(orbits, param)
        vals, grads = sym_basis.evaluate_values_and_gradients(reps, copy=False)
        res_mom = vals @ (sizes * weights) - sym_basis.exact_moments
        jac_mom = cg.assemble_orbit_jacobian(
            orbits, vals, grads, sizes * weights, sizes
        )
        # Minimum-norm least-squares step via SVD.
        step, _, _, _ = lstsq(jac_mom, -res_mom, cond=1e-14)
        step_norm = float(np.linalg.norm(step))
        if not np.all(np.isfinite(step)) or step_norm == 0.0:
            break
        improved = False
        alpha = 1.0
        for _ls in range(8):
            if time.monotonic() >= deadline:
                break
            cand = param + alpha * step
            c_reps, c_weights, c_sizes = decode_unconstrained(orbits, cand)
            c_res = (
                sym_basis.evaluate_values(c_reps) @ (c_sizes * c_weights)
                - sym_basis.exact_moments
            )
            c_norm = float(np.linalg.norm(c_res))
            if c_norm < best_norm:
                param = cand
                best_param = cand.copy()
                best_norm = c_norm
                improved = True
                break
            alpha *= 0.5
        if not improved:
            break
    return best_param, best_norm


def expand_unconstrained_orbits(orbits, param_vector, group_transforms, volume):
    """Expand orbits with unconstrained real weights to full (nodes, weights) on reference domain."""
    reps, prob_weights, sizes = decode_unconstrained(orbits, param_vector)
    all_nodes = []
    all_weights = []
    for rep, prob_w, expected_size in zip(reps, prob_weights, sizes):
        images = cg._distinct_images(cg._group_images(rep, group_transforms), tol=1e-7)
        if len(images) != int(expected_size):
            return None, None
        weight_val = float(prob_w) * volume
        for img in images:
            all_nodes.append(img)
            all_weights.append(weight_val)
    return np.asarray(all_nodes, dtype=float), np.asarray(all_weights, dtype=float)


def _min_distance_kernel(nodes):
    """Pairwise node distance without a quadratic distance tensor."""
    best = math.inf
    for i in range(len(nodes)):
        for j in range(i):
            squared = 0.0
            for c in range(nodes.shape[1]):
                delta = nodes[i, c] - nodes[j, c]
                squared += delta * delta
            if squared < best:
                best = squared
    return math.sqrt(best)


_distance_fast = compiled(_min_distance_kernel)


def min_pairwise_distance(nodes):
    """Minimum Euclidean distance between distinct nodes."""
    if len(nodes) < 2:
        return math.inf
    if _distance_fast is not None and len(nodes) >= 64 and np.isfinite(nodes).all():
        return float(_distance_fast(nodes))
    diffs = nodes[:, None, :] - nodes[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    np.fill_diagonal(dists, np.inf)
    return float(np.min(dists))


def evaluate_candidate(
    domain,
    degree,
    orbits,
    param_vector,
    group_transforms,
    target_quality,
    min_neg_weight,
    min_outside_margin,
    max_weight_ratio=10.0,
):
    """Validate an expanded candidate against monomial residual, quality, and conditioning."""
    _, _, _, volume = DOMAIN_SPECS[domain]
    nodes, weights = expand_unconstrained_orbits(
        orbits, param_vector, group_transforms, volume
    )
    if nodes is None or weights is None:
        return None
    if not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights)):
        return None
    if min_pairwise_distance(nodes) < MERGE_TOL:
        return None
    if float(np.max(np.abs(weights))) > max_weight_ratio * volume:
        return None
    res = build_atlas.moment_residual(domain, degree, nodes, weights)
    if res > MONOMIAL_TOL:
        return None
    marg = build_atlas.margin(domain, nodes)
    minw = float(np.min(weights))
    if minw > -min_neg_weight * volume:
        return None
    qual = build_atlas.quality(minw, marg)
    if qual not in ("NI", "NO"):
        return None
    if target_quality != "any" and qual != target_quality:
        return None
    if qual == "NI" and marg < 0.0:
        return None
    if qual == "NO" and marg > -min_outside_margin:
        return None
    sym_key = asym.rule_symmetry_key(
        {"domain": domain, "nodes": nodes.tolist(), "weights": weights.tolist()}
    )
    return {
        "nodes": nodes,
        "weights": weights,
        "quality": qual,
        "symmetry": sym_key,
        "monomial_residual": res,
        "margin": marg,
        "min_weight": minw,
        "weight_l2": float(np.sqrt(np.sum(weights * weights))) / volume,
    }


def build_rule_dict(
    domain,
    degree,
    points,
    candidate,
    symmetry_arg,
    seed,
    command,
    author,
):
    """Construct an atlas rule dictionary ready for tools/rule_io.dumps_rule."""
    _, dim, sym_code, _ = DOMAIN_SPECS[domain]
    qual = candidate["quality"]
    family_id, tag = FAMILY_BY_QUALITY[qual]
    rule_id = f"CA-{sym_code}-{degree:02d}-{points}-{qual}-{tag}"
    method = (
        f"Unconstrained real-weight variable-projection and joint Levenberg-Marquardt "
        f"({symmetry_arg} symmetry) followed by minimum-norm Gauss-Newton polishing "
        f"(code/neg_weight_search.py)"
    )
    return {
        "id": rule_id,
        "family": family_id,
        "domain": domain,
        "dimension": dim,
        "degree": degree,
        "points": points,
        "quality": qual,
        "symmetry": candidate["symmetry"],
        "origin": "found",
        "method": method,
        "author": author,
        "reproduce": {
            "script": "code/neg_weight_search.py",
            "seed": seed,
            "command": command,
        },
        "status": "proposed",
        "nodes": candidate["nodes"].tolist(),
        "weights": candidate["weights"].tolist(),
    }


def build_replay_command(
    domain,
    degree,
    points,
    quality,
    symmetry,
    seed,
    starts,
    max_iter,
    bound,
    structure_index,
    start_index,
    out_path,
):
    """Build deterministic single-start replay command string for reproduce.command."""
    parts = [
        "OPENBLAS_NUM_THREADS=1",
        "python",
        "code/neg_weight_search.py",
        "--domain",
        domain,
        "--degree",
        str(degree),
        "--points",
        str(points),
        "--quality",
        quality,
        "--symmetry",
        symmetry,
        "--seed",
        str(seed),
        "--starts",
        str(starts),
        "--max-iter",
        str(max_iter),
        "--bound",
        f"{bound:g}",
        "--structure-index",
        str(structure_index),
        "--start-index",
        str(start_index),
        "--out",
        str(out_path),
    ]
    return " ".join(shlex.quote(p) if " " in p else p for p in parts)


def candidate_orbit_structures(catalog, points, num_eq, degree, max_structures=64):
    """Keep normal layouts first, then a short list of near-square alternatives.

    Equation count is a search-priority heuristic, never a proof of
    nonexistence. Preserve the old ordering/indices, including the small
    relaxed shortlist. In moderately sized systems (e.g. cube degree 9,
    47 central nodes: 93 unknowns, 95 invariant equations), a slight
    parameter deficit can still admit special exact roots. Restrict new
    layouts by deficit and size to bound the extra enumeration and fit cost.
    """
    structures = enumerate_orbit_structures(catalog, points, min_unknowns=num_eq,
                                            max_structures=max_structures)
    if degree <= 9 and points <= 30:
        minimum = 0  # keep every historical small-system replay index
    elif degree <= 11 and points <= 96 and num_eq <= 300:
        minimum = max(0, num_eq - min(8, max(2, num_eq // 20)))
    elif not structures and degree <= 24 and points <= 512 and num_eq <= 2000:
        # A modest parameter deficit does not prove a special rule impossible.
        # Only extend the shortlist when no regular higher-degree layout exists.
        minimum = max(0, num_eq - min(12, max(2,num_eq//25)))
    else:
        return structures
    relaxed = enumerate_orbit_structures(catalog, points, minimum, max_structures=0)
    def unknowns(counts):
        return sum(c * (orbit[3] + 1) for c, orbit in zip(counts, catalog))
    relaxed = sorted((c for c in relaxed if minimum <= unknowns(c) < num_eq),
                     key=lambda c: (-unknowns(c), c))
    return structures + relaxed[:min(8, max_structures or 8)]


def search_rules(
    domain,
    degree,
    points,
    quality="NI",
    symmetry="full",
    seed=0,
    starts=40,
    max_iter=200,
    bound=0.8,
    min_neg_weight=1e-5,
    min_outside_margin=1e-3,
    max_structures=64,
    structure_index=None,
    start_index=None,
    max_found=1,
    verbose=True,
    deadline=math.inf,
):
    """Run seeded negative-weight cubature search and return list of accepted solutions."""
    if time.monotonic() >= deadline:
        return []
    lower = signed_point_lower_bound(domain, degree)
    if points < lower:
        if verbose:
            print(f"No signed rule: N={points} < {lower} (positive moment-rank plus one negative node)", flush=True)
        return []
    group_transforms, sym_basis = build_basis_and_group(domain, degree, symmetry)
    catalog = orbit_catalog(domain, symmetry, group_transforms)
    num_eq = sym_basis.num_basis
    structures = candidate_orbit_structures(catalog, points, num_eq, degree,
                                           max_structures=max_structures)
    if not structures:
        if verbose:
            print(
                f"No enumerated orbit structure for {domain} deg={degree} N={points} "
                f"sym={symmetry} ({num_eq} invariant equations)",
                flush=True,
            )
        return []

    if structure_index is not None:
        if structure_index < 0 or structure_index >= len(structures):
            raise ValueError(
                f"structure-index {structure_index} out of range [0, {len(structures) - 1}]"
            )
        struct_indices = [structure_index]
    else:
        struct_indices = list(range(len(structures)))

    if start_index is not None:
        start_indices = [start_index]
    else:
        # Preserve the historical start order as well as replay indices:
        # a known useful mixed NO start must not be replaced by a heuristic.
        # If those fail, try at most two additional rank-aware sign starts
        # in a separate replay-index range. Successful old searches stop
        # before the fallback via max_found.
        start_indices = [i if quality != "NO" or i % 2 == 0 else starts + i
                         for i in range(starts)]
        if quality in ("NI", "NO"):
            start_indices += [2*starts+i for i in range(1,starts,2)][:2]

    allow_outside = quality in ("NO", "any")
    margin_floor = -bound if allow_outside else 0.0
    penalty_weight = 2.0 if quality == "NI" else 0.5

    found = []
    attempted = 0
    best_norm = math.inf

    def finish():
        if verbose:
            print(f"{domain} {degree} {quality} N={points} sym={symmetry}: "
                  f"{attempted} starts, best moment norm {best_norm:.3e}"
                  + (" (time slice exhausted)" if time.monotonic() >= deadline else ""), flush=True)
        return found

    # A signed exact rule needs at least dim(P_floor(n/2)) positive nodes.
    # An orbit larger than the maximum number of negative nodes cannot be
    # the negative orbit. Keep replay structure indices, but skip layouts
    # with no admissible negative orbit before expensive random starts.
    max_negative_nodes = points-lower+1
    allowed = [i for i in struct_indices
               if any(count and orbit[0] <= max_negative_nodes
                      for count, orbit in zip(structures[i],catalog))]
    if verbose and len(allowed) != len(struct_indices):
        print(f"Skipped {len(struct_indices)-len(allowed)} orbit layouts with no rank-admissible negative orbit.",flush=True)
    if degree >= 12 and structure_index is None and start_index is None:
        # Spread early work across layouts; direct mixed signs need not wait
        # behind dozens of unconstrained projections of the first layout.
        explicit = [i for i in start_indices if i >= 2*starts]
        regular = [i for i in start_indices if i < 2*starts]
        head = regular[:1]+explicit[:1] if explicit else regular[:2]
        tail = [i for i in explicit+regular if i not in head]

        def diverse_attempts():
            for s_idx in allowed:
                for r_idx in head:
                    yield s_idx,r_idx
            for r_idx in tail:
                for s_idx in allowed:
                    yield s_idx,r_idx

        attempts = diverse_attempts()
    else:
        attempts = ((s_idx,r_idx) for s_idx in allowed for r_idx in start_indices)
    total_attempts = len(allowed)*len(start_indices)
    for s_idx,r_idx in attempts:
        counts = structures[s_idx]
        now = time.monotonic()
        if now >= deadline:
            return finish()
        attempt_deadline = deadline
        varpro_deadline = deadline
        if degree >= 12 and structure_index is None and start_index is None and math.isfinite(deadline):
            # One difficult random start must not consume the whole group.
            slice_seconds = (deadline-now)/min(4,total_attempts-attempted)
            attempt_deadline = now+slice_seconds
            varpro_deadline = now+slice_seconds*.4
        attempted += 1
        rng = np.random.default_rng([int(seed), int(s_idx), int(r_idx)])
        orbits = build_initial_orbits(
            domain, catalog, counts, rng, allow_outside=allow_outside
        )
        layout = cg.orbit_layout(orbits)
        theta0 = np.concatenate(
            [o.subspace_coords for o in orbits if o.spatial_dof > 0]
        ) if layout.spatial_columns.size > 0 else np.zeros(0, dtype=float)

        # The ordinary VarPro solve may erase the sign and exterior
        # branch before the joint optimization. Explicit mixed starts
        # enter the joint solver directly.
        param1 = None
        if quality == "NO" and r_idx >= starts:
            param1 = mixed_exterior_start(domain, orbits, rng, bound,
                max_negative_nodes if r_idx >= 2*starts else None)
        elif quality == "NI" and r_idx >= 2*starts:
            param1 = mixed_negative_start(orbits, rng, max_negative_nodes)
        if param1 is None:
            theta1, w1 = solve_varpro_stage(
                domain,
                sym_basis,
                orbits,
                theta0,
                margin_floor=margin_floor,
                penalty_weight=penalty_weight,
                max_iter=50,
                deadline=varpro_deadline,
            )
            param1 = np.zeros(layout.num_unknowns, dtype=float)
            if layout.spatial_columns.size > 0:
                param1[layout.spatial_columns] = theta1
            param1[layout.weight_columns] = w1

        if time.monotonic() >= attempt_deadline:
            continue
        # Stage 2: joint LM on coordinates + unconstrained real weights.
        param2, res2 = solve_joint_lm(
            domain,
            sym_basis,
            orbits,
            param1,
            margin_floor=margin_floor,
            penalty_weight=penalty_weight,
            max_iter=max_iter,
            deadline=attempt_deadline,
        )
        best_norm = min(best_norm, res2)
        if res2 > 1e-4:
            continue

        # Stage 3: pure unweighted Gauss-Newton polishing.
        param3, res3 = polish_moment_equations(sym_basis, orbits, param2, deadline=attempt_deadline)
        if res3 > 1e-11:
            continue

        candidate = evaluate_candidate(
            domain,
            degree,
            orbits,
            param3,
            group_transforms,
            target_quality=quality,
            min_neg_weight=min_neg_weight,
            min_outside_margin=min_outside_margin,
        )
        if candidate is None:
            continue

        candidate["structure_index"] = s_idx
        candidate["start_index"] = r_idx
        candidate["orbit_counts"] = counts
        found.append(candidate)
        if verbose:
            print(
                f"FOUND {domain} deg={degree} N={points} {candidate['quality']} "
                f"sym={candidate['symmetry']} struct={s_idx} start={r_idx} "
                f"res={candidate['monomial_residual']:.2e} "
                f"minw={candidate['min_weight']:.4e} "
                f"margin={candidate['margin']:.4e}",
                flush=True,
            )
        if max_found > 0 and len(found) >= max_found:
            return finish()
    return finish()


def write_solution(out_arg, rule_dict):
    """Write rule JSON to out_arg (directory or .json file path) and return Path."""
    target = Path(out_arg)
    if target.suffix == ".json":
        target.parent.mkdir(parents=True, exist_ok=True)
        path = target
    else:
        target.mkdir(parents=True, exist_ok=True)
        path = target / (rule_dict["id"] + ".json")
    path.write_text(dumps_rule(rule_dict), encoding="utf8", newline="\n")
    return path


def parse_args(argv=None):
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--domain",
        required=True,
        choices=sorted(DOMAIN_SPECS),
        help="Reference domain (triangle, square, tetra, cube).",
    )
    parser.add_argument("--degree", type=int, required=True, help="Exactness degree.")
    parser.add_argument("--points", type=int, required=True, help="Target point count.")
    parser.add_argument(
        "--quality",
        default="NI",
        choices=("NI", "NO", "any"),
        help="Required quality code (NI, NO, or any negative-weight rule).",
    )
    parser.add_argument(
        "--symmetry",
        default="full",
        choices=("full", "demi", "chiral", "c3", "central", "mirror", "none", "auto"),
        help="Symmetry group to search in (or 'auto' to try all applicable groups).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed.")
    parser.add_argument(
        "--starts",
        type=int,
        default=40,
        help="Number of random starts per orbit structure.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=200,
        help="Maximum joint LM iterations per start.",
    )
    parser.add_argument(
        "--bound",
        type=float,
        default=0.8,
        help="Maximum exterior distance leash for NO search.",
    )
    parser.add_argument(
        "--min-neg-weight",
        type=float,
        default=1e-5,
        help="Minimum negative-weight magnitude per unit volume.",
    )
    parser.add_argument(
        "--min-outside-margin",
        type=float,
        default=1e-3,
        help="Minimum exterior excursion required for NO rules.",
    )
    parser.add_argument(
        "--max-structures",
        type=int,
        default=64,
        help="Maximum number of orbit structures to try.",
    )
    parser.add_argument(
        "--structure-index",
        type=int,
        default=None,
        help="Run only one specific orbit structure index (for exact replay).",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=None,
        help="Run only one specific start index (for exact replay).",
    )
    parser.add_argument(
        "--max-found",
        type=int,
        default=1,
        help="Stop after finding this many solutions (0 = search all).",
    )
    parser.add_argument(
        "--author",
        default="Antigravity (Google DeepMind), commissioned and directed by Joerg Kubitz",
        help="Author metadata string stored in written rule JSON.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory or .json file path for saved rule(s).",
    )
    parser.add_argument("--time-limit", type=float, default=None,
                        help="soft wall-clock budget shared across all requested symmetry groups")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logs.")
    return parser.parse_args(argv)


def main(argv=None):
    """CLI entry point."""
    args = parse_args(argv)
    if args.time_limit is not None and (not math.isfinite(args.time_limit) or args.time_limit <= 0):
        raise SystemExit("--time-limit must be finite and positive")
    t0 = time.perf_counter()
    deadline = time.monotonic() + args.time_limit if args.time_limit is not None else math.inf
    if args.symmetry == "auto":
        symmetries = DEFAULT_SYMMETRIES[args.domain]
    else:
        symmetries = (args.symmetry,)

    saved_paths = []
    for index, sym_name in enumerate(symmetries):
        now = time.monotonic()
        if now >= deadline:
            break
        # A difficult first group must not consume the entire auto search.
        group_deadline = now + (deadline - now) / (len(symmetries) - index)
        found = search_rules(
            domain=args.domain,
            degree=args.degree,
            points=args.points,
            quality=args.quality,
            symmetry=sym_name,
            seed=args.seed,
            starts=args.starts,
            max_iter=args.max_iter,
            bound=args.bound,
            min_neg_weight=args.min_neg_weight,
            min_outside_margin=args.min_outside_margin,
            max_structures=args.max_structures,
            structure_index=args.structure_index,
            start_index=args.start_index,
            max_found=args.max_found,
            verbose=not args.quiet,
            deadline=group_deadline,
        )
        for cand in found:
            cmd = build_replay_command(
                domain=args.domain,
                degree=args.degree,
                points=args.points,
                quality=cand["quality"],
                symmetry=sym_name,
                seed=args.seed,
                starts=args.starts,
                max_iter=args.max_iter,
                bound=args.bound,
                structure_index=cand["structure_index"],
                start_index=cand["start_index"],
                out_path="results",
            )
            rule = build_rule_dict(
                domain=args.domain,
                degree=args.degree,
                points=args.points,
                candidate=cand,
                symmetry_arg=sym_name,
                seed=args.seed,
                command=cmd,
                author=args.author,
            )
            path = write_solution(args.out, rule)
            saved_paths.append(path)
            if not args.quiet:
                print(f"Wrote {path}", flush=True)
        if args.max_found > 0 and len(saved_paths) >= args.max_found:
            break

    elapsed = time.perf_counter() - t0
    if not args.quiet:
        print(
            f"Done in {elapsed:.2f}s: {len(saved_paths)} rule(s) written.",
            flush=True,
        )
    return 0 if saved_paths else 1


if __name__ == "__main__":
    sys.exit(main())
