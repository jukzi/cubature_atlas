"""Full-symmetry orbit removal from stored fully symmetric PI cubature rules.

Starts from a fully symmetric PI rule on the triangle, square, tetrahedron or
cube and repeatedly removes whole full-symmetry orbits (keeping all nodes inside
the domain, all weights positive, and full domain symmetry intact).

Usage:
    OPENBLAS_NUM_THREADS=1 python code/minimal_sym_elim.py <start_rule.json> \
        --degree D --out <dir_or_file> [--seed 0] [--order efficiency]

Algorithm:
    1. Decompose the starting rule into full-symmetry orbits on their stabilizer
       fixed subspaces using code/cubature_generic.py.
    2. Compute the orthonormal nullspace of the scaled moment Jacobian at the
       current exact rule, where each orbit's weight-sqrt column is scaled by
       0.5 * v_i so a unit step (-1) cancels its weight to first order.
    3. Rank removable orbits by predicted nullspace step norm plus bound and
       weight-positivity penalties (optionally normalized by orbit size).
    4. When the parameter surplus is large, attempt simultaneous batch orbit
       removal via a minimum-norm nullspace solve, halving the batch on failure.
    5. Solve each candidate with geodesic-accelerated Levenberg-Marquardt and a
       smooth interior boundary penalty, followed by interior pull and
       minimum-norm Gauss-Newton polishing.
    6. When direct single-orbit removal stalls, fall back to weight-continuation
       homotopy on the top-ranked candidates by linearly ramping the target
       orbit's moment contribution to zero.
    7. With --reinsert-outer K, if PI moves still stall with parameter surplus,
       solve candidate moves without a boundary penalty; if an exact rule with
       exterior orbits is found, remove those outer orbits, reinsert them at
       random strictly interior points (same or alternative equal-DOF stratum)
       up to K times, and re-solve for a PI rule.
    8. After every accepted step, prune vanishing-weight orbits, merge any
       collapsed orbits, re-polish, and verify monomial residual and full
       symmetry before saving the rule JSON with its seed and replay command.
"""
import argparse
import copy
import math
import os
import shlex
import sys
import time
from pathlib import Path

# Keep BLAS/OpenMP single-threaded before importing NumPy (see DEVELOPMENT.md).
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
from rule_io import load_rule, write_rule
from atlas_kernels import compiled

DOMAIN_SPECS = {
    "triangle": ("simplex", 2, "T2", 0.5),
    "square": ("cube", 2, "C2", 4.0),
    "tetra": ("simplex", 3, "T3", 1.0 / 6.0),
    "cube": ("cube", 3, "C3", 8.0),
}
INSIDE_TOL = 1e-12
MONOMIAL_TOL = 1e-11
SOLVE_RES_TOL = 1e-12
MERGE_TOL = 1e-7
PRUNE_WEIGHT_TOL = 1e-13


def build_basis_and_group(domain, degree):
    """Build full-symmetry group transforms and SymmetricBasis for domain and degree."""
    if domain not in DOMAIN_SPECS:
        raise ValueError(f"Unsupported domain for full-symmetry orbit removal: {domain}")
    kind, dim, _, _ = DOMAIN_SPECS[domain]
    if kind == "simplex":
        base_basis = cg.SimplexBasis(dim, degree)
    else:
        base_basis = cg.CubeBasis(dim, degree)
    prepared = cg.prepare_symmetry(base_basis, "full")
    if prepared is None:
        raise RuntimeError(f"Failed to prepare full symmetry for {domain} degree {degree}")
    return prepared


def _match_images(nodes, images):
    indices = np.empty(len(images), dtype=np.intp)
    distances = np.empty(len(images), dtype=float)
    for i in range(len(images)):
        best = math.inf
        index = 0
        for j in range(len(nodes)):
            d2 = 0.0
            for d in range(nodes.shape[1]):
                delta = nodes[j, d] - images[i, d]
                d2 += delta * delta
            if d2 < best:
                best = d2
                index = j
        indices[i] = index
        distances[i] = math.sqrt(best)
    return indices, distances


def _merge_nearby(nodes, weights, tol, prune):
    visited = np.zeros(len(nodes), dtype=np.bool_)
    result = np.empty_like(nodes)
    masses = np.empty(len(weights))
    count = 0
    for i in range(len(nodes)):
        if visited[i]:
            continue
        mass = 0.0
        centroid = np.zeros(nodes.shape[1])
        for j in range(i, len(nodes)):
            if visited[j]:
                continue
            d2 = 0.0
            for d in range(nodes.shape[1]):
                delta = nodes[j, d] - nodes[i, d]
                d2 += delta * delta
            if math.sqrt(d2) >= tol:
                continue
            visited[j] = True
            mass += weights[j]
            for d in range(nodes.shape[1]):
                centroid[d] += nodes[j, d] * weights[j]
        if mass > prune:
            result[count] = centroid / mass
            masses[count] = mass
            count += 1
    return result[:count], masses[:count]


_match_images_fast = compiled(_match_images)
_merge_nearby_fast = compiled(_merge_nearby)


def cluster_weighted_orbits(nodes, prob_weights, group_transforms, tol=1e-6):
    """Decompose symmetric (nodes, probability_weights) into SymmetryOrbit objects."""
    num_points = len(nodes)
    visited = np.zeros(num_points, dtype=bool)
    orbits = []
    for idx in range(num_points):
        if visited[idx]:
            continue
        point = nodes[idx]
        orbit_size, origin, basis, images = cg.compute_orbit_subspace(
            point, group_transforms, tol=tol
        )
        if _match_images_fast is not None and len(nodes) >= 16:
            matched_indices, dists = _match_images_fast(nodes, np.asarray(images))
            if np.max(dists) > tol:
                raise ValueError(f"Rule is not fully symmetric within tol={tol:.1e} "
                                 f"(missing image at distance {float(np.max(dists)):.3e})")
        else:
            matched_indices = []
            for image in images:
                dists = np.linalg.norm(nodes - image[None, :], axis=1)
                nearest = int(np.argmin(dists))
                if float(dists[nearest]) > tol:
                    raise ValueError(
                        f"Rule is not fully symmetric within tol={tol:.1e} "
                        f"(missing image at distance {float(dists[nearest]):.3e})"
                    )
                matched_indices.append(nearest)
        unique_matched = sorted(set(matched_indices))
        if len(unique_matched) != orbit_size:
            raise ValueError(
                f"Orbit image collision during clustering: expected {orbit_size}, "
                f"matched {len(unique_matched)}"
            )
        for m_idx in unique_matched:
            visited[m_idx] = True
        mean_weight = float(np.mean(prob_weights[unique_matched]))
        if mean_weight <= 0.0:
            continue
        if basis.shape[1] > 0:
            subspace_coords = basis.T @ (point - origin)
        else:
            subspace_coords = np.zeros(0, dtype=float)
        orbits.append(
            cg.SymmetryOrbit(
                size=orbit_size,
                subspace_origin=origin,
                subspace_basis=basis,
                subspace_coords=subspace_coords,
                weight_sqrt=math.sqrt(mean_weight),
                initial_point=point.copy(),
            )
        )
    if not np.all(visited):
        missing = int(np.sum(~visited))
        raise ValueError(f"Unassigned nodes after orbit clustering: {missing}")
    return orbits


def deduplicate_weighted_nodes(nodes, prob_weights, tol=MERGE_TOL):
    """Merge coincident nodes (summing weights) and drop zero-weight nodes."""
    keep_mask = prob_weights > PRUNE_WEIGHT_TOL
    nodes = nodes[keep_mask]
    prob_weights = prob_weights[keep_mask]
    if _merge_nearby_fast is not None and len(nodes) >= 16:
        return _merge_nearby_fast(nodes, prob_weights, tol, PRUNE_WEIGHT_TOL)
    num_points = len(nodes)
    visited = np.zeros(num_points, dtype=bool)
    merged_nodes = []
    merged_weights = []
    for idx in range(num_points):
        if visited[idx]:
            continue
        dists = np.linalg.norm(nodes - nodes[idx][None, :], axis=1)
        cluster = np.nonzero((dists < tol) & (~visited))[0]
        visited[cluster] = True
        w_sum = float(np.sum(prob_weights[cluster]))
        if w_sum <= PRUNE_WEIGHT_TOL:
            continue
        centroid = np.sum(nodes[cluster] * prob_weights[cluster, None], axis=0) / w_sum
        merged_nodes.append(centroid)
        merged_weights.append(w_sum)
    if not merged_nodes:
        return np.zeros((0, nodes.shape[1]), dtype=float), np.zeros(0, dtype=float)
    return np.asarray(merged_nodes, dtype=float), np.asarray(merged_weights, dtype=float)


def total_points(orbits):
    """Total expanded node count across orbits."""
    return sum(orbit.size for orbit in orbits)


def total_unknowns(orbits):
    """Total scalar parameter count across orbits."""
    return sum(orbit.num_unknowns for orbit in orbits)


def orbit_param_slices(orbits):
    """Return list of (coord_start, coord_end, weight_index) for each orbit."""
    slices = []
    offset = 0
    for orbit in orbits:
        dof = orbit.spatial_dof
        slices.append((offset, offset + dof, offset + dof))
        offset += dof + 1
    return slices


def point_boundary_distance(base_basis, point):
    """Signed boundary distance of a single point (positive inside)."""
    return float(base_basis.boundary_distance(point[None, :]))


def clone_orbits_with_params(orbits, params):
    """Return copied orbits updated with parameter vector params."""
    cloned = cg.unpack_orbit_parameters(orbits, params)
    for orbit in cloned:
        orbit.weight_sqrt = abs(float(orbit.weight_sqrt))
    return cloned


def compute_scaled_nullspace(sym_basis, orbits, params):
    """Return (scale, null_basis, slices) of the scaled moment Jacobian."""
    _, jacobian, reps = cg.evaluate_residual_and_jacobian(sym_basis, orbits, params)
    slices = orbit_param_slices(orbits)
    scale = np.empty(len(params), dtype=float)
    for idx, (c0, c1, w_idx) in enumerate(slices):
        bdist = point_boundary_distance(sym_basis.base_basis, reps[idx])
        c_scale = max(0.05, min(0.5, abs(bdist) if bdist > 0.0 else 0.05))
        if c1 > c0:
            scale[c0:c1] = c_scale
        # With w_i = v_i^2, dw_i = 2 v_i dv_i; scaling dv_i by 0.5 * v_i makes dz = -1 mean dw_i = -w_i.
        scale[w_idx] = max(0.5 * abs(float(params[w_idx])), 1e-12)
    j_scaled = jacobian * scale[None, :]
    q_mat, r_mat, _ = qr(j_scaled.T, mode="full", pivoting=True)
    diag = np.abs(np.diag(r_mat))
    if len(diag) == 0 or diag[0] == 0.0:
        rank = 0
    else:
        rank = int(np.count_nonzero(diag > diag[0] * 1e-10))
    null_basis = q_mat[:, rank:]
    return scale, null_basis, slices, reps, j_scaled


def domain_center(domain):
    """Centroid of the reference domain."""
    if domain == "triangle":
        return np.array([1.0 / 3.0, 1.0 / 3.0], dtype=float)
    if domain == "tetra":
        return np.array([0.25, 0.25, 0.25], dtype=float)
    if domain == "square":
        return np.zeros(2, dtype=float)
    if domain == "cube":
        return np.zeros(3, dtype=float)
    raise ValueError(f"Unsupported domain: {domain}")


def _bary_to_cart(bary):
    """Convert barycentric coordinates [b0, b1, ...] to reference simplex Cartesian coords."""
    return np.asarray(bary[1:], dtype=float)


def project_orbit_demotions(domain, point, orbit_size, group_transforms):
    """Return candidate (label, target_point, new_size, origin, basis) demotions onto higher-symmetry strata."""
    raw_targets = []
    if domain == "triangle" and orbit_size == 6:
        bary = np.array([1.0 - point[0] - point[1], point[0], point[1]], dtype=float)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            b_new = bary.copy()
            avg = 0.5 * (b_new[i] + b_new[j])
            b_new[i] = avg
            b_new[j] = avg
            raw_targets.append(("demote-3", _bary_to_cart(b_new)))
    elif domain == "square" and orbit_size == 8:
        ax = abs(float(point[0]))
        ay = abs(float(point[1]))
        if ax <= ay:
            raw_targets.append(("demote-4a", np.array([0.0, point[1]], dtype=float)))
        else:
            raw_targets.append(("demote-4a", np.array([point[0], 0.0], dtype=float)))
        avg = 0.5 * (ax + ay)
        sx = 1.0 if point[0] >= 0.0 else -1.0
        sy = 1.0 if point[1] >= 0.0 else -1.0
        raw_targets.append(("demote-4d", np.array([sx * avg, sy * avg], dtype=float)))
    elif domain == "tetra" and orbit_size in (12, 24):
        bary = np.array([1.0 - float(np.sum(point)), point[0], point[1], point[2]], dtype=float)
        ord_idx = np.argsort(bary)
        if orbit_size == 24:
            for k in (0, 1, 2):
                b_new = bary.copy()
                avg = 0.5 * (b_new[ord_idx[k]] + b_new[ord_idx[k + 1]])
                b_new[ord_idx[k]] = avg
                b_new[ord_idx[k + 1]] = avg
                raw_targets.append(("demote-12", _bary_to_cart(b_new)))
            b_pair = bary.copy()
            lo_avg = 0.5 * (b_pair[ord_idx[0]] + b_pair[ord_idx[1]])
            hi_avg = 0.5 * (b_pair[ord_idx[2]] + b_pair[ord_idx[3]])
            b_pair[ord_idx[0]] = lo_avg
            b_pair[ord_idx[1]] = lo_avg
            b_pair[ord_idx[2]] = hi_avg
            b_pair[ord_idx[3]] = hi_avg
            raw_targets.append(("demote-6", _bary_to_cart(b_pair)))
            for triple in ((0, 1, 2), (1, 2, 3)):
                b_tri = bary.copy()
                tri_avg = float(np.mean(b_tri[ord_idx[list(triple)]]))
                for pos in triple:
                    b_tri[ord_idx[pos]] = tri_avg
                raw_targets.append(("demote-4", _bary_to_cart(b_tri)))
        else:
            # 12-orbit has one equal pair and two distinct barycentric coordinates.
            diffs = [abs(bary[ord_idx[k + 1]] - bary[ord_idx[k]]) for k in (0, 1, 2)]
            eq_pos = int(np.argmin(diffs))
            eq_indices = [ord_idx[eq_pos], ord_idx[eq_pos + 1]]
            other = [ord_idx[k] for k in range(4) if k not in (eq_pos, eq_pos + 1)]
            b_pair = bary.copy()
            oth_avg = 0.5 * (b_pair[other[0]] + b_pair[other[1]])
            b_pair[other[0]] = oth_avg
            b_pair[other[1]] = oth_avg
            raw_targets.append(("demote-6", _bary_to_cart(b_pair)))
            for oth in other:
                b_tri = bary.copy()
                tri_idx = eq_indices + [oth]
                tri_avg = float(np.mean(b_tri[tri_idx]))
                for pos in tri_idx:
                    b_tri[pos] = tri_avg
                raw_targets.append(("demote-4", _bary_to_cart(b_tri)))
    elif domain == "cube" and orbit_size in (24, 48):
        abs_p = np.abs(point)
        signs = np.where(point >= 0.0, 1.0, -1.0)
        ord_idx = np.argsort(abs_p)
        if orbit_size == 48:
            p_plane = point.copy()
            p_plane[ord_idx[0]] = 0.0
            raw_targets.append(("demote-24p", p_plane))
            for k in (0, 1):
                p_diag = point.copy()
                avg = 0.5 * (abs_p[ord_idx[k]] + abs_p[ord_idx[k + 1]])
                p_diag[ord_idx[k]] = signs[ord_idx[k]] * avg
                p_diag[ord_idx[k + 1]] = signs[ord_idx[k + 1]] * avg
                raw_targets.append(("demote-24d", p_diag))
            p_12 = point.copy()
            p_12[ord_idx[0]] = 0.0
            avg12 = 0.5 * (abs_p[ord_idx[1]] + abs_p[ord_idx[2]])
            p_12[ord_idx[1]] = signs[ord_idx[1]] * avg12
            p_12[ord_idx[2]] = signs[ord_idx[2]] * avg12
            raw_targets.append(("demote-12", p_12))
            avg8 = float(np.mean(abs_p))
            raw_targets.append(("demote-8", signs * avg8))
            p_6 = np.zeros(3, dtype=float)
            p_6[ord_idx[2]] = point[ord_idx[2]]
            raw_targets.append(("demote-6", p_6))
        else:
            if abs_p[ord_idx[0]] < 1e-7:
                # Coordinate-plane 24-orbit (0, u, v).
                p_12 = np.zeros(3, dtype=float)
                avg12 = 0.5 * (abs_p[ord_idx[1]] + abs_p[ord_idx[2]])
                p_12[ord_idx[1]] = signs[ord_idx[1]] * avg12
                p_12[ord_idx[2]] = signs[ord_idx[2]] * avg12
                raw_targets.append(("demote-12", p_12))
                p_6 = np.zeros(3, dtype=float)
                p_6[ord_idx[2]] = point[ord_idx[2]]
                raw_targets.append(("demote-6", p_6))
            else:
                # Diagonal-plane 24-orbit (u, u, v).
                if abs(abs_p[ord_idx[0]] - abs_p[ord_idx[1]]) <= abs(abs_p[ord_idx[1]] - abs_p[ord_idx[2]]):
                    eq_pair = (ord_idx[0], ord_idx[1])
                    uniq = ord_idx[2]
                else:
                    eq_pair = (ord_idx[1], ord_idx[2])
                    uniq = ord_idx[0]
                p_12 = point.copy()
                p_12[uniq] = 0.0
                raw_targets.append(("demote-12", p_12))
                avg8 = float(np.mean(abs_p))
                raw_targets.append(("demote-8", signs * avg8))
                p_6 = np.zeros(3, dtype=float)
                p_6[uniq] = point[uniq]
                raw_targets.append(("demote-6", p_6))

    results = []
    seen = []
    for label, target_pt in raw_targets:
        if any(float(np.linalg.norm(target_pt - prev)) < 1e-7 for prev in seen):
            continue
        new_size, origin, basis, _ = cg.compute_orbit_subspace(target_pt, group_transforms, tol=1e-6)
        if 1 < new_size < orbit_size and basis.shape[1] >= 1:
            seen.append(target_pt)
            results.append((label, target_pt, new_size, origin, basis))
    return results


def build_reduced_trial(sym_basis, orbits, params, scale, slices, orig_reps, drop_set, dz):
    """Build (reduced_orbits, trial_params, penalty_score) after applying nullspace step dz."""
    reduced_orbits = []
    trial_parts = []
    w_violation = 0.0
    b_violation = 0.0
    for idx, (c0, c1, w_idx) in enumerate(slices):
        if idx in drop_set:
            continue
        orbit = copy.deepcopy(orbits[idx])
        if c1 > c0:
            new_coords = params[c0:c1] + dz[c0:c1] * scale[c0:c1]
            rep_pred = orbit.subspace_origin + orbit.subspace_basis @ new_coords
        else:
            new_coords = np.zeros(0, dtype=float)
            rep_pred = orbit.subspace_origin.copy()
        bdist_pred = point_boundary_distance(sym_basis.base_basis, rep_pred)
        if bdist_pred < 0.0:
            orig_bdist = max(0.05, point_boundary_distance(sym_basis.base_basis, orig_reps[idx]))
            b_violation += (-bdist_pred) / orig_bdist
        frac = 1.0 + float(dz[w_idx])
        if frac < 0.05:
            w_violation += 0.05 - frac
        v_new = abs(float(params[w_idx])) * math.sqrt(max(frac, 0.05))
        orbit.subspace_coords = new_coords.copy()
        orbit.weight_sqrt = v_new
        reduced_orbits.append(orbit)
        if c1 > c0:
            trial_parts.append(new_coords)
        trial_parts.append(np.array([v_new], dtype=float))
    trial_params = np.concatenate(trial_parts) if trial_parts else np.zeros(0, dtype=float)
    step_norm = float(np.linalg.norm(dz))
    score = step_norm + 10.0 * w_violation + 10.0 * b_violation
    return reduced_orbits, trial_params, score


def _move_sort_key(order, score, nodes_saved, dof_cost, idx, tag_rank=0):
    """Compute canonical sort key for candidate moves."""
    if order == "linear":
        return (score, -nodes_saved, tag_rank, idx)
    if order == "size":
        return (-nodes_saved, score, tag_rank, idx)
    if order == "yield":
        eff = float(nodes_saved) / float(max(dof_cost, 1))
        return (score / eff, score, tag_rank, idx)
    return (score / float(nodes_saved), score, tag_rank, idx)


def build_demotion_trial(
    sym_basis,
    orbits,
    params,
    scale,
    null_basis,
    slices,
    orig_reps,
    idx,
    target_pt,
    new_size,
    new_origin,
    new_basis,
):
    """Project orbit idx onto a higher-symmetry stratum using a first-order nullspace step."""
    old_orbit = orbits[idx]
    c0, c1, w_idx = slices[idx]
    old_dof = old_orbit.spatial_dof
    new_dof = int(new_basis.shape[1])
    dof_cost = old_dof - new_dof
    if dof_cost <= 0 or dof_cost > null_basis.shape[1]:
        return None
    p_mat = old_orbit.subspace_basis.T @ new_basis
    u_mat, _, _ = np.linalg.svd(p_mat, full_matrices=True)
    q_perp = u_mat[:, new_dof:]
    c_old = params[c0:c1]
    c_target = old_orbit.subspace_basis.T @ (target_pt - old_orbit.subspace_origin)
    rhs = q_perp.T @ (c_target - c_old)
    a_null = (q_perp.T * scale[c0:c1][None, :]) @ null_basis[c0:c1, :]
    coeff, _, _, _ = np.linalg.lstsq(a_null, rhs, rcond=1e-10)
    proj_err = float(np.linalg.norm(a_null @ coeff - rhs))
    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm > 1e-12 and proj_err > 1e-3 * rhs_norm:
        dz = np.zeros(len(params), dtype=float)
        extra_pen = 5.0 + rhs_norm / max(float(np.min(scale[c0:c1])), 0.05)
    else:
        dz = null_basis @ coeff
        dz_norm = float(np.linalg.norm(dz))
        extra_pen = 0.0
        if dz_norm > 2.0:
            # Keep linear penalty in score, but damp the actual starting step inside the domain.
            extra_pen += dz_norm - 2.0
            dz = dz * (2.0 / dz_norm)
    reduced_orbits, _, base_score = build_reduced_trial(
        sym_basis, orbits, params, scale, slices, orig_reps, {idx}, dz
    )
    c_pred = c_old + dz[c0:c1] * scale[c0:c1]
    x_pred = old_orbit.subspace_origin + old_orbit.subspace_basis @ c_pred
    new_coords = new_basis.T @ (x_pred - new_origin)
    rep_pred = new_origin + new_basis @ new_coords
    bdist_pred = point_boundary_distance(sym_basis.base_basis, rep_pred)
    if bdist_pred < 0.0:
        orig_bdist = max(0.05, point_boundary_distance(sym_basis.base_basis, orig_reps[idx]))
        extra_pen += 10.0 * ((-bdist_pred) / orig_bdist)
    frac_i = 1.0 + float(dz[w_idx])
    if frac_i < 0.05:
        extra_pen += 10.0 * (0.05 - frac_i)
    w_old = float(params[w_idx]) ** 2
    w_new = (float(old_orbit.size) / float(new_size)) * w_old * max(frac_i, 0.05)
    demoted_orbit = cg.SymmetryOrbit(
        size=new_size,
        subspace_origin=new_origin,
        subspace_basis=new_basis,
        subspace_coords=new_coords.copy(),
        weight_sqrt=math.sqrt(w_new),
        initial_point=rep_pred.copy(),
    )
    reduced_orbits.insert(idx, demoted_orbit)
    trial_params = cg.pack_orbit_parameters(reduced_orbits)
    return reduced_orbits, trial_params, base_score + extra_pen


def rank_single_deletions(sym_basis, orbits, params, order, rng, jitter=0.0):
    """Rank all feasible single-orbit removals using the scaled Jacobian nullspace."""
    scale, null_basis, slices, reps, j_scaled = compute_scaled_nullspace(sym_basis, orbits, params)
    null_dim = null_basis.shape[1]
    if null_dim <= 0:
        return [], scale, null_basis, slices, reps, j_scaled
    candidates = []
    for idx, orbit in enumerate(orbits):
        if orbit.num_unknowns > null_dim:
            continue
        _, _, w_idx = slices[idx]
        axis = null_basis[w_idx, :]
        freedom = float(axis @ axis)
        if freedom <= 1e-14:
            continue
        dz = -(null_basis @ axis) / freedom
        reduced_orbits, trial_params, score = build_reduced_trial(
            sym_basis, orbits, params, scale, slices, reps, {idx}, dz
        )
        if jitter > 0.0:
            score *= float(math.exp(jitter * float(rng.normal())))
        sort_key = _move_sort_key(order, score, orbit.size, orbit.num_unknowns, idx, tag_rank=0)
        candidates.append((sort_key, "del", f"drop -{orbit.size}", idx, orbit.size, score, reduced_orbits, trial_params))
    candidates.sort(key=lambda item: item[0])
    return candidates, scale, null_basis, slices, reps, j_scaled


def rank_demotions_and_center_swaps(
    domain,
    sym_basis,
    group_transforms,
    orbits,
    params,
    scale,
    null_basis,
    slices,
    reps,
    j_scaled,
    order,
    rng,
    jitter=0.0,
):
    """Rank orbit demotions and center-swap moves (removing an orbit while adding the 1-node center)."""
    null_dim = null_basis.shape[1]
    if null_dim <= 0:
        return []
    moves = []
    # 1. Geometric orbit demotions onto strictly smaller higher-symmetry strata (size > 1).
    for idx, orbit in enumerate(orbits):
        if orbit.size <= 1 or orbit.spatial_dof <= 1:
            continue
        demotes = project_orbit_demotions(domain, reps[idx], orbit.size, group_transforms)
        for label, target_pt, new_size, new_origin, new_basis in demotes:
            dof_cost = orbit.spatial_dof - int(new_basis.shape[1])
            if dof_cost <= 0 or dof_cost > null_dim:
                continue
            built = build_demotion_trial(
                sym_basis,
                orbits,
                params,
                scale,
                null_basis,
                slices,
                reps,
                idx,
                target_pt,
                new_size,
                new_origin,
                new_basis,
            )
            if built is None:
                continue
            cand_orbits, trial_params, score = built
            if jitter > 0.0:
                score *= float(math.exp(jitter * float(rng.normal())))
            saved = orbit.size - new_size
            sort_key = _move_sort_key(order, score, saved, dof_cost, idx, tag_rank=1)
            moves.append((sort_key, "demote", f"{label} -{saved}", idx, saved, score, cand_orbits, trial_params))

    # 2. Center swaps: remove a larger orbit and insert the 1-node center when absent.
    has_center = any(orbit.size == 1 for orbit in orbits)
    if not has_center:
        center_pt = domain_center(domain)
        phi_center = sym_basis.evaluate_values(center_pt[None, :])[:, 0]
        orbit_masses = [orbit.size * (float(params[slices[i][2]]) ** 2) for i, orbit in enumerate(orbits)]
        w_scale_c = max(float(np.median(orbit_masses)), 1e-6)
        j_aug = np.column_stack([j_scaled, w_scale_c * phi_center])
        q_aug, r_aug, _ = qr(j_aug.T, mode="full", pivoting=True)
        diag_aug = np.abs(np.diag(r_aug))
        if len(diag_aug) > 0 and diag_aug[0] > 0.0:
            rank_aug = int(np.count_nonzero(diag_aug > diag_aug[0] * 1e-10))
            null_aug = q_aug[:, rank_aug:]
            dim = len(center_pt)
            for idx, orbit in enumerate(orbits):
                dof_cost = orbit.num_unknowns - 1
                if orbit.size <= 1 or dof_cost <= 0 or dof_cost > null_dim:
                    continue
                w_idx = slices[idx][2]
                axis = null_aug[w_idx, :]
                freedom = float(axis @ axis)
                if freedom <= 1e-14:
                    continue
                dz_aug = -(null_aug @ axis) / freedom
                old_mass = float(orbit.size) * (float(params[w_idx]) ** 2)
                w_center_pred = float(dz_aug[-1]) * w_scale_c
                if w_center_pred <= -0.25 * old_mass:
                    continue
                w_center_init = max(w_center_pred, 0.05 * old_mass)
                dz_rest = dz_aug[:-1]
                rest_norm = float(np.linalg.norm(dz_rest))
                damp_pen = 0.0
                if rest_norm > 2.0:
                    damp_pen = rest_norm - 2.0
                    dz_rest = dz_rest * (2.0 / rest_norm)
                reduced_orbits, _, base_score = build_reduced_trial(
                    sym_basis, orbits, params, scale, slices, reps, {idx}, dz_rest
                )
                center_orbit = cg.SymmetryOrbit(
                    size=1,
                    subspace_origin=center_pt.copy(),
                    subspace_basis=np.zeros((dim, 0), dtype=float),
                    subspace_coords=np.zeros(0, dtype=float),
                    weight_sqrt=math.sqrt(w_center_init),
                    initial_point=center_pt.copy(),
                )
                reduced_orbits.insert(0, center_orbit)
                trial_params = cg.pack_orbit_parameters(reduced_orbits)
                score = base_score + damp_pen + (10.0 if w_center_pred <= 0.0 else 0.0)
                if jitter > 0.0:
                    score *= float(math.exp(jitter * float(rng.normal())))
                saved = orbit.size - 1
                sort_key = _move_sort_key(order, score, saved, dof_cost, idx, tag_rank=2)
                moves.append((sort_key, "swap-center", f"swap-c -{saved}", idx, saved, score, reduced_orbits, trial_params))
    return moves


def make_unperturbed_reduced(orbits, params, drop_set):
    """Drop drop_set orbits without moving remaining nodes, rescaling weights to sum 1."""
    slices = orbit_param_slices(orbits)
    reduced = []
    for idx, (c0, c1, w_idx) in enumerate(slices):
        if idx in drop_set:
            continue
        orbit = copy.deepcopy(orbits[idx])
        if c1 > c0:
            orbit.subspace_coords = params[c0:c1].copy()
        orbit.weight_sqrt = abs(float(params[w_idx]))
        reduced.append(orbit)
    mass = sum(orbit.size * (orbit.weight_sqrt ** 2) for orbit in reduced)
    if mass > 0.0:
        factor = 1.0 / math.sqrt(mass)
        for orbit in reduced:
            orbit.weight_sqrt *= factor
    return reduced, cg.pack_orbit_parameters(reduced)


def pull_interior_and_polish(sym_basis, orbits, params, degree, pull_margin):
    """Pull boundary/slightly-exterior nodes inside and polish the moment residual."""
    best_params = params.copy()
    reps, _, _, _ = cg.decode_orbit_representatives(orbits, best_params)
    best_bdist = float(sym_basis.base_basis.boundary_distance(reps))
    best_res = float(np.linalg.norm(cg.evaluate_moment_residual(sym_basis, orbits, best_params)))

    if best_bdist < pull_margin:
        for pen_w in (1.0, 10.0, 100.0):
            res_p, bdist_p, _, params_p = cg.solve_geodesic_levenberg_marquardt(
                sym_basis,
                orbits,
                best_params,
                max_steps=40,
                stagnation_window=12,
                initial_damping=1e-2,
                geodesic_threshold=0.05,
                penalty_margin=max(pull_margin, 1e-6),
                penalty_weight=pen_w,
                require_interior=False,
                phase_label="PULL",
                verbose=False,
                local_minimum_stop=False,
            )
            if res_p < 1e-11 and bdist_p > best_bdist:
                best_params = params_p
                best_bdist = bdist_p
                best_res = res_p
            if best_bdist >= pull_margin and best_res < 1e-13:
                break

    # Polish pure moments with minimum-norm Gauss-Newton while keeping nodes inside.
    if best_bdist >= -INSIDE_TOL:
        pol_res, pol_params = cg.polish_minimum_norm_gauss_newton(
            sym_basis,
            orbits,
            best_params,
            max_steps=8,
            require_interior=(best_bdist > 1e-7),
        )
        pol_reps, _, _, _ = cg.decode_orbit_representatives(orbits, pol_params)
        pol_bdist = float(sym_basis.base_basis.boundary_distance(pol_reps))
        if pol_res <= best_res and pol_bdist >= -INSIDE_TOL:
            best_params = pol_params
            best_res = pol_res
            best_bdist = pol_bdist
    return best_res, best_bdist, best_params


def solve_candidate_orbits(
    sym_basis,
    orbits,
    initial_params,
    degree,
    max_steps,
    pull_margin,
    check_stratum=True,
):
    """Solve reduced orbit system for a PI full-symmetry rule. Returns (ok, res, bdist, params)."""
    if len(initial_params) < sym_basis.num_basis:
        return False, float("inf"), -1.0, initial_params
    if check_stratum and not cg.stratum_unknowns_suffice(sym_basis, orbits):
        return False, float("inf"), -1.0, initial_params

    margin_scale = 1.0 / float((degree + 1) ** 2)
    mom_res, bdist, _, params = cg.solve_geodesic_levenberg_marquardt(
        sym_basis,
        orbits,
        initial_params,
        max_steps=max_steps,
        stagnation_window=18,
        initial_damping=0.05,
        geodesic_threshold=0.05,
        penalty_margin=margin_scale,
        penalty_weight=1.0,
        require_interior=False,
        phase_label="ELIM",
        verbose=False,
        local_minimum_stop=True,
    )
    if mom_res > 1e-10:
        return False, mom_res, bdist, params

    # If residual is already small, pull strictly inside (if needed) and polish to machine precision.
    pol_res, pol_bdist, pol_params = pull_interior_and_polish(
        sym_basis, orbits, params, degree, pull_margin
    )
    if pol_res <= SOLVE_RES_TOL and pol_bdist >= -INSIDE_TOL:
        return True, pol_res, pol_bdist, pol_params
    return False, pol_res, pol_bdist, pol_params


def solve_homotopy_deletion(
    sym_basis,
    orbits,
    params,
    drop_idx,
    degree,
    homotopy_steps,
    max_steps,
    pull_margin,
):
    """Remove orbit drop_idx gradually by scaling its moment contribution to zero in K steps."""
    reduced_orbits, cur_params = make_unperturbed_reduced(orbits, params, {drop_idx})
    if len(cur_params) < sym_basis.num_basis:
        return False, None, None
    if not cg.stratum_unknowns_suffice(sym_basis, reduced_orbits):
        return False, None, None

    # Compute the exact invariant moment vector contributed by the orbit being removed.
    target_orbit = copy.deepcopy(orbits[drop_idx])
    slices = orbit_param_slices(orbits)
    c0, c1, w_idx = slices[drop_idx]
    if c1 > c0:
        target_orbit.subspace_coords = params[c0:c1].copy()
    target_orbit.weight_sqrt = abs(float(params[w_idx]))
    rep = target_orbit.representative_point()[None, :]
    phi = sym_basis.evaluate_values(rep)[:, 0]
    contrib = float(target_orbit.size) * (target_orbit.weight_sqrt ** 2) * phi

    shifted_basis = copy.copy(sym_basis)
    orig_moments = sym_basis.exact_moments.copy()
    margin_scale = 1.0 / float((degree + 1) ** 2)
    stage_steps = max(15, max_steps // 3)

    for step in range(1, homotopy_steps + 1):
        alpha = float(homotopy_steps - step) / float(homotopy_steps)
        shifted_basis.exact_moments = orig_moments - alpha * contrib
        mom_res, bdist, _, cur_params = cg.solve_geodesic_levenberg_marquardt(
            shifted_basis,
            reduced_orbits,
            cur_params,
            max_steps=max_steps if step == homotopy_steps else stage_steps,
            stagnation_window=14,
            initial_damping=0.02,
            geodesic_threshold=0.05,
            penalty_margin=margin_scale,
            penalty_weight=1.0,
            require_interior=False,
            phase_label=f"H{step}",
            verbose=False,
            local_minimum_stop=True,
        )
        if mom_res > 1e-8 or bdist < -0.1:
            return False, None, None

    pol_res, pol_bdist, pol_params = pull_interior_and_polish(
        sym_basis, reduced_orbits, cur_params, degree, pull_margin
    )
    if pol_res <= SOLVE_RES_TOL and pol_bdist >= -INSIDE_TOL:
        return True, reduced_orbits, pol_params
    return False, None, None


def sample_interior_in_subspace(domain, base_basis, orbit, rng, min_margin=0.03):
    """Sample a random strictly interior point inside orbit's stabilizer fixed subspace."""
    if orbit.spatial_dof == 0:
        return orbit.subspace_coords.copy()
    dim = len(orbit.subspace_origin)
    for _ in range(500):
        if domain in ("square", "cube"):
            pt = rng.uniform(-0.94, 0.94, size=dim)
        else:
            raw = rng.exponential(1.0, size=dim + 1)
            raw /= float(np.sum(raw))
            pt = raw[1:]
        xi = orbit.subspace_basis.T @ (pt - orbit.subspace_origin)
        proj = orbit.subspace_origin + orbit.subspace_basis @ xi
        if point_boundary_distance(base_basis, proj) >= min_margin:
            return xi
    return orbit.subspace_coords.copy()


def sample_alternative_stratum_orbit(domain, base_basis, group_transforms, orbit, rng, min_margin=0.03):
    """Sample a random interior orbit on an alternative stratum with equal DOF and size <= orbit.size."""
    if orbit.spatial_dof <= 0:
        return None
    rep = orbit.representative_point()
    candidates = []
    if domain == "square" and orbit.size == 4 and orbit.spatial_dof == 1:
        is_axis = min(abs(float(rep[0])), abs(float(rep[1]))) < 1e-6
        a = float(rng.uniform(0.06, 0.94))
        if is_axis:
            candidates.append(np.array([a, a], dtype=float))
        else:
            candidates.append(np.array([a, 0.0], dtype=float))
    elif domain == "tetra" and orbit.size == 6 and orbit.spatial_dof == 1:
        a = float(rng.uniform(0.04, 0.30))
        if abs(a - 0.25) < 0.02:
            a = 0.12
        candidates.append(np.array([a, a, 1.0 - 3.0 * a], dtype=float))
    elif domain == "cube" and orbit.spatial_dof == 1 and orbit.size in (8, 12):
        a = float(rng.uniform(0.06, 0.94))
        candidates.append(np.array([a, 0.0, 0.0], dtype=float))
        if orbit.size == 12:
            b = float(rng.uniform(0.06, 0.94))
            candidates.append(np.array([b, b, b], dtype=float))
    elif domain == "cube" and orbit.size == 24 and orbit.spatial_dof == 2:
        is_plane = float(np.min(np.abs(rep))) < 1e-6
        a = float(rng.uniform(0.06, 0.94))
        b = float(rng.uniform(0.06, 0.94))
        if abs(a - b) < 0.04:
            b = min(0.94, a + 0.15) if a < 0.75 else max(0.06, a - 0.15)
        if is_plane:
            candidates.append(np.array([a, a, b], dtype=float))
        else:
            candidates.append(np.array([0.0, a, b], dtype=float))
    if not candidates:
        return None
    pt = candidates[int(rng.integers(0, len(candidates)))]
    if point_boundary_distance(base_basis, pt) < min_margin:
        return None
    new_size, origin, basis, _ = cg.compute_orbit_subspace(pt, group_transforms, tol=1e-6)
    if new_size > orbit.size or int(basis.shape[1]) != orbit.spatial_dof:
        return None
    coords = basis.T @ (pt - origin)
    return cg.SymmetryOrbit(
        size=new_size,
        subspace_origin=origin,
        subspace_basis=basis,
        subspace_coords=coords,
        weight_sqrt=orbit.weight_sqrt,
        initial_point=pt.copy(),
    )


def reinsert_outer_orbits_and_solve(
    domain,
    degree,
    sym_basis,
    group_transforms,
    po_orbits,
    target_pts,
    reinsert_tries,
    max_steps,
    pull_margin,
    rng,
    t0,
    time_limit,
):
    """Remove exterior orbits from a PO rule, place them randomly inside, and re-solve for PI."""
    outer_idxs = [
        j
        for j, orb in enumerate(po_orbits)
        if point_boundary_distance(sym_basis.base_basis, orb.representative_point()) < -INSIDE_TOL
    ]
    if not outer_idxs:
        return False, 0, 0, None, None, None
    inner_ws = [
        orb.weight_sqrt
        for j, orb in enumerate(po_orbits)
        if j not in outer_idxs and orb.weight_sqrt > 0.0
    ]
    med_wsqrt = float(np.median(inner_ws)) if inner_ws else 0.05

    for trial in range(reinsert_tries):
        if time_limit > 0.0 and (time.perf_counter() - t0) >= time_limit:
            break
        cand_orbs = copy.deepcopy(po_orbits)
        for j in outer_idxs:
            alt_orb = None
            if trial % 4 == 3:
                alt_orb = sample_alternative_stratum_orbit(
                    domain, sym_basis.base_basis, group_transforms, cand_orbs[j], rng, min_margin=0.03
                )
            if alt_orb is not None:
                cand_orbs[j] = alt_orb
            else:
                cand_orbs[j].subspace_coords = sample_interior_in_subspace(
                    domain, sym_basis.base_basis, cand_orbs[j], rng, min_margin=0.03
                )
            if trial % 2 == 0:
                cand_orbs[j].weight_sqrt = max(cand_orbs[j].weight_sqrt, 0.25 * med_wsqrt)
            else:
                cand_orbs[j].weight_sqrt = med_wsqrt * float(rng.uniform(0.3, 1.3))
        q_re = cg.pack_orbit_parameters(cand_orbs)
        ok_re, _, _, p_sol = solve_candidate_orbits(
            sym_basis,
            cand_orbs,
            q_re,
            degree,
            max_steps=max_steps,
            pull_margin=pull_margin,
        )
        if not ok_re and trial % 3 == 2:
            res_f2, bdist_f2, _, p_f2 = cg.solve_geodesic_levenberg_marquardt(
                sym_basis,
                cand_orbs,
                q_re,
                max_steps=max_steps,
                stagnation_window=18,
                initial_damping=0.05,
                geodesic_threshold=0.05,
                penalty_margin=None,
                penalty_weight=0.0,
                require_interior=False,
                phase_label="REFREE",
                verbose=False,
                local_minimum_stop=True,
            )
            if res_f2 <= 1e-10 and bdist_f2 >= -1e-3:
                pol_r2, pol_b2, pol_p2 = pull_interior_and_polish(
                    sym_basis, cand_orbs, p_f2, degree, pull_margin
                )
                if pol_r2 <= SOLVE_RES_TOL and pol_b2 >= -INSIDE_TOL:
                    ok_re = True
                    p_sol = pol_p2
        if ok_re:
            valid, clean_orbits, clean_params, metrics = cleanup_and_verify(
                domain, degree, sym_basis, group_transforms, cand_orbs, p_sol, pull_margin
            )
            if valid and metrics["points"] < target_pts:
                return True, trial + 1, len(outer_idxs), clean_orbits, clean_params, metrics
    return False, 0, len(outer_idxs), None, None, None


def try_free_and_reinsert_fallback(
    domain,
    degree,
    sym_basis,
    group_transforms,
    candidates,
    po_cache,
    target_pts,
    budget,
    reinsert_outer,
    max_steps,
    pull_margin,
    rng,
    t0,
    time_limit,
):
    """Try unconstrained LM and random interior reinsertion of outer orbits when PI moves stall."""
    for move_label, saved_pts, cached_orbits, cached_params in po_cache:
        if time_limit > 0.0 and (time.perf_counter() - t0) >= time_limit:
            return False, None, None, 0, None, None, None
        po_orbs = clone_orbits_with_params(cached_orbits, cached_params)
        ok_re, try_idx, n_outer, clean_orbits, clean_params, metrics = reinsert_outer_orbits_and_solve(
            domain,
            degree,
            sym_basis,
            group_transforms,
            po_orbs,
            target_pts,
            reinsert_outer,
            max_steps,
            pull_margin,
            rng,
            t0,
            time_limit,
        )
        if ok_re:
            lbl = f"reinsert {move_label} (outer={n_outer}, try={try_idx})"
            return True, "reinsert", lbl, saved_pts, clean_orbits, clean_params, metrics

    for cand_pos in range(budget):
        if time_limit > 0.0 and (time.perf_counter() - t0) >= time_limit:
            break
        _, _, move_label, _, saved_pts, _, reduced_orbits, trial_params = candidates[cand_pos]
        if len(trial_params) < sym_basis.num_basis:
            continue
        if not cg.stratum_unknowns_suffice(sym_basis, reduced_orbits):
            continue
        res_f, bdist_f, _, p_free = cg.solve_geodesic_levenberg_marquardt(
            sym_basis,
            reduced_orbits,
            trial_params,
            max_steps=max_steps,
            stagnation_window=18,
            initial_damping=0.05,
            geodesic_threshold=0.05,
            penalty_margin=None,
            penalty_weight=0.0,
            require_interior=False,
            phase_label="FREE",
            verbose=False,
            local_minimum_stop=True,
        )
        if res_f > 1e-10:
            continue
        if bdist_f >= -1e-3:
            pol_res, pol_bdist, pol_params = pull_interior_and_polish(
                sym_basis, reduced_orbits, p_free, degree, pull_margin
            )
            if pol_res <= SOLVE_RES_TOL and pol_bdist >= -INSIDE_TOL:
                valid, clean_orbits, clean_params, metrics = cleanup_and_verify(
                    domain, degree, sym_basis, group_transforms, reduced_orbits, pol_params, pull_margin
                )
                if valid and metrics["points"] < target_pts:
                    lbl = f"free-pi {move_label}"
                    return True, "free-pi", lbl, saved_pts, clean_orbits, clean_params, metrics
        if bdist_f < -INSIDE_TOL:
            po_orbs = clone_orbits_with_params(reduced_orbits, p_free)
            ok_re, try_idx, n_outer, clean_orbits, clean_params, metrics = reinsert_outer_orbits_and_solve(
                domain,
                degree,
                sym_basis,
                group_transforms,
                po_orbs,
                target_pts,
                reinsert_outer,
                max_steps,
                pull_margin,
                rng,
                t0,
                time_limit,
            )
            if ok_re:
                lbl = f"reinsert {move_label} (outer={n_outer}, try={try_idx})"
                return True, "reinsert", lbl, saved_pts, clean_orbits, clean_params, metrics
    return False, None, None, 0, None, None, None


def cleanup_and_verify(domain, degree, sym_basis, group_transforms, orbits, params, pull_margin):
    """Expand, prune vanishing weights, merge collapsed orbits, re-polish, and verify rule."""
    updated = clone_orbits_with_params(orbits, params)
    nodes, prob_weights = cg.expand_orbits_to_nodes(updated, group_transforms)
    clean_nodes, clean_prob = deduplicate_weighted_nodes(nodes, prob_weights, tol=MERGE_TOL)
    if len(clean_nodes) == 0:
        return False, None, None, None

    needs_repolish = (len(clean_nodes) != len(nodes))
    if needs_repolish:
        try:
            updated = cluster_weighted_orbits(clean_nodes, clean_prob, group_transforms, tol=1e-6)
        except ValueError:
            return False, None, None, None
        new_params = cg.pack_orbit_parameters(updated)
        ok, _, _, new_params = solve_candidate_orbits(
            sym_basis,
            updated,
            new_params,
            degree,
            max_steps=50,
            pull_margin=pull_margin,
            check_stratum=False,
        )
        if not ok:
            return False, None, None, None
        updated = clone_orbits_with_params(updated, new_params)
        params = new_params
        nodes, prob_weights = cg.expand_orbits_to_nodes(updated, group_transforms)
        clean_nodes, clean_prob = deduplicate_weighted_nodes(nodes, prob_weights, tol=MERGE_TOL)
        if len(clean_nodes) != len(nodes):
            return False, None, None, None
    else:
        params = cg.pack_orbit_parameters(updated)

    _, _, _, vol = DOMAIN_SPECS[domain]
    atlas_weights = prob_weights * vol
    min_w = float(np.min(atlas_weights))
    if min_w <= 0.0:
        return False, None, None, None
    marg = float(build_atlas.margin(domain, nodes))
    if marg < -INSIDE_TOL:
        return False, None, None, None
    monom_res = float(build_atlas.moment_residual(domain, degree, nodes, atlas_weights))
    if monom_res > MONOMIAL_TOL:
        return False, None, None, None
    sym_key = asym.rule_symmetry_key(
        {"domain": domain, "nodes": nodes.tolist(), "weights": atlas_weights.tolist()}
    )
    if sym_key != "full":
        return False, None, None, None
    metrics = {
        "points": int(len(nodes)),
        "monom_res": monom_res,
        "margin": marg,
        "min_w": min_w,
        "nodes": nodes,
        "weights": atlas_weights,
    }
    return True, updated, params, metrics


def try_batch_removal(
    domain,
    degree,
    sym_basis,
    group_transforms,
    orbits,
    params,
    del_candidates,
    scale,
    null_basis,
    slices,
    reps,
    batch_max,
    max_steps,
    pull_margin,
):
    """Attempt simultaneous removal of multiple low-score orbits when surplus is large."""
    null_dim = null_basis.shape[1]
    max_k = min(batch_max, len(del_candidates), max(2, null_dim // 6))
    k = max_k
    while k >= 2:
        chosen = del_candidates[:k]
        drop_set = {item[3] for item in chosen}
        w_indices = [slices[item[3]][2] for item in chosen]
        sub_null = null_basis[w_indices, :]
        rhs = -np.ones(len(w_indices), dtype=float)
        coeffs, _, _, _ = np.linalg.lstsq(sub_null, rhs, rcond=1e-10)
        dz = null_basis @ coeffs
        # Damp large simultaneous steps so predicted nodes stay inside the domain.
        dz_norm = float(np.linalg.norm(dz))
        if dz_norm > 4.0 * math.sqrt(float(k)):
            dz = dz * (4.0 * math.sqrt(float(k)) / dz_norm)
        reduced_orbits, trial_params, _ = build_reduced_trial(
            sym_basis, orbits, params, scale, slices, reps, drop_set, dz
        )
        ok, _, _, sol_params = solve_candidate_orbits(
            sym_basis,
            reduced_orbits,
            trial_params,
            degree,
            max_steps=max_steps,
            pull_margin=pull_margin,
        )
        if ok:
            valid, clean_orbits, clean_params, metrics = cleanup_and_verify(
                domain, degree, sym_basis, group_transforms, reduced_orbits, sol_params, pull_margin
            )
            if valid and metrics["points"] < total_points(orbits):
                return True, k, clean_orbits, clean_params, metrics
        k //= 2
    return False, 0, None, None, None


def eliminate_orbits(
    domain,
    degree,
    start_nodes,
    start_weights,
    order="efficiency",
    moves="delete",
    seed=0,
    jitter=0.0,
    tries=12,
    batch_max=16,
    homotopy_steps=6,
    reinsert_outer=0,
    max_steps=80,
    pull_margin=1e-6,
    time_limit=300.0,
    max_removals=0,
    verbose=True,
):
    """Run chained full-symmetry orbit removal/demotion/center-swap and return (history, best_metrics, hit_time_limit)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    _, _, _, vol = DOMAIN_SPECS[domain]
    group_transforms, sym_basis = build_basis_and_group(domain, degree)
    orbits = cluster_weighted_orbits(start_nodes, start_weights / vol, group_transforms, tol=1e-6)
    params = cg.pack_orbit_parameters(orbits)
    init_res = float(np.linalg.norm(cg.evaluate_moment_residual(sym_basis, orbits, params)))
    if init_res > 1e-9:
        raise ValueError(
            f"Starting rule residual {init_res:.3e} is too large for {domain} degree {degree}"
        )

    start_pts = total_points(orbits)
    m_inv = sym_basis.num_basis
    if verbose:
        print(
            f"Start: {domain} deg={degree} N={start_pts} orbits={len(orbits)} "
            f"unk={len(params)} M={m_inv} surplus={len(params) - m_inv} "
            f"moves={moves} init_res={init_res:.2e}",
            flush=True,
        )

    best_metrics = None
    history = []
    step_num = 0
    hit_time_limit = False

    while True:
        if max_removals > 0 and len(history) >= max_removals:
            break
        elapsed = time.perf_counter() - t0
        if time_limit > 0.0 and elapsed >= time_limit:
            hit_time_limit = True
            if verbose:
                print(f"Time limit {time_limit:.1f}s reached at N={total_points(orbits)}", flush=True)
            break
        surplus = len(params) - m_inv
        if surplus <= 0:
            break

        del_candidates, scale, null_basis, slices, reps, j_scaled = rank_single_deletions(
            sym_basis, orbits, params, order, rng, jitter=jitter
        )

        step_num += 1
        progressed = False

        # Try batch deletion first when surplus is large.
        if batch_max > 1 and surplus >= 24 and len(del_candidates) >= 4:
            ok_b, k_removed, new_orbits, new_params, metrics = try_batch_removal(
                domain,
                degree,
                sym_basis,
                group_transforms,
                orbits,
                params,
                del_candidates,
                scale,
                null_basis,
                slices,
                reps,
                batch_max,
                max_steps,
                pull_margin,
            )
            if ok_b:
                prev_pts = total_points(orbits)
                orbits = new_orbits
                params = new_params
                best_metrics = metrics
                history.append(("batch", k_removed, prev_pts, metrics["points"]))
                if verbose:
                    print(
                        f"  step {step_num:3d} [batch {k_removed:2d}]: {prev_pts} -> {metrics['points']} "
                        f"(unk={len(params)}, surplus={len(params) - m_inv}, "
                        f"res={metrics['monom_res']:.2e}, marg={metrics['margin']:.2e}, "
                        f"t={time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
                progressed = True

        if progressed:
            continue

        if moves == "all":
            extra_moves = rank_demotions_and_center_swaps(
                domain,
                sym_basis,
                group_transforms,
                orbits,
                params,
                scale,
                null_basis,
                slices,
                reps,
                j_scaled,
                order,
                rng,
                jitter=jitter,
            )
            candidates = list(del_candidates) + extra_moves
            candidates.sort(key=lambda item: item[0])
        else:
            candidates = del_candidates

        if not candidates:
            break

        # Ranked single moves (deletions, and when moves=='all', orbit demotions & center swaps).
        budget = min(tries, len(candidates))
        po_cache = []
        for cand_pos in range(budget):
            if time_limit > 0.0 and (time.perf_counter() - t0) >= time_limit:
                break
            _, move_kind, move_label, drop_idx, saved_pts, score, reduced_orbits, trial_params = candidates[cand_pos]
            ok, res_c, bdist_c, sol_params = solve_candidate_orbits(
                sym_basis,
                reduced_orbits,
                trial_params,
                degree,
                max_steps=max_steps,
                pull_margin=pull_margin,
            )
            if (not ok) and reinsert_outer > 0 and res_c <= 1e-10 and bdist_c < -INSIDE_TOL:
                po_cache.append((move_label, saved_pts, reduced_orbits, sol_params))
            if (not ok) and move_kind == "del" and score > 2.0:
                fb_orbits, fb_params = make_unperturbed_reduced(orbits, params, {drop_idx})
                ok, res_c2, bdist_c2, sol_params = solve_candidate_orbits(
                    sym_basis,
                    fb_orbits,
                    fb_params,
                    degree,
                    max_steps=max_steps,
                    pull_margin=pull_margin,
                )
                if ok:
                    reduced_orbits = fb_orbits
                elif reinsert_outer > 0 and res_c2 <= 1e-10 and bdist_c2 < -INSIDE_TOL:
                    po_cache.append((move_label, saved_pts, fb_orbits, sol_params))
            if ok:
                valid, clean_orbits, clean_params, metrics = cleanup_and_verify(
                    domain, degree, sym_basis, group_transforms, reduced_orbits, sol_params, pull_margin
                )
                if valid and metrics["points"] < total_points(orbits):
                    prev_pts = total_points(orbits)
                    orbits = clean_orbits
                    params = clean_params
                    best_metrics = metrics
                    history.append((move_kind, saved_pts, prev_pts, metrics["points"]))
                    if verbose:
                        print(
                            f"  step {step_num:3d} [{move_label}, try {cand_pos + 1}/{budget}]: "
                            f"{prev_pts} -> {metrics['points']} "
                            f"(unk={len(params)}, surplus={len(params) - m_inv}, "
                            f"res={metrics['monom_res']:.2e}, marg={metrics['margin']:.2e}, "
                            f"t={time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
                    progressed = True
                    break

        if progressed:
            continue

        # Weight-continuation homotopy fallback on the top deletion candidates.
        if homotopy_steps > 0 and del_candidates:
            hom_budget = min(4, len(del_candidates))
            for cand_pos in range(hom_budget):
                if time_limit > 0.0 and (time.perf_counter() - t0) >= time_limit:
                    break
                _, _, _, drop_idx, orb_size, _, _, _ = del_candidates[cand_pos]
                ok_h, hom_orbits, hom_params = solve_homotopy_deletion(
                    sym_basis,
                    orbits,
                    params,
                    drop_idx,
                    degree,
                    homotopy_steps=homotopy_steps,
                    max_steps=max_steps,
                    pull_margin=pull_margin,
                )
                if ok_h:
                    valid, clean_orbits, clean_params, metrics = cleanup_and_verify(
                        domain, degree, sym_basis, group_transforms, hom_orbits, hom_params, pull_margin
                    )
                    if valid and metrics["points"] < total_points(orbits):
                        prev_pts = total_points(orbits)
                        orbits = clean_orbits
                        params = clean_params
                        best_metrics = metrics
                        history.append(("homotopy", orb_size, prev_pts, metrics["points"]))
                        if verbose:
                            print(
                                f"  step {step_num:3d} [homotopy -{orb_size:2d}, try {cand_pos + 1}/{hom_budget}]: "
                                f"{prev_pts} -> {metrics['points']} "
                                f"(unk={len(params)}, surplus={len(params) - m_inv}, "
                                f"res={metrics['monom_res']:.2e}, marg={metrics['margin']:.2e}, "
                                f"t={time.perf_counter() - t0:.1f}s)",
                                flush=True,
                            )
                        progressed = True
                        break

        if progressed:
            continue

        # Unconstrained-LM and outer-orbit random interior reinsertion fallback when PI moves stall.
        if reinsert_outer > 0:
            ok_r, r_kind, r_label, r_saved, clean_orbits, clean_params, metrics = try_free_and_reinsert_fallback(
                domain,
                degree,
                sym_basis,
                group_transforms,
                candidates,
                po_cache,
                total_points(orbits),
                budget,
                reinsert_outer,
                max_steps,
                pull_margin,
                rng,
                t0,
                time_limit,
            )
            if ok_r:
                prev_pts = total_points(orbits)
                orbits = clean_orbits
                params = clean_params
                best_metrics = metrics
                history.append((r_kind, r_saved, prev_pts, metrics["points"]))
                if verbose:
                    print(
                        f"  step {step_num:3d} [{r_label}]: "
                        f"{prev_pts} -> {metrics['points']} "
                        f"(unk={len(params)}, surplus={len(params) - m_inv}, "
                        f"res={metrics['monom_res']:.2e}, marg={metrics['margin']:.2e}, "
                        f"t={time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
                progressed = True

        if not progressed:
            break

    return history, best_metrics, hit_time_limit


def make_rule_id(domain, degree, points, tag):
    """Build standard Atlas rule ID CA-<dom>-<deg 2+ digits>-<points>-PI-<tag>."""
    _, _, dom_sym, _ = DOMAIN_SPECS[domain]
    return f"CA-{dom_sym}-{degree:02d}-{points}-PI-{tag}"


def build_rule_dict(
    start_rule,
    domain,
    degree,
    family,
    tag,
    author,
    metrics,
    history,
    seed,
    command,
):
    """Assemble Atlas rule dictionary for the orbit-removed full-symmetry rule."""
    _, dim, _, _ = DOMAIN_SPECS[domain]
    pts = metrics["points"]
    rid = make_rule_id(domain, degree, pts, tag)
    start_id = start_rule.get("id", "unknown")
    start_pts = int(start_rule["points"])
    used_demote_or_swap = any(step[0] in ("demote", "swap-center") for step in history)
    used_reinsert = any(step[0] in ("free-pi", "reinsert") for step in history)
    parts_desc = ["nullspace-ranked orbit deletion"]
    if used_demote_or_swap:
        parts_desc.extend(["stratum demotion", "center swaps"])
    if used_reinsert:
        parts_desc.append("outer-orbit interior reinsertion")
    move_desc = ", ".join(parts_desc)
    new_method = (
        f"Full-symmetry orbit reduction from {start_id} ({start_pts} -> {pts} nodes "
        f"in {len(history)} step(s)) using {move_desc} and "
        f"geodesic-accelerated Levenberg-Marquardt (code/minimal_sym_elim.py)."
    )
    old_method = (start_rule.get("method") or "").strip()
    if old_method:
        method = f"{new_method} {old_method}"
    else:
        method = new_method
    old_repro = start_rule.get("reproduce")
    old_cmd = ""
    old_seed = None
    if isinstance(old_repro, dict):
        old_cmd = (old_repro.get("command") or "").strip()
        old_seed = old_repro.get("seed")
    if old_cmd:
        full_command = f"{old_cmd} && {command}"
    else:
        full_command = command
    if old_seed is not None:
        if isinstance(old_seed, list):
            combined_seed = list(old_seed) + [seed]
        else:
            combined_seed = [old_seed, seed]
    else:
        combined_seed = seed
    return {
        "id": rid,
        "family": family,
        "domain": domain,
        "dimension": dim,
        "degree": degree,
        "points": pts,
        "quality": "PI",
        "symmetry": "full",
        "origin": "found",
        "author": author,
        "status": "proposed",
        "method": method,
        "reproduce": {
            "script": "code/minimal_sym_elim.py",
            "seed": combined_seed,
            "command": full_command,
        },
        "residual_reported": metrics["monom_res"],
        "nodes": metrics["nodes"].tolist(),
        "weights": metrics["weights"].tolist(),
    }


def format_replay_command(args, start_path, max_removals_override=0):
    """Format reproducible command string relative to repository root."""
    try:
        rel_start = str(Path(start_path).resolve().relative_to(ROOT))
    except ValueError:
        rel_start = str(start_path)
    parts = [
        "OPENBLAS_NUM_THREADS=1",
        "python",
        "code/minimal_sym_elim.py",
        rel_start,
        "--degree",
        str(args.degree),
        "--out",
        "results",
        "--order",
        args.order,
        "--seed",
        str(args.seed),
    ]
    if args.moves != "delete":
        parts.extend(["--moves", args.moves])
    if args.jitter > 0.0:
        parts.extend(["--jitter", str(args.jitter)])
    if args.tries != 12:
        parts.extend(["--tries", str(args.tries)])
    if args.batch != 16:
        parts.extend(["--batch", str(args.batch)])
    if args.homotopy != 6:
        parts.extend(["--homotopy", str(args.homotopy)])
    if args.reinsert_outer > 0:
        parts.extend(["--reinsert-outer", str(args.reinsert_outer)])
    if args.max_steps != 80:
        parts.extend(["--max-steps", str(args.max_steps)])
    if args.pull_margin != 1e-6:
        parts.extend(["--pull-margin", str(args.pull_margin)])
    cap = max_removals_override if max_removals_override > 0 else args.max_removals
    if cap > 0:
        parts.extend(["--max-removals", str(cap), "--time-limit", "0"])
    return " ".join(shlex.quote(p) if "=" not in p else p for p in parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("start_rule", help="Path to a starting rule JSON from rules/fully_symmetric/")
    parser.add_argument("--degree", type=int, default=None, help="Target degree (default: start rule degree)")
    parser.add_argument("--out", required=True, help="Output directory or .json file path")
    parser.add_argument("--family", default="minimal_fully_symmetric", help="Target rule family ID")
    parser.add_argument("--tag", default="MSYM", help="Rule ID family tag")
    parser.add_argument("--author", default="Gemini (AI-assisted)", help="Author metadata")
    parser.add_argument(
        "--order",
        choices=("efficiency", "linear", "size", "yield"),
        default="efficiency",
        help="Candidate move ordering",
    )
    parser.add_argument(
        "--moves",
        choices=("delete", "all"),
        default="delete",
        help="Allowed moves: delete (pure orbit removals) or all (add stratum demotions and center swaps)",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility")
    parser.add_argument("--jitter", type=float, default=0.0, help="Log-normal jitter on candidate scores")
    parser.add_argument("--tries", type=int, default=12, help="Max single-orbit deletion tries per step")
    parser.add_argument("--batch", type=int, default=16, help="Max orbits removed simultaneously in one batch")
    parser.add_argument("--homotopy", type=int, default=6, help="Weight-continuation steps when direct drops stall")
    parser.add_argument(
        "--reinsert-outer",
        type=int,
        default=0,
        help="When PI moves stall with surplus, try free LM and up to K random interior reinsertions of exterior PO orbits",
    )
    parser.add_argument("--max-steps", type=int, default=80, help="Max LM iterations per candidate solve")
    parser.add_argument("--pull-margin", type=float, default=1e-6, help="Target interior boundary distance")
    parser.add_argument("--time-limit", type=float, default=300.0, help="Wall-clock budget in seconds (0 = unlimited)")
    parser.add_argument("--max-removals", type=int, default=0, help="Stop after this many removal steps (0 = unlimited)")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args(argv)

    start_path = Path(args.start_rule)
    start_rule = load_rule(start_path)
    domain = start_rule["domain"]
    start_degree = int(start_rule["degree"])
    if args.degree is None:
        args.degree = start_degree
    if args.degree < 1 or args.degree > start_degree:
        raise ValueError(f"Target degree {args.degree} must be in 1..{start_degree}")

    start_nodes = np.asarray(start_rule["nodes"], dtype=float)
    start_weights = np.asarray(start_rule["weights"], dtype=float)
    history, best_metrics, hit_time_limit = eliminate_orbits(
        domain=domain,
        degree=args.degree,
        start_nodes=start_nodes,
        start_weights=start_weights,
        order=args.order,
        moves=args.moves,
        seed=args.seed,
        jitter=args.jitter,
        tries=args.tries,
        batch_max=args.batch,
        homotopy_steps=args.homotopy,
        reinsert_outer=args.reinsert_outer,
        max_steps=args.max_steps,
        pull_margin=args.pull_margin,
        time_limit=args.time_limit,
        max_removals=args.max_removals,
        verbose=not args.quiet,
    )

    if best_metrics is None or best_metrics["points"] >= len(start_nodes):
        if not args.quiet:
            print(f"No orbit removal reduced {start_rule['id']} ({len(start_nodes)} nodes).", flush=True)
        return 1

    cap = len(history) if hit_time_limit else 0
    command = format_replay_command(args, start_path, max_removals_override=cap)
    rule_dict = build_rule_dict(
        start_rule=start_rule,
        domain=domain,
        degree=args.degree,
        family=args.family,
        tag=args.tag,
        author=args.author,
        metrics=best_metrics,
        history=history,
        seed=args.seed,
        command=command,
    )
    out_path = Path(args.out)
    if out_path.suffix == ".json":
        out_path.parent.mkdir(parents=True, exist_ok=True)
        target_file = out_path
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        target_file = out_path / (rule_dict["id"] + ".json")
    write_rule(target_file, rule_dict)
    if not args.quiet:
        print(
            f"Saved {target_file} ({len(start_nodes)} -> {best_metrics['points']} nodes, "
            f"res={best_metrics['monom_res']:.2e}, marg={best_metrics['margin']:.2e})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
