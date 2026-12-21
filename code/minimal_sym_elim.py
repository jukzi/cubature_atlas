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
    7. After every accepted step, prune vanishing-weight orbits, merge any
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
    return scale, null_basis, slices, reps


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


def rank_single_deletions(sym_basis, orbits, params, order, rng, jitter=0.0):
    """Rank all feasible single-orbit removals using the scaled Jacobian nullspace."""
    scale, null_basis, slices, reps = compute_scaled_nullspace(sym_basis, orbits, params)
    null_dim = null_basis.shape[1]
    if null_dim <= 0:
        return [], scale, null_basis, slices, reps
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
        if order == "linear":
            sort_key = (score, -orbit.size, idx)
        elif order == "size":
            sort_key = (-orbit.size, score, idx)
        else:
            sort_key = (score / float(orbit.size), score, idx)
        candidates.append((sort_key, idx, orbit.size, score, reduced_orbits, trial_params))
    candidates.sort(key=lambda item: item[0])
    return candidates, scale, null_basis, slices, reps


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
    candidates,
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
    max_k = min(batch_max, len(candidates), max(2, null_dim // 6))
    k = max_k
    while k >= 2:
        chosen = candidates[:k]
        drop_set = {item[1] for item in chosen}
        w_indices = [slices[item[1]][2] for item in chosen]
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
    seed=0,
    jitter=0.0,
    tries=12,
    batch_max=16,
    homotopy_steps=6,
    max_steps=80,
    pull_margin=1e-6,
    time_limit=300.0,
    max_removals=0,
    verbose=True,
):
    """Run chained full-symmetry orbit removal and return (history, best_metrics, hit_time_limit)."""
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
            f"init_res={init_res:.2e}",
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

        candidates, scale, null_basis, slices, reps = rank_single_deletions(
            sym_basis, orbits, params, order, rng, jitter=jitter
        )
        if not candidates:
            break

        step_num += 1
        progressed = False

        # Try batch removal first when surplus is large.
        if batch_max > 1 and surplus >= 24 and len(candidates) >= 4:
            ok_b, k_removed, new_orbits, new_params, metrics = try_batch_removal(
                domain,
                degree,
                sym_basis,
                group_transforms,
                orbits,
                params,
                candidates,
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

        # Single-orbit removal in ranked order.
        budget = min(tries, len(candidates))
        for cand_pos in range(budget):
            if time_limit > 0.0 and (time.perf_counter() - t0) >= time_limit:
                break
            _, drop_idx, orb_size, score, reduced_orbits, trial_params = candidates[cand_pos]
            ok, _, _, sol_params = solve_candidate_orbits(
                sym_basis,
                reduced_orbits,
                trial_params,
                degree,
                max_steps=max_steps,
                pull_margin=pull_margin,
            )
            if (not ok) and score > 2.0:
                fb_orbits, fb_params = make_unperturbed_reduced(orbits, params, {drop_idx})
                ok, _, _, sol_params = solve_candidate_orbits(
                    sym_basis,
                    fb_orbits,
                    fb_params,
                    degree,
                    max_steps=max_steps,
                    pull_margin=pull_margin,
                )
                if ok:
                    reduced_orbits = fb_orbits
            if ok:
                valid, clean_orbits, clean_params, metrics = cleanup_and_verify(
                    domain, degree, sym_basis, group_transforms, reduced_orbits, sol_params, pull_margin
                )
                if valid and metrics["points"] < total_points(orbits):
                    prev_pts = total_points(orbits)
                    orbits = clean_orbits
                    params = clean_params
                    best_metrics = metrics
                    history.append(("single", orb_size, prev_pts, metrics["points"]))
                    if verbose:
                        print(
                            f"  step {step_num:3d} [drop -{orb_size:2d}, try {cand_pos + 1}/{budget}]: "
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

        # Weight-continuation homotopy fallback on the top candidates.
        if homotopy_steps > 0:
            hom_budget = min(4, len(candidates))
            for cand_pos in range(hom_budget):
                if time_limit > 0.0 and (time.perf_counter() - t0) >= time_limit:
                    break
                _, drop_idx, orb_size, _, _, _ = candidates[cand_pos]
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
    new_method = (
        f"Full-symmetry orbit removal from {start_id} ({start_pts} -> {pts} nodes "
        f"in {len(history)} step(s)) using nullspace-ranked orbit deletion and "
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
    if args.jitter > 0.0:
        parts.extend(["--jitter", str(args.jitter)])
    if args.tries != 12:
        parts.extend(["--tries", str(args.tries)])
    if args.batch != 16:
        parts.extend(["--batch", str(args.batch)])
    if args.homotopy != 6:
        parts.extend(["--homotopy", str(args.homotopy)])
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
        choices=("efficiency", "linear", "size"),
        default="efficiency",
        help="Candidate deletion ordering",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility")
    parser.add_argument("--jitter", type=float, default=0.0, help="Log-normal jitter on candidate scores")
    parser.add_argument("--tries", type=int, default=12, help="Max single-orbit deletion tries per step")
    parser.add_argument("--batch", type=int, default=16, help="Max orbits removed simultaneously in one batch")
    parser.add_argument("--homotopy", type=int, default=6, help="Weight-continuation steps when direct drops stall")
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
        seed=args.seed,
        jitter=args.jitter,
        tries=args.tries,
        batch_max=args.batch,
        homotopy_steps=args.homotopy,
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
