# Minimal Point Count for Degree n — PI (`minimal_pointcount_for_degree_n_PI`)

| Property | Value |
|---|---|
| **Family ID** | `minimal_pointcount_for_degree_n_PI` |
| **Tag** | `MPC` |
| **Role** | `pi` (primary atlas PI family; unique in the repository) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain; boundary counts as inside) |
| **Symmetry** | Unconstrained (any symmetry group, including `none`) |
| **Domains** | `interval/`, `triangle/`, `square/`, `tetra/`, `cube/`, `pyramid/` |

## Goal

This family stores the smallest-known positive-interior (`PI`) cubature rules produced by the Cubature Atlas searches across the following reference domains:

- `interval` (`C1`): `[-1, 1]` (volume `2`)
- `triangle` (`T2`): `(0, 0), (1, 0), (0, 1)` (area `1/2`)
- `square` (`C2`): `[-1, 1]^2` (area `4`)
- `tetra` (`T3`): `(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)` (volume `1/6`)
- `cube` (`C3`): `[-1, 1]^3` (volume `8`)
- `pyramid` (`P3`): `0 ≤ z ≤ 1` and `max(abs(x), abs(y)) ≤ 1 − z` (volume `4/3`, centroid `(0, 0, 1/4)`)

Every rule integrates all polynomials up to its stored `degree` with positive weights and all nodes inside the closed domain, and carries a computer-assisted interval proof (`<id>.proof`). Among rules of the same domain, degree, and node count, higher symmetry, larger weights, or a larger distance of the nodes to the boundary are preferred.

## Origin

- **Interval (`interval/`)**: Gauss–Legendre rules, which are provably minimal in one dimension.
- **Multidimensional domains (`triangle/`, `square/`, `tetra/`, `cube/`, `pyramid/`)**: Produced by the atlas's numerical search programs (plus a few low-degree rules matching exact/classical constructions), using deterministic equilibrium/lattice/shell starts, symmetric orbit searches, cannonball packings, geodesic-accelerated Levenberg–Marquardt optimization, variable projection, and node/orbit elimination.
- Rules proposed via pull requests have the L2 norm of their weights minimized (`tools/minimize_l2.py`) and are rigorously certified with interval arithmetic (`tools/verify_rigorous.py --strict`) by CI (`.github/workflows/rigorous.yml`).

## Generating and Reproducing Rules

Each found rule stores its exact replay script, seed, and command in its JSON `reproduce` field (see `code/README.md` for full program descriptions):

- **Unrestricted compiled variable projection**: `code/generate_polyquad_wv_free.py` and the standalone GPL `code/polyquad_wv_free.py`: full orthogonal-polynomial basis, independent point coordinates, analytical Jacobian and compiled damped LM. Supports parent node deletion and random starts; see [documentation](../../code/POLYQUAD_WV_FREE.md).
- **Generic multi-domain solver**: `code/cubature_generic.py` (supports `simplex` and `cube` in arbitrary dimension, symmetry groups, `--single-start`, and `--weights varpro|joint`).
- **Triangle**: `code/tri_search.py`, `code/shell_c3_bary.py`, `code/triangle_ring_start.py`, `code/triangle_ring_lattice_start.py`, `code/triangle_honeycomb_start.py`, `code/triangle_row_tensor_start.py`, `code/triangle_orbit_swap.py`, `code/triangle_orbit_elim.py`, `code/asym_remove_node.py`.
- **Square**: `code/square_cheb_c4.py`, `code/square_c4_elim.py`, `code/square_elim.py`, `code/square_lattice_start.py`, `code/square_counting_value.py`, `code/square_soft_mode_search.py`, `code/square_shell_record.py`, `code/square_weight_continuation.py`.
- **Tetrahedron**: `code/tetra_shell_start.py`, `code/tetra_bcc_s4.py`, `code/tetra_orbit_chain.py`, `code/tetra_s4_elim_chain.py`, `code/tetra_block_elim.py`, `code/simplex_cubature.py`, `code/cannonball_start.py`, `code/cannon_tetra.py`, `code/combo_search.py`, `code/sym_elim.py`, and GPU solver `code_gpu/tetra_orbit_chain_gpu.py`.
- **Cube**: `code/cubature_search.py`, `code/cube_cheb_s6.py`, `code/cube_cheb_td.py`, `code/cannon_cube.py`, `code/orbit_structure_search.py`, `code/reproduce_cube_warm_start.py`, and GPU solvers `code_gpu/cube_cheb_s6_gpu.py`, `code_gpu/cube_cheb_td_gpu.py`.
- **Automated workflows**: `tools/auto_search.py` (cube) and `tools/auto_cannonball.py` (tetrahedron).

### File Layout and Verification

Place each rule in its domain subdirectory as:

```text
rules/minimal_pointcount_for_degree_n_PI/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-MPC[-a].json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../DEVELOPMENT.md#rule-files) (with `family: "minimal_pointcount_for_degree_n_PI"`, `quality: "PI"`, and `reproduce` for newly found rules). On pull requests, propose only the rule JSON; CI runs the fast numerical check, weight L2 minimization, and interval proof automatically. To check locally:

```bash
python tools/build_atlas.py --base origin/main --changed --numerical-only
```
