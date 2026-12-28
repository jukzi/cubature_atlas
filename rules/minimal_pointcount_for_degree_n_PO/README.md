# Best PO Rules (Minimum Point Count for Degree n) (`minimal_pointcount_for_degree_n_PO`)

| Property | Value |
|---|---|
| **Family ID** | `minimal_pointcount_for_degree_n_PO` |
| **Tag** | `MPC` |
| **Role** | `po` (primary atlas PO family; unique in the repository) |
| **Quality** | `PO` (positive weights, at least one node strictly outside the closed domain) |
| **Symmetry** | Unconstrained (any symmetry group, including `none`) |
| **Domains** | `triangle/`, `square/`, `tetra/`, `cube/`, `pyramid/` |

## Goal

This family stores the smallest eligible positive-weight cubature rules with at least one node genuinely outside the closed domain (`PO`), whether found by the Cubature Atlas numerical searches or taken from the literature with the original author and source retained. Allowing nodes outside the domain can reduce the required point count below the best positive-interior (`PI`) rule (provided the integrand is defined at those exterior nodes).

Only `PO` rules that use strictly fewer nodes than the corresponding `PI` rule are stored here. Because `tools/build_atlas.py` computes quality directly from the stored coordinates and weights, any rule whose nodes all lie in the closed domain (within the boundary tolerance `1e-12`) is classified as `PI` and belongs in `rules/minimal_pointcount_for_degree_n_PI/` instead.

On the square pyramid, the signed margin is `min(z, 1 − z − max(abs(x), abs(y)))`. For example, `(0.6, 0, 0.5)` lies outside the sloping face even though each coordinate is in the bounding box.

## Origin

Rules can come from eligible publications with their original author and source retained, or from the atlas’s numerical searches, primarily:

- Unconstrained or box-relaxed node elimination starting from `PI` rules (`code/po_elim.py`, `code/square_elim.py --po`).
- Free-node solves and `PO` fallbacks of the generic solver (`code/cubature_generic.py`, stage B) and domain-specific search scripts (`code/shell_c3_search.py`, `code/shell_asym_search.py`, `code/triangle_orbit_swap.py`, `code/triangle_ring_start.py`, `code/triangle_ring_lattice_start.py`, `code/triangle_row_tensor_start.py`, `code/triangle_sphere_energy_start.py`, `code/square_soft_mode_search.py`).

Every stored rule is verified with interval arithmetic (`tools/verify_rigorous.py`) so that an exact `PO` rule with positive weights exists near the stored numbers.

## Generating and Reproducing Rules

Each found rule records its script, seed, and command in its `reproduce` JSON field. Key programs in `code/` (documented in [code/README.md](../../code/README.md)):

- `code/po_elim.py`: Node elimination from a `PI` rule with nodes allowed outside the domain (supports triangle, square, tetrahedron, and cube, with optional central symmetry `CS=1`).
- `code/cubature_generic.py`: Generic solver whose unconstrained stage B and `PO` fallback write a `PO` candidate when it uses fewer nodes than `PI`.
- `code/square_elim.py --po <BOUND>`: Square node elimination allowing coordinates in `[-BOUND, BOUND]`.
- `code/shell_c3_search.py`, `code/shell_asym_search.py`, `code/triangle_orbit_swap.py`, and triangle ring/row/sphere start scripts: Triangle searches where nodes are free in the plane (`--mode po`).

### File Layout and Verification

Place each rule in its domain subdirectory as:

```text
rules/minimal_pointcount_for_degree_n_PO/<domain>/CA-<domain_code>-<degree:02d>-<points>-PO-MPC[-a].json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../DEVELOPMENT.md#rule-files) (with `family: "minimal_pointcount_for_degree_n_PO"`, `quality: "PO"`, and `reproduce` for newly found rules). Propose only the rule JSON in a pull request and let CI run L2 weight minimization and the interval proof (`tools/prepare_pr_rules.py`). To run the fast numerical check locally:

```bash
python tools/build_atlas.py --base origin/main --changed --numerical-only
```
