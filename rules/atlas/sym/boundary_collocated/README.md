# Boundary-Collocated (SBP) Rules (`boundary_collocated`)

| Property | Value |
|---|---|
| **Family ID** | `boundary_collocated` |
| **Tag** | `SBP` |
| **Role** | `own` (atlas family shown as its own selectable type on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` required and enforced by `tools/build_atlas.py` |
| **Boundary condition** | At least one node on the domain boundary (`margin <= 1e-12`), enforced by `tools/build_atlas.py` |
| **Domains** | `interval/`, `triangle/`, `square/`, `tetra/`, `cube/` |
| **References** | `[39]` Worku–Hicken–Zingg (2024), *J. Sci. Comput.* 101(1), article 24 |

The comparison view of the website shows whether a rule meets the criteria of this family (and, in 3D, of `boundary_collocated_recursive`): full symmetry, positive weights, and on every facet the nodes lying on it carry a strictly positive quadrature rule exact to degree `n` (recursive: additionally the nodes on the edges of every face carry a positive rule of the Gauss–Lobatto degree `2*ceil(n/2) - 1` and the vertices are nodes). See `tools/boundary_check.py`.

## Goal

This family collects fully symmetric positive-interior (`PI`) cubature rules whose boundary nodes coincide with a prescribed exact facet quadrature rule on the boundary of the reference domain.

Collocating volume quadrature nodes with exact facet quadrature nodes is the defining geometric requirement of **diagonal-E summation-by-parts (SBP) operators** and **nodal spectral-element / discontinuous Galerkin (SEM / DG) discretizations**:

- **No volume-to-face interpolation**: boundary traces are extracted directly by restricting solution values to the boundary nodes, eliminating dense face-interpolation matrices and making entropy-stable flux differencing and energy-stable boundary imposition efficient.
- **Full domain symmetry**: every symmetry of the reference domain (reflections and rotations) preserves both nodes and weights, guaranteeing orientation-independent interface coupling across arbitrary conforming meshes.
- **Strictly positive weights (`PI`)**: all quadrature weights are strictly positive (yielding a diagonal positive-definite mass/norm matrix $H$) and all nodes lie inside the closed reference domain with boundary nodes placed directly on the facets (`margin <= 1e-12`).

## Mathematical Properties by Domain

The facet rule that the boundary nodes must carry (positive weights, `tools/boundary_check.py`, `facet_degree`) has degree $n$ on the square and the cube and degree $2p$ with $p = \lfloor (n + 1) / 2 \rfloor$ on the triangle and the tetrahedron (so $n + 1$ for odd $n$), the diagonal-E condition of Worku–Hicken–Zingg 2024.

- **Interval (`C1`)**: $m$-point Legendre–Gauss–Lobatto (LGL) rules on $[-1, 1]$, exact for polynomials of odd degree $n = 2m - 3$, with endpoints $\pm 1$ included.
- **Square (`C2`)**: Full-symmetry ($D_4$) `PI` rules on $[-1, 1]^2$ with fixed LGL edge nodes ($p + 1$ LGL nodes per edge for odd degree $n = 2p - 1$, exact for degree $n$ on each edge) and minimal interior orbits solved to satisfy all invariant Legendre moments. For degree $7$ and above, non-tensor interior orbit structures use fewer total nodes than the $(p + 1)^2$ tensor-product LGL grid while preserving identical LGL edge nodes.
- **Cube (`C3`)**: Full-symmetry ($O_h$) `PI` rules on $[-1, 1]^3$ with fixed LGL face nodes on all six faces and minimal interior orbits.
- **Triangle (`T2`)**: Full-symmetry ($S_3$) diagonal-E SBP `PI` rules on the reference triangle whose edge nodes coincide with $(p + 2)$-point LGL nodes ($p = \lfloor (n + 1) / 2 \rfloor$, exact to degree $2p + 1 \ge 2p$ on each edge, matching the diagonal-E facet-degree requirement of Worku–Hicken–Zingg 2024).
- **Tetrahedron (`T3`)**: Full-symmetry ($S_4$) diagonal-E SBP `PI` rules on the reference tetrahedron whose face nodes lift a compact $S_3$-symmetric degree-$2p$ triangle rule onto all four triangular faces (sharing vertices and edges across adjacent faces), completed by minimal interior orbits.

`tools/build_atlas.py` enforces both `full` symmetry and boundary presence (`margin <= INSIDE_TOL`) for every rule in `boundary_collocated`. `tools/prepare_pr_rules.py` skips unconstrained L2 weight minimization (`tools/minimize_l2.py`) for this family so that prescribed boundary-collocated facet nodes are never displaced off the boundary.

## Origin and Reproduction

All rules in this family are constructed and reproduced by [`code/sbp_collocated.py`](../../../../code/sbp_collocated.py) (pure Python with NumPy/SciPy, deterministic seeded starts, exact invariant Legendre/Dubiner bases, and Levenberg–Marquardt optimization with minimum-norm Gauss–Newton polish). Every rule file records its exact replay command and seed in the JSON `reproduce` field.

Example commands (see [code/README.md](../../../../code/README.md)):

```bash
python code/sbp_collocated.py interval --degree 7 --out results
python code/sbp_collocated.py square --degree 7 --facet lgl --seed 0 --starts 24 --out results
python code/sbp_collocated.py cube --degree 5 --facet lgl --seed 0 --starts 24 --out results
python code/sbp_collocated.py triangle --degree 5 --facet sbp-lgl --seed 0 --starts 24 --out results
python code/sbp_collocated.py tetra --degree 4 --facet sbp-lgl --seed 0 --starts 24 --out results
```

Cube with a lattice start (BCC lattice in angle coordinates, `--lattice-start FRAC` times the tensor-product node count, then interior orbits removed one by one; the faces carry the stored square rule of the same degree):

```bash
python code/sbp_collocated.py cube --degree 25 --facet face --seed 0 --starts 24 --targeted --lattice-start 1 --out results
```

### File Layout and Verification

Place each rule in its domain subdirectory as:

```text
rules/atlas/sym/boundary_collocated/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-SBP[-a].json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) with `family: "boundary_collocated"`, `quality: "PI"`, and `symmetry: "full"`. On pull requests, propose only the rule JSON; CI verifies the moments and produces `<id>.proof` via `tools/verify_rigorous.py --strict`. To run the local checks without writing `.proof` files:

```bash
python tools/build_atlas.py --base origin/main --changed --numerical-only
python tools/verify_rigorous.py --strict rules/atlas/sym/boundary_collocated/*/*.json
```
