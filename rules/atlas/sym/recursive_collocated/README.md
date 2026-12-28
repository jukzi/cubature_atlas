# Boundary-Collocated, Recursive Faces (`boundary_collocated_recursive`)

| Property | Value |
|---|---|
| **Family ID** | `boundary_collocated_recursive` |
| **Tag** | `SBR` |
| **Role** | `own` |
| **Quality** | `PI` |
| **Symmetry** | `full` |
| **Domains** | `square/`, `triangle/`, `cube/`, `tetra/` (not the interval: Gauss–Lobatto is the recursion start) |
| **Reference** | `[39]` Worku–Hicken–Zingg (2024) |

The facet degree is the one of `boundary_collocated`: $n$ on the cube, $2p$ with $p = \lfloor (n + 1) / 2 \rfloor$ on the tetrahedron and the triangle (`tools/boundary_check.py`). The edges of every face carry positive Gauss-Lobatto rules and the vertices are nodes.

## Relation to `boundary_collocated`

Every rule of this family is also a valid `boundary_collocated` rule: the recursive condition (each facet is itself a rule of the family, down to Gauss-Lobatto on the edges) only adds a requirement. Therefore the recursive family can never need fewer nodes than `boundary_collocated` defined as "boundary nodes from any exact facet rule".

The code in `code/sbp_collocated.py` is narrower than that definition for `boundary_collocated`: on the cube it fixes the faces to the full Lobatto grid, on the tetrahedron to one compact face rule. The recursive option searches over more face rules (cube: any square rule of the family, tetrahedron: any triangle rule of the family with SBP-LGL edges). So where the table below shows fewer nodes for the recursive family, the `boundary_collocated` search was too narrow, not the family different; such a rule is also a `boundary_collocated` rule. Where it shows more nodes, the recursive condition (or the search) is the reason.

- Square and triangle: identical to `boundary_collocated`.
- Cube: faces with fewer nodes than the Lobatto grid give fewer nodes overall (degree 7: 106 instead of 112).
- Tetrahedron: the triangle rule of the family has more edge nodes than the compact face rule, so more nodes at low degrees (degree 3: 29 instead of 23).

## Comparison with `boundary_collocated` (2026-12-25)

Number of nodes of the best rule found so far with the code of each family (cube: the tensor-product Lobatto grid is a valid rule of both families and counted where it is the smallest).

| Domain | Degree | `boundary_collocated` | `boundary_collocated_recursive` |
|---|---|---|---|
| Cube | 7 | 112 | 106 |
| Cube | 9 | 216 | 212 |
| Cube | 11 | 343 | 343 |
| Cube | 13 | 474 | 460 |
| Cube | 15 | 631 | 595 |
| Tetrahedron | 3 / 4 | 23 / 26 | 29 / 32 |
| Tetrahedron | 5 / 6 | 48 / 54 | 50 / 56 |
| Tetrahedron | 7 / 8 | 84 / 99 | 95 / 105 |
| Tetrahedron | 9 | 136 | 143 |
| Tetrahedron | 10 | 192 | 152 |
| Tetrahedron | 11 | 222 | 214 |
| Tetrahedron | 12 | 265 | 270 |

Caveat: the numbers depend on the search method as much as on the family. Degrees up to 8 use the plain structure search; above that the cube uses `--big-start` (large targeted interior start, then removal of interior orbits one by one) and the tetrahedron either `--big-start` or `--targeted --eliminate --max-extra 40`, each with a fixed small set of starting shapes. A smaller rule may exist for either family. On the cube the recursive family is 1 to 6 % smaller from degree 7 on; on the tetrahedron the picture is mixed and degrees from 10 on should not be read as a difference between the families.

## Reproduction

```bash
python code/sbp_collocated.py cube --degree 7 --family recursive --starts 12 --out results
python code/sbp_collocated.py tetra --degree 5 --family recursive --starts 12 --out results
```

Rule files: `rules/atlas/sym/recursive_collocated/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-SBR.json`. `tools/build_atlas.py` enforces full symmetry and at least one boundary node; `tools/prepare_pr_rules.py` does not minimise the weights.
