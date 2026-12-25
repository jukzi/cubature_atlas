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

## Difference to `boundary_collocated`

`boundary_collocated` fixes the boundary nodes from an exact facet rule, which may be any rule (for the cube the full Lobatto grid on each face).
Here every facet must itself be a rule of this family: the edges of square and triangle are Gauss–Lobatto nodes, the faces of the cube are `SBR` square rules, the faces of the tetrahedron are `SBR` triangle rules.
This is a subclass of `boundary_collocated`, so the definition is not violated.

- Square and triangle: identical to `boundary_collocated`.
- Cube: faces with fewer nodes than the Lobatto grid, so fewer nodes overall (degree 7: 106 instead of 112).
- Tetrahedron: the triangle rule of the family has more edge nodes than the compact face rule, so more nodes (degree 3: 29 instead of 23).

## Reproduction

```bash
python code/sbp_collocated.py cube --degree 7 --family recursive --starts 12 --out results
python code/sbp_collocated.py tetra --degree 5 --family recursive --starts 12 --out results
```

Rule files: `rules/boundary_collocated_recursive/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-SBR.json`. `tools/build_atlas.py` enforces full symmetry and at least one boundary node; `tools/prepare_pr_rules.py` does not minimise the weights.
