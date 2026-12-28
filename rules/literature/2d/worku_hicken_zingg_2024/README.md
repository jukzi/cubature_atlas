# Worku–Hicken–Zingg (`worku_hicken_zingg_2024`)

| Property | Value |
|---|---|
| **Family ID** | `worku_hicken_zingg_2024` |
| **Tag** | `WHZ` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` (D3 / S3 on the triangle, Td / S4 on the tetrahedron) |
| **Domains** | `triangle/`, `tetra/` |

## Goal

Reproduces for comparison the high-order fully symmetric positive-interior (`PI`) triangle and tetrahedron cubature rules from Worku, Hicken, and Zingg (2026; preprint 2024) that pass the atlas's interval proof. Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[28]`): Z. A. Worku, J. E. Hicken, D. W. Zingg: *Very high-order symmetric positive-interior quadrature rules on triangles and tetrahedra*. J. Comput. Appl. Math. 472 (2026), 116782. DOI: <https://doi.org/10.1016/j.cam.2025.116782> (Preprint: <https://arxiv.org/abs/2409.02027>)
- **Coverage**:
  - `triangle/`: degrees 31 to 82 and 84 (52 rules; degree 80 is omitted because the degree-81 rule has fewer nodes, and the published degree-83 file integrates only up to degree 82).
  - `tetra/`: degrees 21 to 40 (20 rules).
- **Source data**: `github.com/OptimalDesignLab/SummationByParts.jl`, directory `pi_quadrature_data/high_precision` (MIT license). Coordinates are mapped affinely from the simplex with vertex coordinates `-1` and `1` to the Atlas unit simplex (`x -> (x + 1) / 2`), weights are divided by `2^d` (area `1/2` for triangle, volume `1/6` for tetrahedron), and values are rounded to double precision.

## Importing and Verification

Rules from `pi_quadrature_data/high_precision/{tri,tet}/expanded` can be imported with `code/import_burkardt_rules.py` (used in the atlas for tetrahedron degrees 21–30 and triangle degrees 51–84):

```bash
python code/import_burkardt_rules.py --source triangle_wk --file <path/to/tri/expanded> --degrees 51 52 ...
python code/import_burkardt_rules.py --source tetra_wk --file <path/to/tet/expanded> --degrees 21 22 ...
```

The importer checks node counts against `reference_data/literature_counts.json`, checks positivity, interiority, and moment residuals (`<= 1e-12`), and writes each rule JSON without tuning any numbers.

Rules are stored as:

```text
rules/literature/2d/worku_hicken_zingg_2024/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-WHZ.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "full"`). To verify and prove:

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py --strict --save rules/literature/2d/worku_hicken_zingg_2024/<domain>/<id>.json
```
