# Chuluunbaatar et al. (`chuluunbaatar_2022`)

| Property | Value |
|---|---|
| **Family ID** | `chuluunbaatar_2022` |
| **Tag** | `CH` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` (S3 on the triangle, S4 on the tetrahedron) |
| **Domains** | `triangle/`, `tetra/`, `pentatope/` |

## Goal

Reproduces for comparison the fully symmetric positive-interior (`PI`) simplex rules for the triangle and tetrahedron (degrees 4–20) from Chuluunbaatar et al. (2022). Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[25]`): G. Chuluunbaatar, O. Chuluunbaatar, A. A. Gusev, S. I. Vinitsky: *PI-type fully symmetric quadrature rules on the 3-, …, 6-simplexes*. Comput. Math. Appl. 124 (2022), 89–97. DOI: <https://doi.org/10.1016/j.camwa.2022.08.016>
- **Coverage**:
  - `triangle/`: degrees 4 to 20 (17 rules, fully symmetric).
  - `tetra/`: degrees 4 to 20 (17 rules, fully symmetric).
  - `pentatope/`: degrees 4 to 16 (13 rules, fully symmetric; the 4-simplex, volume `1/24`), made by `code/import_chuluunbaatar_2022.py` from the files `supp/4d/dd4o*.dat` of the supplementary material (weights `w/24`, nodes from the barycentric orbits).
- **Source data**: Taken from the paper's supplementary material (published to 50 digits), mapped to the Atlas unit simplices (`triangle`: area `1/2`, `tetra`: volume `1/6`), and rounded to double precision.

## Importing and Verification

No standalone import script for this family lives in `code/`; the rule files were converted directly from the journal's supplementary material without re-optimization. Each rule is stored as:

```text
rules/literature/2d/chuluunbaatar_2022/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-CH.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "full"`). The build re-checks all monomial moment equations, and every rule has an interval proof (`<id>.proof`):

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py rules/literature/2d/chuluunbaatar_2022/*/*.json
```
