# Jaśkowiec–Sukumar — Fully Symmetric (`jaskowiec_sukumar_2020`)

| Property | Value |
|---|---|
| **Family ID** | `jaskowiec_sukumar_2020` |
| **Tag** | `JS` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` (Td / S4 on the tetrahedron) |
| **Domains** | `tetra/` |

## Goal

Reproduces for comparison the fully symmetric positive-interior (`PI`) cubature rules on the tetrahedron up to degree 20 from Jaśkowiec and Sukumar (2021; online 2020). Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[23]`): J. Jaśkowiec, N. Sukumar: *High-order symmetric cubature rules for tetrahedra and pyramids*. Int. J. Numer. Methods Eng. 122(1) (2021), 148–171. DOI: <https://doi.org/10.1002/nme.6528>
- **Coverage**: `tetra/` degrees 1 to 20 (20 rules, all fully symmetric).
- **Source data**: Nodes and weights as published (15 digits), mapped to the Atlas reference tetrahedron `(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)` with volume `1/6`.

## Importing and Verification

No standalone import script for this family lives in `code/`; the rule files were converted directly from the published rule tables without re-optimization. Each rule is stored as:

```text
rules/literature/3d/jaskowiec_sukumar_2020/tetra/CA-T3-<degree:02d>-<points>-PI-JS.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "full"`). The build re-checks all monomial moment equations, and every rule has an interval proof (`<id>.proof`):

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py rules/literature/3d/jaskowiec_sukumar_2020/tetra/*.json
```
