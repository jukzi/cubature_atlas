# Jaśkowiec–Sukumar 2020 — Non-Symmetric (`jaskowiec_sukumar_2020_nonsym`)

| Property | Value |
|---|---|
| **Family ID** | `jaskowiec_sukumar_2020_nonsym` |
| **Tag** | `JN` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | Unconstrained (`none` for most rules; `full` occurs at low degree) |
| **Domains** | `tetra/` |

## Goal

Reproduces for comparison the non-symmetric positive-interior (`PI`) cubature rules on the tetrahedron for degrees 2 to 20 from Jaśkowiec and Sukumar (2020). Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[22]`): J. Jaśkowiec, N. Sukumar: *High-order cubature rules for tetrahedra*. Int. J. Numer. Methods Eng. 121(11) (2020), 2418–2436. DOI: <https://doi.org/10.1002/nme.6313>
- **Coverage**: `tetra/` degrees 2 to 20 (20 rules in total, including two rules for degree 19).
- **Source data**: Taken from the journal's supplementary material (`cubature_tetra_p<degree>_n<points>.dat`, 64 digits, weights normalized to sum `1`), rounded to double precision with weights divided by `6` for the Atlas reference tetrahedron `(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)` of volume `1/6`.

## Importing and Verification

No standalone import script for this family lives in `code/`; the rule files were converted directly from the journal's supplementary `.dat` files without re-optimization. Each rule is stored as:

```text
rules/literature/3d/jaskowiec_sukumar_2020_nonsym/tetra/CA-T3-<degree:02d>-<points>-PI-JN.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`). The build re-checks all monomial moment equations, and every rule has an interval proof (`<id>.proof`):

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py rules/literature/3d/jaskowiec_sukumar_2020_nonsym/tetra/*.json
```
