# Albrecht–Collatz (`albrecht_collatz_1958`)

| Property | Value |
|---|---|
| **Family ID** | `albrecht_collatz_1958` |
| **Tag** | `AC` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` (D3 / S3 on the triangle) |
| **Domains** | `triangle/` |

## Goal

Reproduces for comparison the classical fully symmetric positive-interior degree-3 triangle rule with 6 nodes published by J. Albrecht and L. Collatz (1958). Literature rules are locked against modification and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[1]`): J. Albrecht, L. Collatz: *Zur numerischen Auswertung mehrdimensionaler Integrale*. ZAMM 38 (1958), 1–15. DOI: <https://doi.org/10.1002/zamm.19580380102>
- **Construction**: Two 3-node fully symmetric orbits on the triangle (degree 3, 6 nodes):
  - Edge midpoints `(1/2, 0), (0, 1/2), (1/2, 1/2)` with weight `1/60` each (total `1/20`).
  - Interior orbit `(1/6, 2/3), (1/6, 1/6), (2/3, 1/6)` with weight `3/20` each (total `9/20`).
  - Coordinates are mapped to the Atlas reference triangle `(0, 0), (1, 0), (0, 1)` with weights scaled to area `1/2`.

## Importing and Verification

There is no separate import script in `code/` for this single-rule family; the rule file was constructed directly from the exact rational barycentric orbit coordinates and weights in the paper, stored in double precision in:

```text
rules/literature/2d/albrecht_collatz_1958/triangle/CA-T2-03-6-PI-AC.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "full"`). Both the floating-point check and the rigorous interval proof are verified by:

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py rules/literature/2d/albrecht_collatz_1958/triangle/CA-T2-03-6-PI-AC.json
```
