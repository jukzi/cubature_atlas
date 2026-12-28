# Diallo–Worku (`diallo_worku_2026`)

| Property | Value |
|---|---|
| **Family ID** | `diallo_worku_2026` |
| **Tag** | `DW` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` (D4 on the square, Oh on the cube, C4v on the pyramid, D3h on the prism) |
| **Domains** | `square/`, `cube/`, `pyramid/`, `prism/` |

## Goal

Reproduces for comparison the fully symmetric positive-interior (`PI`) cubature rules on the square, cube and pyramid from Diallo and Worku (2026). Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[30]`): M. Diallo, Z. A. Worku: *High-order symmetric positive interior quadrature rules on two and three dimensional domains*. arXiv:2601.14488 (2026). URL: <https://arxiv.org/abs/2601.14488>
- **Coverage**:
  - `square/`: odd degrees 1 to 77 — 39 rules. Degree 75 (1001 nodes) is stored exactly as published: its outermost nodes lie only 2.2e-8 inside the boundary; the interval proof shows that it is a PI rule.
  - `pyramid/`: degrees 1 to 30 — 30 rules. At degree 12 (120 nodes) four nodes lie only 5.9e-16 inside the slanted edges; the interval proof places them on the edge (`snapped` in the proof file).
  - `cube/`: odd degrees 1 to 45 — 23 rules.
  - `prism/`: degrees 1 to 30 — 30 rules (triangle times [-1,1]; the triangle is mapped to the atlas triangle (0,0), (1,0), (0,1), weights divided by 4). Degree 6 (28 nodes) has nodes on the top and bottom faces.
- **Source data**: Published data from `github.com/mdiallo-fula/SymmetricPositiveInteriorCubatures.jl` (`data/published-results`, MIT license). Square and cube rules up to degree 31 are stored at 15 digits as published; rules above degree 31 are rounded from the published high-precision (80-digit) files to double precision on `[-1, 1]^2` (area `4`) and `[-1, 1]^3` (volume `8`).

## Importing and Verification

Run `python code/import_pyramid_dw.py data/published-results/pyr/expanded_hp --out results --degrees 11 13` with the [authors’ CSV files](https://github.com/mdiallo-fula/SymmetricPositiveInteriorCubatures.jl/tree/354d5f2152d7bdd2680c16bd127d7091796c1a97/data/published-results/pyr/expanded_hp). The importer selects Table 6's “New” counts, maps z to (1+z)/2 and halves weights in decimal arithmetic before rounding. This maps the base to z=0 and the apex to z=1. It checks full symmetry, positive weights, strict interiority and all monomials through the requested degree.

Prism rules: `python code/import_prism_dw.py <path/to/pri/expanded_hp> --out results` imports all 30 files, checks positivity, closed-domain membership and the moments (`<= 1e-12`) and maps them without changing any number beyond the affine map.

Square rules (used in the atlas for degrees 53–77) can be imported from the published `data/published-results/sqr/expanded_hp` directory using `code/import_burkardt_rules.py`:

```bash
python code/import_burkardt_rules.py --source square_dw --file <path/to/expanded_hp> --degrees 53 55 ...
```

The script verifies the node counts against `reference_data/literature_counts.json`, checks positivity, interiority, and moment residuals (`<= 1e-12`), and writes each rule JSON without tuning any numbers.

Rules are stored as:

```text
rules/literature/2d/diallo_worku_2026/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-DW.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "full"`). To check and prove:

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py --strict --save rules/literature/2d/diallo_worku_2026/<domain>/<id>.json
```
