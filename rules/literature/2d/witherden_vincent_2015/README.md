# Witherden–Vincent (`witherden_vincent_2015`)

| Property | Value |
|---|---|
| **Family ID** | `witherden_vincent_2015` |
| **Tag** | `WV` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` (D3 / S3 on the triangle) |
| **Domains** | `triangle/`, `prism/` |

## Goal

Reproduces for comparison the fully symmetric positive-interior (`PI`) triangle cubature rules from Witherden and Vincent (2015). Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[21]`): F. D. Witherden, P. E. Vincent: *On the identification of symmetric quadrature rules for finite element methods*. Comput. Math. Appl. 69(10) (2015), 1232–1241. DOI: <https://doi.org/10.1016/j.camwa.2015.03.017> (Preprint: <https://arxiv.org/abs/1409.1865>)
- **Coverage**: `triangle/` degrees 1, 2, and 4 to 20 (19 rules, all fully symmetric); `prism/` degrees 1 to 10 (10 rules, electronic supplementary material of the paper, CC BY 4.0, imported by `code/import_wv_supplement_prism.py`).
- **Source data**: Nodes and weights as published (15 digits), mapped to the Atlas reference triangle `(0, 0), (1, 0), (0, 1)` with weights summing to `1/2`.

## Importing and Verification

No standalone import script for this family lives in `code/`; the rule files were converted directly from the published `polyquad` tables without re-optimization. Each rule is stored as:

```text
rules/literature/2d/witherden_vincent_2015/triangle/CA-T2-<degree:02d>-<points>-PI-WV.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "full"`). The build re-checks all monomial moment equations, and every rule has an interval proof (`<id>.proof`):

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py rules/literature/2d/witherden_vincent_2015/triangle/*.json
```
