# Wandzura–Xiao (`wandzura_xiao_2003`)

| Property | Value |
|---|---|
| **Family ID** | `wandzura_xiao_2003` |
| **Tag** | `WX` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` (D3 / S3 on the triangle) |
| **Domains** | `triangle/` |

## Goal

Reproduces for comparison the six fully symmetric positive-interior (`PI`) triangle cubature rules printed in Tables 3–8 of Wandzura and Xiao (2003). Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[13]`): S. Wandzura, H. Xiao: *Symmetric quadrature rules on a triangle*. Comput. Math. Appl. 45(12) (2003), 1829–1840. DOI: <https://doi.org/10.1016/S0898-1221(03)90004-6>
- **Coverage**: `triangle/` degrees 5, 10, 15, 20, 25, and 30 (7, 25, 54, 85, 126, and 175 nodes; 6 rules).
- **Source data**: The 16-digit generator nodes and weights printed in Tables 3–8 on the equilateral triangle with vertices `(1, 0)` and `(-1/2, +-sqrt(3)/2)` are expanded with the full symmetry group, mapped affinely to the Atlas reference triangle `(0, 0), (1, 0), (0, 1)`, and scaled so the weights sum to `1/2`.

## Importing and Verification

All six rules are embedded as printed generators in `code/import_xiao_wandzura.py` and can be regenerated with:

```bash
python code/import_xiao_wandzura.py --root .
```

Rules are stored as:

```text
rules/literature/2d/wandzura_xiao_2003/triangle/CA-T2-<degree:02d>-<points>-PI-WX.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "full"`). To verify and prove:

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py --strict --save rules/literature/2d/wandzura_xiao_2003/triangle/*.json
```
