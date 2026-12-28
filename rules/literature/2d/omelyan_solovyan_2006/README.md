# Omelyan–Solovyan (`omelyan_solovyan_2006`)

| Property | Value |
|---|---|
| **Family ID** | `omelyan_solovyan_2006` |
| **Tag** | `OS` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `chiral` (C4 rotational symmetry of order 4 on the square) |
| **Domains** | `square/` |

## Goal

Reproduces for comparison the rotationally symmetric positive-interior (`PI`) cubature rules on the square `[-1, 1]^2` printed in Tables 2–5 of Omelyan and Solovyan (2006). The degree-23 rule in the paper has a negative weight and is excluded. Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[16]`): I. P. Omelyan, V. B. Solovyan: *Improved cubature formulae of high degrees of exactness for the square*. J. Comput. Appl. Math. 188(2) (2006), 190–204. DOI: <https://doi.org/10.1016/j.cam.2005.04.005>
- **Coverage**: `square/` degrees 15, 17, 19, and 21 (44, 56, 68, and 81 nodes; Tables 2–5).
- **Source data**: The 32-digit generator coordinates and weights printed in Tables 2–5 are expanded under the order-4 rotation group `(x, y) -> (-y, x)` and rounded to double precision on `[-1, 1]^2` (area `4`). In Table 5 (degree 21), the printed weight for generator `(0, 0)` is the weight of the central node.

## Importing and Verification

The printed generator tables are embedded directly in `code/import_burkardt_rules.py` (`--source square_os`), so all four rules can be regenerated without an external data file:

```bash
python code/import_burkardt_rules.py --source square_os --degrees 15 17 19 21
```

Rules are stored as:

```text
rules/literature/2d/omelyan_solovyan_2006/square/CA-C2-<degree:02d>-<points>-PI-OS.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "chiral"`). To verify and prove:

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py --strict --save rules/literature/2d/omelyan_solovyan_2006/square/*.json
```
