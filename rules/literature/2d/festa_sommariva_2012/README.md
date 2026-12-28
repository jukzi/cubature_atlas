# Festa–Sommariva (`festa_sommariva_2012`)

| Property | Value |
|---|---|
| **Family ID** | `festa_sommariva_2012` |
| **Tag** | `FS` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | Unconstrained (`central`, `chiral`, and `none` occur among the stored rules) |
| **Domains** | `square/` |

## Goal

Reproduces for comparison the almost-minimal positive-interior (`PI`) cubature rules on the square `[-1, 1]^2` from Festa and Sommariva (2012). Rules with negative weights or exterior nodes are excluded. Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[20]`): M. Festa, A. Sommariva: *Computing almost minimal formulas on the square*. J. Comput. Appl. Math. 236 (2012), 4296–4302. DOI: <https://doi.org/10.1016/j.cam.2012.05.021>
- **Coverage**: `square/` degrees 16, 20, 22, 27, 29, and 31 to 50 (25 rules, one rule per degree).
- **Source data**: Numbers as printed (16 digits) in J. Burkardt's `square_minimal_rule` (`square_minimal_rule.f90`, GNU LGPL), which reproduces the authors' point sets on `[-1, 1]^2` (area `4`).

## Importing and Verification

Rules from `square_minimal_rule.f90` (used in the atlas for degrees 16–29 and applicable to any tabulated degree) can be imported with `code/import_burkardt_rules.py`:

```bash
python code/import_burkardt_rules.py --source square_fs --file <path/to/square_minimal_rule.f90> --degrees 16 20 22 27 29
```

The importer parses the `smr<degree>` Fortran subroutines without altering the published numbers, scales weights to area `4`, checks node counts against `reference_data/literature_counts.json`, and checks moment residuals (`<= 1e-12`).

Rules are stored as:

```text
rules/literature/2d/festa_sommariva_2012/square/CA-C2-<degree:02d>-<points>-PI-FS.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`). To verify and prove:

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py --strict --save rules/literature/2d/festa_sommariva_2012/square/<id>.json
```
