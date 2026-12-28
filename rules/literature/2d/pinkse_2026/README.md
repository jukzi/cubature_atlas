# Pinkse (`pinkse_2026`)

| Property | Value |
|---|---|
| **Family ID** | `pinkse_2026` |
| **Tag** | `PK` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `central` (point reflection `x -> -x` on `[-1, 1]^2` and `[-1, 1]^3`) |
| **Domains** | `square/`, `cube/` |

## Goal

Reproduces for comparison the positive-interior (`PI`) Gauss–Legendre cubature rules on the square and cube from Pinkse (2026), limited to those rules with a successful interval proof. Pinkse's Gauss–Hermite rules and 4D/5D rules are not included because the atlas does not cover those domains. Literature rules are preserved as published and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[31]`): J. Pinkse: *Positive weight Hermite and Legendre quadrature rules*. arXiv:2609.26840 (2026). URL: <https://arxiv.org/abs/2609.26840>
- **Data deposits**: Full-precision (80-digit) rules on Zenodo at <https://doi.org/10.5281/zenodo.22881864> (CC BY 4.0), and software snapshot at <https://doi.org/10.5281/zenodo.22883240> (including `quadriceps-py` at `github.com/NittanyLion/quadriceps-py`).
- **Coverage**:
  - `square/`: odd degrees 31 to 77 (24 rules). Degrees 53 to 77 are taken from `rules.bin` of `quadriceps-py` (binary64 as published); earlier square rules (other than degree 35) are rounded from the 80-digit Zenodo values. The degree-77 square rule was grown by Pinkse from the rule of Diallo and Worku.
  - `cube/`: odd degrees 11, 13, 15, 17, 21, 23, 25, 27, and 29 to 45 (17 rules). Cube rules for degrees 29 to 45 were grown by Pinkse from rules of Diallo and Worku (MIT license, per the Zenodo third-party notice).
- **Transformation**: Mapped from `[0, 1]^d` to `[-1, 1]^d` with weights multiplied by `2^d` (area `4` on the square, volume `8` on the cube), stored in double precision.

## Importing and Verification

Rules can be imported from the Zenodo `le.zip` CSV directory (`cube_pk`) or from `rules.bin` of `quadriceps-py` (`square_pk`) via `code/import_burkardt_rules.py`:

```bash
python code/import_burkardt_rules.py --source cube_pk --file <path/to/le/rules> --degrees 11 13 ...
python code/import_burkardt_rules.py --source square_pk --file <path/to/rules.bin> --degrees 53 55 ...
```

The importer validates node counts against `reference_data/literature_counts.json`, checks positivity, interiority, and moment residuals (`<= 1e-12`), and writes each rule JSON without tuning any numbers.

Rules are stored as:

```text
rules/literature/2d/pinkse_2026/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-PK.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "central"`). To verify and prove:

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py --strict --save rules/literature/2d/pinkse_2026/<domain>/<id>.json
```
