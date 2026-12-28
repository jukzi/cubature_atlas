# Xiao–Gimbutas (`xiao_gimbutas_2010`)

| Property | Value |
|---|---|
| **Family ID** | `xiao_gimbutas_2010` |
| **Tag** | `XG` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | Unconstrained (`full`, `chiral`, `mirror`, `central`, `c3`, `s4`, and `none` occur across the domains) |
| **Domains** | `triangle/`, `square/`, `tetra/`, `cube/` |

## Goal

Reproduces for comparison the positive-interior (`PI`) cubature rules on the triangle, square, tetrahedron, and cube from Xiao and Gimbutas (2010) and the authors' accompanying data tables. Literature rules are preserved as published (aside from explicitly documented fixes to misprints noted below) and must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[18]`): H. Xiao, Z. Gimbutas: *A numerical algorithm for the construction of efficient quadrature rules in two and higher dimensions*. Comput. Math. Appl. 59(2) (2010), 663–676. DOI: <https://doi.org/10.1016/j.camwa.2009.10.027>
- **Sources and coverage**:
  1. **Printed generator tables (Tables 5–8 of the paper)**:
     - `cube/` degree 5 (13 nodes): the printed weight of the 8th and 9th nodes did not satisfy the moment equations and is replaced by the exact value determined by the moment equations with all other printed numbers kept (recorded in the rule file).
     - `triangle/` degrees 10 (24 nodes, `mirror`), 30 (168 nodes, `chiral`), and 50 (453 nodes, `full`; in Table 8 the printed weights of 6-node orbits are twice the per-node weight, recorded in the rule file).
  2. **Original `triaarbq_table.txt`**: asymmetric `triangle/` rules of degrees 3–9 (4, 6, 7, 11, 12, 16, and 19 nodes), affinely mapped from the equilateral triangle `(-1, -1/sqrt(3)), (1, -1/sqrt(3)), (0, 2/sqrt(3))` to the Atlas reference triangle and scaled to area `1/2`.
  3. **Published data tables** (J. Burkardt's `triangle_symq_rule`, `square_arbq_rule`, `tetrahedron_arbq_rule`, `cube_arbq_rule`, and the authors' `github.com/zgimbutas/triasymq` `tables/triarotq/data_post.m`):
     - `triangle/`: fully symmetric degrees 32–49 (without 34) and rotationally symmetric degrees 23, 28, 29.
     - `square/`: degrees 16, 20, 22.
     - `tetra/`: degrees 11–15.
     - `cube/`: degrees 9, 11, 12, 13, 15.
  4. **Newer author data tables** (`github.com/zgimbutas/triasymq`, `tables/<name>/data_post.m`) containing rules with fewer nodes than the counts printed in the 2010 paper across `triangle/`, `square/`, `tetra/`, and `cube/` (listed in `family.json`).

All simplex rules are affinely mapped to the Atlas unit simplex (`triangle`: area `1/2`, `tetra`: volume `1/6`), and box rules are scaled to `[-1, 1]^2` (area `4`) and `[-1, 1]^3` (volume `8`).

## Importing and Verification

Two importers in `code/` produce rules for this family:

- **Printed Tables 5–8** (`code/import_xiao_wandzura.py`):
  ```bash
  python code/import_xiao_wandzura.py --root .
  ```
- **Data tables** (`code/import_burkardt_rules.py`):
  ```bash
  python code/import_burkardt_rules.py --source triangle_xg --file <triangle_symq_rule.f90> --degrees 32 33 35 ...
  python code/import_burkardt_rules.py --source triangle_xg_rot --file <path/to/triasymq> --degrees 23 28 29
  python code/import_burkardt_rules.py --source square_xg --file <square_arbq_rule.f90> --degrees 16 20 22
  python code/import_burkardt_rules.py --source tetra_xg --file <tetrahedron_arbq_rule.f90> --degrees 11 12 13 14 15
  python code/import_burkardt_rules.py --source cube_xg --file <cube_arbq_rule.f90> --degrees 9 11 12 13 15
  python code/import_burkardt_rules.py --source xgt_<table_name> --file <path/to/triasymq> --degrees ...
  ```
  where `<table_name>` is one of `triarotq`, `triaarbq`, `squarearbq`, `squarerotq`, `squarerefq`, `tetraarbq`, `tetrarotq`, `tetrasym4q`, `cubearbq`, `cuberefq`.

Rules are stored as:

```text
rules/literature/2d/xiao_gimbutas_2010/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-XG[-a].json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`). To verify and prove:

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py --strict --save rules/literature/2d/xiao_gimbutas_2010/<domain>/<id>.json
```
