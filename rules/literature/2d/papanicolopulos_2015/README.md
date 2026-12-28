# Papanicolopulos (2015) — Fully Symmetric Triangle Rules

Published source:

- S.-A. Papanicolopulos: *Computation of moderate-degree fully-symmetric cubature rules on the triangle using symmetric polynomials and algebraic solving*. Comput. Math. Appl. 69(7) (2015), 650–666. DOI: <https://doi.org/10.1016/j.camwa.2015.02.014>.
- Compact orbit tables reproduced from A. Sommariva's online collection (`set_papanicolopulos_C_{I,II,III,IV,V}_compact.m`): <https://www.math.unipd.it/~alvise/SETS_CUBATURE_TRIANGLE/rules_triangle.html>.

All eight positive-interior (PI) fully symmetric rules from sets I–V are included (mapped from barycentric coordinates `(a, b, c)` to `(a, b)` on the atlas reference triangle `(0, 0), (1, 0), (0, 1)` with weights multiplied by `1/2`):

- Degree 7: 15 nodes (set I)
- Degree 10: 25 nodes (set I)
- Degree 11: 30 nodes (sets III, IV, V — three distinct rules, suffixes none, `-a`, `-b`)
- Degree 12: 33 nodes (set I)
- Degree 13: 37 nodes (sets I, II — two distinct rules, suffixes none, `-a`)

Rules with negative weights (NI) in sets I–V are excluded because this family holds PI rules only.

Regeneration command:

```bash
python code/import_taylor_papanicolopulos.py --families papanicolopulos_2015
```
