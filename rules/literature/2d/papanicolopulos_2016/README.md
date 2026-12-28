# Papanicolopulos (2016) — Fully and Rotationally Symmetric Triangle Rules

Published source:

- S.-A. Papanicolopulos: *New fully symmetric and rotationally symmetric cubature rules on the triangle using minimal orthonormal bases*. J. Comput. Appl. Math. 294 (2016), 39–48. DOI: <https://doi.org/10.1016/j.cam.2015.08.001>.
- Author's ancillary data files (`arXiv:1411.5631v2`): `fullsymmetry.txt` and `rotationalsymmetry.txt` at <https://arxiv.org/abs/1411.5631>.

Thirteen verified positive-interior (PI) rules from the author's ancillary files are included (barycentric coordinates `(a, b, c)` mapped to `(a, b)` on the atlas reference triangle `(0, 0), (1, 0), (0, 1)`, weights multiplied by `1/2`):

- **Fully symmetric (`full`)** from `fullsymmetry.txt` (4 rules): degrees 21 (87 nodes), 22 (96 nodes), 23 (102 nodes), and 24 (112 nodes).
- **Rotationally symmetric (`chiral`, C3)** from `rotationalsymmetry.txt` (9 rules): degrees 17 (57 nodes), 18 (66 nodes), 19 (70 nodes), 20 (78 nodes), 21 (85 nodes), 22 (93 nodes), 23 (100 nodes), 24 (109 nodes), and 25 (117 nodes).

Excluded entries from the ancillary files:

- Non-PI rules (`NI` or `PO`) in `fullsymmetry.txt` and `rotationalsymmetry.txt`.
- The five PI entries of degrees 10, 11, 13, 15, and 16 (24, 27, 36, 46, and 52 nodes) in `rotationalsymmetry.txt`, whose published numbers have a monomial moment residual of about `2.4e-11` (above the atlas tolerance of `1e-11`, as also noted in A. Sommariva's collection and in `quadpy`).

Note on S.-A. Papanicolopulos, *Efficient computation of cubature rules with application to new asymmetric rules on the triangle*, J. Comput. Appl. Math. 304 (2016), 73–83 (DOI: `10.1016/j.cam.2016.03.013`): all three published asymmetric rules (degrees 11, 20, and 22 with 26, 77, and 92 nodes) are of PO quality (points outside the triangle) and are therefore not included here.

Regeneration command:

```bash
python code/import_taylor_papanicolopulos.py --families papanicolopulos_2016
```
