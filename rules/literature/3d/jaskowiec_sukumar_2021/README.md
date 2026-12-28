# Jaśkowiec–Sukumar 2021 (Cube, Fully Symmetric)

Fully symmetric positive-interior (PI) cubature rules on the reference cube $[-1, 1]^3$ (volume $8$) from:

> J. Jaśkowiec, N. Sukumar: Addendum to the paper “High-order symmetric cubature rules for tetrahedra and pyramids”. *International Journal for Numerical Methods in Engineering* 122(7) (2021), 1875–1883. <https://doi.org/10.1002/nme.6600>

## Source and Normalization

- **Supplementary archive:** <http://dilbert.engr.ucdavis.edu/~suku/quadrature/supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz> (inner archive `cubatures_symm_repository_addendum.tar.gz`, directory `cubatures_hex_sym_repository/`).
- **Convention:** The published 128-digit tables use the biunit cube $[-1, 1]^3$ with weights normalized to sum to $1$. Coordinates are rounded to IEEE 754 binary64 without modification; weights are multiplied by $8$ in decimal arithmetic before rounding to binary64 so that $\sum_i w_i = 8$.
- **Importer:** [`code/import_jaskowiec_2021_cube.py`](../../../../code/import_jaskowiec_2021_cube.py):
  ```bash
  python code/import_jaskowiec_2021_cube.py --archive supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz --variant sym
  ```

## Included Rules (9)

All 9 included rules satisfy full octahedral symmetry ($O_h$, order 48), have positive weights and strictly interior nodes, achieve monomial moment residuals $\le 10^{-15}$, and pass `tools/verify_rigorous.py --strict`.

| Degree | Points | Symmetry | Source file |
|---:|---:|---|---|
| 5 | 14 | `full` ($O_h$) | `cubature_hex_sym_p5_n14_expand.txt` |
| 7 | 34 | `full` ($O_h$) | `cubature_hex_sym_p7_n34_expand.txt` |
| 9 | 58 | `full` ($O_h$) | `cubature_hex_sym_p9_n58_expand.txt` |
| 11 | 90 | `full` ($O_h$) | `cubature_hex_sym_p11_n90_expand.txt` |
| 13 | 154 | `full` ($O_h$) | `cubature_hex_sym_p13_n154_expand.txt` |
| 15 | 256 | `full` ($O_h$) | `cubature_hex_sym_p15_n256_expand.txt` |
| 17 | 346 | `full` ($O_h$) | `cubature_hex_sym_p17_n346_expand.txt` |
| 19 | 454 | `full` ($O_h$) | `cubature_hex_sym_p19_n454_expand.txt` |
| 21 | 580 | `full` ($O_h$) | `cubature_hex_sym_p21_n580_expand.txt` |

## Excluded Rules (1)

- **Degree 3 ($n = 6$, `cubature_hex_sym_p3_n6_expand.txt`):** The six published nodes are the cube face centres $(\pm 1, 0, 0)$, $(0, \pm 1, 0)$, $(0, 0, \pm 1)$ on the boundary with weights $4/3$. Because `tools/verify_rigorous.py --strict` fixes boundary coordinates on the faces, the symmetry-reduced system has 2 moment equations and only 1 unknown (the weight), so the Krawczyk existence test does not succeed (`more equations (2) than unknowns (1)`).
