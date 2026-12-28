# Jaśkowiec–Sukumar 2021 (Cube, Non-Symmetric)

Non-symmetric positive-interior (PI) cubature rules on the reference cube $[-1, 1]^3$ (volume $8$) from:

> J. Jaśkowiec, N. Sukumar: Addendum to the paper “High-order symmetric cubature rules for tetrahedra and pyramids”. *International Journal for Numerical Methods in Engineering* 122(7) (2021), 1875–1883. <https://doi.org/10.1002/nme.6600>

## Source and Normalization

- **Supplementary archive:** <http://dilbert.engr.ucdavis.edu/~suku/quadrature/supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz> (inner archive `cubatures_nsymm_repository_addendum.tar.gz`, directory `cubatures_hex_nsym_repository/`).
- **Convention:** The published 128-digit tables use the biunit cube $[-1, 1]^3$ with weights normalized to sum to $1$. Coordinates are rounded to IEEE 754 binary64 without modification; weights are multiplied by $8$ in decimal arithmetic before rounding to binary64 so that $\sum_i w_i = 8$.
- **Importer:** [`code/import_jaskowiec_2021_cube.py`](../../../../code/import_jaskowiec_2021_cube.py):
  ```bash
  python code/import_jaskowiec_2021_cube.py --archive supplement_cubatures_symm_nsymm_prismcubepyr.tar.gz --variant nonsym
  ```

## Included Rules (17)

All 17 included rules have positive weights and strictly interior nodes, achieve monomial moment residuals $\le 2.3 \times 10^{-16}$, and pass `tools/verify_rigorous.py --strict`.

| Degree | Points | Symmetry | Source file |
|---:|---:|---|---|
| 1 | 1 | `full` ($O_h$) | `cubature_hex_nsym_p1_n1.txt` |
| 2 | 4 | `none` ($C_1$) | `cubature_hex_nsym_p2_n4.txt` |
| 3 | 6 | `central` ($C_i$) | `cubature_hex_nsym_p3_n6.txt` |
| 4 | 10 | `none` ($C_1$) | `cubature_hex_nsym_p4_n10.txt` |
| 6 | 23 | `none` ($C_1$) | `cubature_hex_nsym_p6_n23.txt` |
| 8 | 43 | `none` ($C_1$) | `cubature_hex_nsym_p8_n43.txt` |
| 10 | 73 | `none` ($C_1$) | `cubature_hex_nsym_p10_n73.txt` |
| 11 | 93 | `none` ($C_1$) | `cubature_hex_nsym_p11_n93.txt` |
| 12 | 115 | `none` ($C_1$) | `cubature_hex_nsym_p12_n115.txt` |
| 13 | 142 | `none` ($C_1$) | `cubature_hex_nsym_p13_n142.txt` |
| 14 | 173 | `none` ($C_1$) | `cubature_hex_nsym_p14_n173.txt` |
| 15 | 206 | `none` ($C_1$) | `cubature_hex_nsym_p15_n206.txt` |
| 16 | 245 | `none` ($C_1$) | `cubature_hex_nsym_p16_n245.txt` |
| 17 | 287 | `none` ($C_1$) | `cubature_hex_nsym_p17_n287.txt` |
| 18 | 335 | `none` ($C_1$) | `cubature_hex_nsym_p18_n335.txt` |
| 19 | 388 | `none` ($C_1$) | `cubature_hex_nsym_p19_n388.txt` |
| 20 | 446 | `none` ($C_1$) | `cubature_hex_nsym_p20_n446.txt` |

## Excluded Rules (3)

The following three published tables fail `tools/verify_rigorous.py --strict` without altering the published node sets and are therefore excluded:

- **Degree 5 ($n = 15$, `cubature_hex_nsym_p5_n15.txt`):** Five nodes lie on a common line through the origin, producing a rank-deficient moment Jacobian ($\text{cond} \approx 1.9 \times 10^{18}$), so the Krawczyk existence test fails (`Jacobian too ill-conditioned in this basis`).
- **Degree 7 ($n = 31$, `cubature_hex_nsym_p7_n31.txt`):** Node 13 has a vanishing weight ($\approx 1.4 \times 10^{-198}$ before scaling, $1.1 \times 10^{-197}$ on $[-1, 1]^3$), making the moment Jacobian singular ($\text{cond} \approx 6.0 \times 10^{208}$).
- **Degree 9 ($n = 57$, `cubature_hex_nsym_p9_n57.txt`):** Nodes 11, 40 and 51 have vanishing weights ($\approx 1.5 \times 10^{-193}$ to $3.6 \times 10^{-193}$ before scaling), making the moment Jacobian singular ($\text{cond} \approx 4.3 \times 10^{208}$).
