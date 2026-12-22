# Taylor (2008) — Asymmetric Triangle and Square Rules

Published source:

- M. A. Taylor: *Asymmetric cubature formulas for polynomial integration in the triangle and square*. J. Comput. Appl. Math. 218(1) (2008), 184–191. DOI: <https://doi.org/10.1016/j.cam.2007.04.050>.

All five positive-interior (PI) asymmetric rules printed in Appendix A (pp. 188–191) are reproduced verbatim (17 significant digits):

- **Triangle** `(0, 0), (1, 0), (0, 1)` (area `1/2`): degrees 10 (24 nodes), 11 (27 nodes), and 12 (32 nodes). In Appendix A, coordinates are given in the unit right triangle and weights sum to `2`; the importer divides the triangle weights by `4` to match the atlas reference area `1/2`. The three triangle rules also match A. Sommariva's `set_taylor_standard.m` bit-for-bit.
- **Square** `[-1, 1]^2` (area `4`): degrees 10 (22 nodes) and 12 (31 nodes), used directly in the published coordinates and weights (weight sum `4`).

Regeneration command:

```bash
python code/import_taylor_papanicolopulos.py --families taylor_2008
```
