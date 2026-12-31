# Torus cubature search notes

- q9/60 (#2936) → q8/44 (seed807) and q9/50 (seed907) using `torus_compact_reduce.py` (pending #2929); q8/43 missed (whitened norm0.00770), q9/49 missed (0.08527), 25 central-pair fits q9/48 missed (0.09608). Raw moment polish with `round_domain_warm_reduce.py` brings residuals from 1.57e-12→1.15e-14 and 5.53e-13→2.59e-14; q9 exactly antipodal pairs.
- Degree 15 EQW seed 2026123015: reduced-basis polish gives 220 nodes (stock 3.513e-12); Fourier convergence of 212 nodes (3.666e-15) previously failed full monomials (2.469e-9). Full normalized-monomial row-scaled polish yields 212 nodes (8.999e-17), same seed; repeated 206–210 fits failed, best scaled norm1.132e-4 at210. CI strict proof pending; no claim of optimality.
- Degree 17 EQW: original meridional powers lost numerical rank; equivalent Chebyshev span retains 272 nonconstant independent equations, orthonormal through q31 (sampled Gram error below 4e-15). New q17/274, Fourier residual 8.484e-14 and stock 3.375e-15; repeated 268–272 fits failed (best 8.320e-5 at 272). At q51 the Fourier Gram error rises to 2.23e-5; further weighted orthogonalization needed, do not claim high-degree accuracy.

- D2h warm product and plane demotion q17 360→232→208, q19 400→280→260; both below heuristic counts, stock residuals <2e-16. Further q17/204 and q19/256 fits failed .0014321/.00400049. Azimuth count must round up rather than down (`torus_d2h_warm.py`).

- Embedded q4/6: H32 fully shared K12–17, three separate compact high/low warm starts each; all missed within65s (best whitened infinity norm0.002576 at K15). Next try symmetry-based layouts, not identical unrestricted starts.

- Embedded q4/6: C3 azimuth orbit system with only frequencies divisible by 3 (seed20261231006) reduced 36→33 total nodes, then shared lower support 24→21. Rational stereographic torus-chart 220-bit QR Newton refinement; stock residuals <8.0e-17, rigorous upper2.7e-17, joint lower2.654e-17 and distance2.046e-13. H30/K24 failed .0881; H33/K18 failed .0521. `embedded_orbit_pairs.py`, `embedded_torus_polish.py`.

- Even q10/102, q12/146, q14/198, q16/258 and q18/326 EQW (and constant-density TW) from proven next odd 112/160/212/274/344 by Fourier parity release and balanced thinning, seed2026123110. Further point-count q10/101 norm7.845e-5, q12/145 3.887e-5, q14/197 9.980e-5, q16/257 7.937e-5, q18/325 3.032e-5 failed. Stock residual ≤1.36e-14, minsep≥.26667. Existing `torus_equal_release.py`.
