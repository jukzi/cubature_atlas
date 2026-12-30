# Torus cubature search notes

- q9/60 (#2936) → q8/44 (seed807) and q9/50 (seed907) using `torus_compact_reduce.py` (pending #2929); q8/43 missed (whitened norm0.00770), q9/49 missed (0.08527), 25 central-pair fits q9/48 missed (0.09608). Raw moment polish with `round_domain_warm_reduce.py` brings residuals from 1.57e-12→1.15e-14 and 5.53e-13→2.59e-14; q9 exactly antipodal pairs.
- Degree 15 EQW seed 2026123015: reduced-basis polish gives 220 nodes (stock 3.513e-12); Fourier convergence of 212 nodes (3.666e-15) previously failed full monomials (2.469e-9). Full normalized-monomial row-scaled polish yields 212 nodes (8.999e-17), same seed; repeated 206–210 fits failed, best scaled norm1.132e-4 at210. CI strict proof pending; no claim of optimality.
