# Sphere search notes

## Antipodal PI records

- Warm Lebedev antipodal reduction with analytic harmonic Jacobian, positive log weights and actual pair removal (`code/sphere_grid_search.py --mode central --from-rule ...`) produced q23/186, q29/292, q31/334 and q41/582.
- Degree35: warm Lebedev434 →424, then fixed pair-mass homotopy with variable node positions (`code/sphere_antipodal_fade.py`) →422. Degree47: direct Fibonacci grid at target754 worked (seed44); warm Lebedev and direct orbit exchange missed. Genuine pair elimination tested; rank guards are not global impossibility proofs.
- Full-symmetry attempts q41/47 with orbit exchanges and compact grids did not beat the literature. Equal-weight q15/118 and q19/190 resisted warm deletion, antipodal grids, proper icosahedral and cyclic variants (best norms 0.00363 and 5.39e-5); equal weights must remain exact.
