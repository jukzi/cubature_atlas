# Search notes: tesseract

## Tried without gain

- Tesseract EQW q11 signed-permutation Z8 orbit solver (invariant Legendre, q5 calibration 1.4e-13) found 624→616→614 after central release; stock residual2.22e-16, but 60% above estimate383, not submitted. N612 collapsed pairs; cold N400–608 and central warm480 fail (best .0778); q10 warm split390–414 best .0949. Revisit compact orbit structures rather than repeating these starts.

- Embedded q4/6: warm exact high43 + lower16 union, joint positive perturbation, and high-only elimination H59→58→57, K16 shared. H56 failed .02633; split warm H53/K20 best .006144. Stock upper3.94e-15, strict joint lower2.39e-15 distance2.29e-12; seed721, `embedded_union_warm.py`.

- Equal-weight q5/25 center-mass fade using antipodal Legendre row-space fit (`box_equal_warm_degree.py`, seed1311) reached relative center mass .5 to machine precision but failed at .4 (best orthogonal max .003816); no q5/24.

- Fully symmetric q9, B4 Legendre orbit LP elimination (seed1401) reached 201 from 688, worse than Frontin's 160. Exact source160 has 12 invariant moments and 13 unknowns; warm orbit demotion/exchange (seed1402, 55s) no smaller fit. q11 source272 has 18 eq/18 unknowns; no useful short warm mutation. Companion `four_d_sym_warm_hop.py` reconstructs source orbits; no production change needed without a hit.
- EQW q5 N24 (12 antipodal pairs) Latin-hypercube randomized starts, analytic Legendre least squares (seed1405, 50s) best max orthogonal residual .0196277. q4 N18 from proven19 single-node mass-fade all deletions (seed1406) reached intermediate fade=.75 with residual below 2e-12 but smallest true equal endpoint .00401167; no new candidate. Scratch replay `tesseract_eqw24_cold.py`, `tesseract_eqw4_fade.py`.

- Interpolation q12/13/14: signed coordinate permutations of one compact proven PI source (q12/373, q13/416, q14/616), then positive QR-pivot support reduction to exactly dim(P_n)=1820/2380/3060; independent stock residuals ≤1.39e-15, rank conditions 2.37e4/1.11e5/3.45e4. q13 six copies (2496 points) failed rank due to central parity; eight copies (3328) worked. In-place pivoted Householder QR avoids forming Q and reproduces the q12 JSON bit-for-bit. `four_interp_compact_mix.py`.

- Embedded q5/3: direct shared layouts H24/K8 (upper source q5/21), then high-only deletion and nearest upper-neighbour mass transfer H24→23. Stock residual2.22e-16, interior margin.04367, min weight.5393, separation1.05758; strict joint-central proof distance3.24e-15, stored bound1.31e-16. K7/H24 failed best .171; H22/K8 failed best .08298 and H21/K8 antipodal high-only pair removal best .11818. `embedded_layout_search.py`, `embedded_4d_drop.py`.
- Embedded q4/2: H18/K5→17/K5 but H16/K5 best .0190 failed. Instead prune existing H16/K15 PI metadata to K9 at fixed H16; stock residual3.36e-13, margin1.75e-6 and strict joint distance1.63e-10. Nine K8 trials failed, best .0008027. Use `embedded_lower_prune.py`.

- Positive complete-polynomial interpolation q1–11: mixture of exact Gauss products, QR rank selection and positive simplex pivots followed by square Legendre moment solve. Counts 5,15,35,70,126,210,330,495,715,1001,1365 attain dim(P_q); smaller supports cannot be unisolvent. Two-grid mixture sufficient at q10–11, q11 condition11862.74, residual9.975e-16. `code/four_interpolation_eliminate.py`.

- Interpolation q15: eight signed coordinate permutations of compact PI q15/690 form exact 5520-node pool, reduced to dim(P_15)=3876 (rank floor). Stock residual2.22e-15, condition3.0966e4, minw5.9849e-6, margin9.9968e-7, separation.0366594. `four_interp_compact_mix.py` seed1603; #3973.

- Embedded q5/7: warm union of PI52+PI21, H73→72→71 K21 all shared, upper/lower residual ≤1.11e-16, margin7.28e-5,minw8.06e-6. H70 best .00272; central H69 minw2.92e-12 withheld. `embedded_union_warm.py` seed2102; #3993.
- EQW q11 612→608 antipodal Legendre warm deletion, best3.15e-13 but near duplicate sep1.08e-6; N610 best1.79e-4, no submission (`box_equal_warm_degree.py` seed2101).
- Embedded q6/8 H105/K47/S9/U143 seed2202, partial guarded PI8/100+PI6/43; joint proof passed locally, upper strict pending. U142 missed8.22e-5; H104 and K46 failed2.69e-4/8.38e-4.

- Embedded q7/9 centrally symmetric warm union (PI9/119 and PI7/52), high-only orbit removal 171→169→167→165, H163 residual1.82e-4. H165/K52 stock upper6.66e-16, lower1.11e-16, but joint orthogonal Jacobian rank deficient (min singular1.23e-16 vs next .00397); strict proof not established, withheld. `embedded_tesseract_central_union.py`, seed2304.

- q7/9 H165/K52 rank release: add two lower antipodal orbits with opposite deficient left-singular projections and balanced starting weights, then refit to H165/K56 full shared, U165. Stock upper5.55e-17 lower2.78e-16, joint strict lower3.1253e-16 dist6.91264e-12/425eq; Jacobian min singular .00396 vs 2.18e-16. H163 deletion best .001147, K54 best2.2659e-6 failed; `embedded_tesseract_rank_release.py` replay verified.
