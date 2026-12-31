# Search notes: tesseract

## Tried without gain

- Tesseract EQW q11 signed-permutation Z8 orbit solver (invariant Legendre, q5 calibration 1.4e-13) found 624→616→614 after central release; stock residual2.22e-16, but 60% above estimate383, not submitted. N612 collapsed pairs; cold N400–608 and central warm480 fail (best .0778); q10 warm split390–414 best .0949. Revisit compact orbit structures rather than repeating these starts.

- Embedded q4/6: warm exact high43 + lower16 union, joint positive perturbation, and high-only elimination H59→58→57, K16 shared. H56 failed .02633; split warm H53/K20 best .006144. Stock upper3.94e-15, strict joint lower2.39e-15 distance2.29e-12; seed721, `embedded_union_warm.py`.

- Equal-weight q5/25 center-mass fade using antipodal Legendre row-space fit (`box_equal_warm_degree.py`, seed1311) reached relative center mass .5 to machine precision but failed at .4 (best orthogonal max .003816); no q5/24.

- Fully symmetric q9, B4 Legendre orbit LP elimination (seed1401) reached 201 from 688, worse than Frontin's 160. Exact source160 has 12 invariant moments and 13 unknowns; warm orbit demotion/exchange (seed1402, 55s) no smaller fit. q11 source272 has 18 eq/18 unknowns; no useful short warm mutation. Companion `four_d_sym_warm_hop.py` reconstructs source orbits; no production change needed without a hit.
- EQW q5 N24 (12 antipodal pairs) Latin-hypercube randomized starts, analytic Legendre least squares (seed1405, 50s) best max orthogonal residual .0196277. q4 N18 from proven19 single-node mass-fade all deletions (seed1406) reached intermediate fade=.75 with residual below 2e-12 but smallest true equal endpoint .00401167; no new candidate. Scratch replay `tesseract_eqw24_cold.py`, `tesseract_eqw4_fade.py`.

- Interpolation q12/13/14: signed coordinate permutations of one compact proven PI source (q12/373, q13/416, q14/616), then positive QR-pivot support reduction to exactly dim(P_n)=1820/2380/3060; independent stock residuals ≤1.39e-15, rank conditions 2.37e4/1.11e5/3.45e4. q13 six copies (2496 points) failed rank due to central parity; eight copies (3328) worked. In-place pivoted Householder QR avoids forming Q and reproduces the q12 JSON bit-for-bit. `four_interp_compact_mix.py`.

- Positive complete-polynomial interpolation q1–11: mixture of exact Gauss products, QR rank selection and positive simplex pivots followed by square Legendre moment solve. Counts 5,15,35,70,126,210,330,495,715,1001,1365 attain dim(P_q); smaller supports cannot be unisolvent. Two-grid mixture sufficient at q10–11, q11 condition11862.74, residual9.975e-16. `code/four_interpolation_eliminate.py`.
