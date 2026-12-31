# Search notes: tesseract

## Tried without gain

- Tesseract EQW q11 signed-permutation Z8 orbit solver (invariant Legendre, q5 calibration 1.4e-13) found 624→616→614 after central release; stock residual2.22e-16, but 60% above estimate383, not submitted. N612 collapsed pairs; cold N400–608 and central warm480 fail (best .0778); q10 warm split390–414 best .0949. Revisit compact orbit structures rather than repeating these starts.

- Embedded q4/6: warm exact high43 + lower16 union, joint positive perturbation, and high-only elimination H59→58→57, K16 shared. H56 failed .02633; split warm H53/K20 best .006144. Stock upper3.94e-15, strict joint lower2.39e-15 distance2.29e-12; seed721, `embedded_union_warm.py`.

- Equal-weight q5/25 center-mass fade using antipodal Legendre row-space fit (`box_equal_warm_degree.py`, seed1311) reached relative center mass .5 to machine precision but failed at .4 (best orthogonal max .003816); no q5/24.
