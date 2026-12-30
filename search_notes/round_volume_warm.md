# Warm cylinder/cone reductions

## Cone

- q6/28 (proven pending #2946) →27→26→25→24→23: release all symmetry, merge nearest mass-weighted centroids, analytic Cartesian Zernike / collapsed Jacobi LM. Explicit interior map margin 1e-7 avoids boundary-saturated exact trials. q23 norm 1.85e-15, stock numerical and Krawczyk PI pass; q22 failed 12 initial + 30 extra fits (best norm .232).
- q9/58 (main) → q8/44 (norm 3.59e-14), q43 failed 8+25 ranked trials (best .1013); same-degree q9/57 (norm 1.83e-13), q56 failed 12 trials (best .0577). All accepted rules passed numerical and unchanged Krawczyk PI checks.

## Cylinder

- q9/53 (proven pending #2946) →51 with central inversion only (norm 2.21e-15); q49 failed 12 fits, best .05564. Stock numerical and symmetric Krawczyk PI pass.
- q8/45 C3 triangle-ring merge to42 has too few orbit unknowns (56 <57); C3 ring-to-axis demotion to43 failed best .3920; free merge to44 failed best .2406. Higher q9/51→q8/50 after releasing symmetry failed best .1042. Do not retry those unchanged layouts blindly.
