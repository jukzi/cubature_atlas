# Warm cylinder/cone reductions

## Cone

- q6/28 (proven pending #2946) →27→26→25→24→23: release all symmetry, merge nearest mass-weighted centroids, analytic Cartesian Zernike / collapsed Jacobi LM. Explicit interior map margin 1e-7 avoids boundary-saturated exact trials. q23 norm 1.85e-15, stock numerical and Krawczyk PI pass; q22 failed 12 initial + 30 extra fits (best norm .232).
- q9/58 (main) → q8/44 (norm 3.59e-14), q43 failed 8+25 ranked trials (best .1013); same-degree q9/57 (norm 1.83e-13), q56 failed 12 trials (best .0577). All accepted rules passed numerical and unchanged Krawczyk PI checks.

## Cylinder

- q9/53 (proven pending #2946) →51 with central inversion only (norm 2.21e-15); q49 failed 12 fits, best .05564. Stock numerical and symmetric Krawczyk PI pass.
- q8/45 C3 triangle-ring merge to42 has too few orbit unknowns (56 <57); C3 ring-to-axis demotion to43 failed best .3920; free merge to44 failed best .2406. Higher q9/51→q8/50 after releasing symmetry failed best .1042. Do not retry those unchanged layouts blindly.

- Higher degrees: q11/90 (proved pending #2946)→88 using adaptive orbit-mass continuation, then 88→86→84→82 with physical-polar reflective trust regions; final norm 2.66e-15, 161 invariant equations / 164 unknowns, stock PI and interval checks pass. Ordinary q80 central deletion would have 160 unknowns; q81 center-demotion (20 tries) failed best norm .0102883. Direct q88 merges (24 trials) best .01436 and mapped orbit fade toward q86 (15 tries) stalled at stage norm 8.998e-5.
- q10/75 same-degree C2 merges to73 (24 tries) best .1957; C2 mapped fading toward73/74 stalled at stage norm .00110/.00174, polar fading .000412/.000428; free mapped fading toward74 (12 trials) best .000809. Instead release symmetry from q11/82, solve degree10, and remove sequentially to73 (norm 1.95e-15, stock numerical and rigorous PI pass). q72 (16 tries) failed best .00191108. These are improvements over pending Atlas counts, not a minimality assertion.

- Cylinder q12 from proved q11/82: central pair split to136 (seed20261355), polar target homotopy t=.25,.6,.95,1 exact; central fading to134→132→130→128, eight q126 central fades best stage norm5.55e-5. Release symmetry and merge to127→126→125 (norm2.27e-15; stock mono2.83e-16, margin .00177; local Krawczyk PI pass). No further free deletion within budget; no minimality claim.

## Higher-degree cone

- q10 cold D4 direct Jacobi scan from73 best norm .04195 after90s, q11 from91 best .08665 after90s. Instead split proven q9/57 into88 (seed20261352), full mapped fit exact, then warm merges to76 and reflective cone polar fading to75→74 (norm2.28e-15, stock numerical and Krawczyk PI pass). q75 mapped rejected 16; further q73 polar fade timed out stage norm8.77e-5. Initial q10/82 split homotopy failed, reaching t=.778 even with intermediate states allowed; final threshold unchanged.
- q11 from q10/75 split104 (seed20261353), mapped fit exact; consecutive warm merges to93 (norm6.64e-15, numerical and Krawczyk PI pass). q92 direct attempts failed; polar fade stage reached2.71e-10 but timed out after70s, no exact candidate. These fill missing degrees, not a minimality assertion.

- Cone q12 from proved q11/93 split to132 (seed20261354): direct mapped Zernike-Jacobi fit, 1000 iterations, best norm .987418, no candidate; do not repeat this unchanged split/direct route.
- Cone q12 PI extension from proven q11/93 via mass-preserving split nodes to144 (seed20261356), staged physical polar moment homotopy t=.25,.6,.95,1 reached orthogonal norm1.74e-15; free polar centroid elimination 144→129→125→123, 21 successful removals, final orthogonal norm2.54e-15, normalized monomial residual2.12e-16, margin1.28e-5, minw9.56e-4. First q128 attempt norm3.445e-14/180 iterations before deadline, subsequent 128 accepted with fresh normalized source and 300-iteration budget. q122 attempt best2.314e-6 after 300 iterations, no candidate; do not blindly repeat. Existing solver and continuation code #2954, no new changes required. CI strict proof pending.

- Cylinder q13 PI 128 from exact central inversion of q12/128 intermediate (q12 seed20261355, 136→134→132→130→128 central polar mass continuation). All odd total degree 13 moments cancel; 252 invariant eq/256 unknown, rank252 (orthogonal physical-polar Jacobian condition 3235), norm2.85343e-15, stock mono7.06790e-17, next degree mono3.05817e-5, margin .0002927031, minw .01032821, separation .22047977, sumw^2 .44687829, stock PI 1/1. No previous q13 Best PI; no claim of global minimality. q13/126 direct central merges 20 tries best2.05068e-4; q13/127 direct center demotion 20 tries best1.02525e-3; straight-line pair-to-center adaptive continuation nine attempts best accepted displacement8.75% only; q13/130 center demotion to129 exact in2.82s, then q13/128 center fade best1.44331e-4, three q127 pair fades best4.49365e-4. No smaller result; no tolerance changes. CI strict proof pending.
