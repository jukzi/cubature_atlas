# Search notes: pentatope

- Pentatope EQW q9: q8/256 first 52 approximate C5 representatives + Dirichlet orbit additions, orthonormal moment residual continuation. 325 direct failed max .000916; 350→345→340→335, 330 whole orbit failed best .000105. Asym affine LM removal 335→332, 331 abrupt failed 3.87e-6; weighted continuation 332→331, spread polish .002275→.003064. 330 weighted fade failed best 2.10e-5. Stock family PASS, equal weights exact, independent 715 normalized moments max9.11e-15, stock residual8.33e-16, min barycentric margin1e-4. 331 is 27% above heuristic261; no optimality claim. Scripts pentatope_equal_continue.py and pentatope_equal_release.py.

- EQW q10/q11 C5 trial (analytic Dubiner L2 normalization, invariant SVD, 200/272 equations): q10 TW12/455 systematic weighted resampling to N=420,450,480,500, first target continuation t=.3 failed, best residual 1.587e-3 at480. Earlier exact q9/335 C5 plus Dirichlet additions N420–550, best reached target t=.6 at500/525/550, then t=.85 failed .02598/.01648/.01376. TW10/250 split each prior orbit proportional to weights and continuously equalize: N420 reached t=.35 then failed .0006774, 480 reached .45 then failed .0006639, 550 reached .65 then failed .0042178; none actual equal. q11 analogous TW11/340 with nearest mass allocation N540/600/675 reached .35/.45/.55 then failed .0013594/.0028149/.0025029. q10 zero-weight orbit additions from q9/335 with simultaneous degree/weight homotopy N450/525 reached .16/.55 then failed .0003047/.0031828. No valid candidate; don't blindly repeat. Scratch /tmp/r2125-penta/pentatope_equal_tw_warm.py is experimental, no production code needed.

- Embedded q5/3: H30→28, K25→24; inward simplex chart and direct shared layouts (margin .00846), strict joint distance 1.86e-10. H27 best .000403; H28/K23 best 5.07e-6. q3 H8/K2 numerical but joint proof failed. `embedded_layout_search.py`.

- Embedded q1/3 H9/K2/S1 (10 total evaluations), q2/4 H16/K6/S4 (18), q4/6 H46/K18/S6 (58): successive physical-node sharing with positive chart/weight floor, q6 damped row-space Newton (`embedded_partial_merge.py`, seeds1212/1201/1209). Stock residuals4.16e-17/7.79e-15/3.55e-16; joint lower bounds1.6e-16/9.36e-15/5.48e-16 and distances3.41e-15/1.63e-10/1.27e-12. Upper proof CI pending. Smaller unions q3 U9 exact numeric but rank deficient/strict failure (H8/K2/S1); q4 U17 best.04207; q6 U57 best6.934e-4.

- Embedded q4/6: split warm H53/K18 failed .03389; exact q6/43 and q4/16 warm union H59 missed8.169e-11 before initial fit deadline. q2/4 H17/K6 failed .01883; existing H16/K15 is preferable in union count.

- EQW q4 22→21, asymmetric mass-ramp and positivity penalties (`pentatope_equal_release.py`, seed1407, 26 attempted removals), best max residual .0196455 and collapsed pairs/exterior nodes; no candidate. Do not retry the same unperturbed starts.

- Interpolation q12/13: combine proven compact S5 q18/1535 with an exact 7^4 Duffy Gauss-Jacobi interior product, then positive QR-pivot support reduction to dim(P_n)=1820/2380. Independent stock residuals ≤8.33e-16, condition1.66e4/8.61e4 and minima of weights9.10e-8/3.70e-8. `four_interp_compact_mix.py`.

- Embedded q4/2 H18/K5 full shared numeric residual9.91e-13, H17/K5 deletion best .02225; no smaller union than existing H16/K15, withheld.
- Prune H16/K15 at fixed H16: K14 failed best 1.910e-8; no numerical improvement.

- Positive complete-polynomial interpolation q2–11: mixed exactly integrating Duffy Gauss-Jacobi grids, cyclic barycentric permutations, QR rank selection and positive simplex pivots followed by square orthogonal moment solve. Counts 15,35,70,126,210,330,495,715,1001,1365 attain dim(P_q); smaller support cannot be unisolvent. Three grids through q9, two grids at q10–11 (three-grid q10 exceeded the short run budget). Stock numerical checks pass; q11 condition 184022, residual 5e-16. `code/four_interpolation_eliminate.py`.

- Interpolation q14: mixture of exact compact PI q14–18 (5016 points) failed rank (scaled QR diagonal 5.31e-15). Compact q18/1535 plus exact 8^4 Duffy Gauss-Jacobi interior product (5631 points) reduced to dim(P_14)=3060, stock residual4.996e-16, condition1.3933e5, minw1.80e-8, strict interior margin1.8544e-4. `four_interp_compact_mix.py` seed1602; #3964.

- Interpolation q12/13/14 CI failures: generic monomial Jacobian ill-conditioned (q12 5.9e13, q14 4.4e15); retain original nodes and use the square homogeneous-Jacobi system in weights only. Rigorous Arb enclosures, positivity and a strict weight-distance bound, followed by the unchanged exact stored residual check; fallback to the original proof path on failure. q12 complete proof passes (82.01s, stored residual 3.12e-16, distance 1.56e-16); q13/q14 not yet certified.
- EQW q11 seed41 C5 N900 failed,975→940, seed9449 margin-constrained single deletions 940→935, residual1.67e-16 sep2.10e-4; N934 missed3.62e-6. Independent larger option than pending failed-proof #3802, not a proof replacement.

- Embedded q7/9 Cartesian partial coalescence from exact PI9/146 and PI7/67: H150/K72 split starts best .002187, H146/K67 start .005157; first sharing failed.

- Embedded q7/9 exact symmetric q9/151 and q7/70 first coalescence H151/K70 U220 best1.262e-8; split H158/K72 U229 best5.268e-5, no accepted pair.

- EQW p12/1651 and p13/2281, C5 cycles plus one centroid: generic monomial proof failed at condition 1.7e14; orthogonal invariant Jacobians condition 1.26e3/1.03e4. Contract barycentric representatives by 2e-5 towards the centre and re-fit with fixed equal weights (`pentatope_equal_inward.py`); strict PI residuals 9.74e-17/2.30e-16, interior margins 1.12e-5/1.83e-5, witness distances 7.14e-12/3.66e-10. The C5 verifier now also constrains one matched exact centroid.

- Full S5 PI p27/N6290 (#3518): catching complete orbits before the much larger C5 system and using normalized symmetric homogeneous Bernstein monomials with Arb box Jacobians proves all 480 invariant moments (491 unknowns) in 22.5s, stored residual ≤1.6e-15, witness distance ≤3.3e-16. The exact perturbation bound covers every stored monomial, not just orbit averages; the original JSON is unchanged.
