# Domains with the weight e^(−r²): line_gauss, plane_gauss, space_gauss, hyperspace_gauss

The whole space ℝ, ℝ², ℝ³ and ℝ⁴ with the weight function e^(−r²) = e^(−(x₁²+…+x_d²)) **in the integral**: a rule approximates
∫ f(x) e^(−|x|²) dx. The weight belongs to the integral, not to the rule; the weights of a rule add up to π^(d/2).
Do not confuse the domains with Gauss rules: Gauss–Hermite rules are only the optimal rules of the 1D case.

| Folder | ID | Dimension | Volume |
|---|---|---|---|
| `line_gauss` | `E1` | 1 | √π |
| `plane_gauss` | `E2` | 2 | π |
| `space_gauss` | `E3` | 3 | π^(3/2) |
| `hyperspace_gauss` | `E4` | 4 | π² |

## Conventions

- Moments: ∫ x^a e^(−|x|²) dx = ∏ Γ((aᵢ+1)/2) for all-even exponents, otherwise 0. The residual of the build is measured relative to this
  value, so that the large high-degree moments do not hide errors.
- There is no boundary: every node is inside (`I`), quality is `PI` or `NI`. Boundary-collocated families do not exist.
- Symmetry: the full group is the group of signed permutations, as for interval, ball and hyperball. For the plane the groups are
  those of the disk (`c<k>`, `d<k>`; even dihedral groups count as best symmetric); `tools/atlas_symmetry.py` (`LIKE`).
- Proof: `tools/gauss_weight_proof.py` proves by an orbit-reduced Krawczyk test (python-flint) that a solution of the moment equations
  lies within the stated distance of the stored rule. It uses the orthonormal Hermite basis, because the monomials are far too
  ill-conditioned for Gauss–Hermite rules with more than 30 points. The dispatch is in `tools/verify_rigorous.py`.
- Website: the figures show the nodes divided by their largest coordinate (frame ±1), always in Cartesian coordinates;
  size by weight is switched off. Products of Gauss–Hermite rules are the reference rules of the plane, space and hyperspace
  (computed in the browser, not stored).
- Examples tab: five test functions with exact reference integrals (`tools/precompute_reference_integrals.py`,
  `gauss_weight_references`).

## Positive interpolation support elimination

- Rotated exact Gauss–Hermite product feasible supports, QR and positive simplex pivots (`gaussian_interpolation_eliminate.py`) succeed where large LP timed out. E2 q10–20 exact ranks66–231 (cond5.25e4..3.005e9, residual≤8.65e-14), E3 q10–18 ranks286–1330 (cond2.47e5..5.78e9, res≤7.64e-14), E4 q9–12 ranks715/1001/1365/1820 (cond3.36e5..2.47e7, res≤4.84e-15). All stock family checks pass; exact lower rank excludes fewer nodes. q19/20 E3 not attempted.
- E4 B4 q11/200 by extending actual q9/152 orbit layout with three strata then reducing248→200, `gaussian_symmetric_extend.py`; strict residual≤2.2e-16, witness8.6e-12. N192/184/176 fail .0085218/.0111528/.0244347. Much smaller than pending spherical product576, not claimed global minimum.

## Literature families

- `gauss_hermite_1952` (`GH`, `line_gauss`): Gauss–Hermite rules with 1 to 100 points (degree 2m−1), 60 digits,
  `code/import_gauss_hermite.py`. Zeros tabulated by Salzer, Zucker and Capuano (1952).
- `vanzandt_gaussian_2019` (`VZG`, planes 2 to 4): rules of the problem E_n^{r²} of Van Zandt (ETNA 51, 2019), 32 digits,
  `code/import_vanzandt_gaussian.py quad.txt` (`quad.txt` is the ancillary file of arXiv:1712.07309).

## Atlas search families

- Interpolatory cubature is possible on Gaussian-weighted Euclidean spaces: the
  complete polynomial space of degree p has dimension binomial(p+d,d).
  Exactly that many distinct nodes with a full-rank Hermite evaluation matrix
  are required; fewer cannot interpolate all polynomials. Positive weights
  follow from a basic feasible moment representation on randomly rotated
  Gauss–Hermite product supports and extra random points
  (`code/gaussian_interpolation_search.py`). Rotation preserves the Gaussian
  measure, so each product support provides a feasible exact moment
  representation before the numerical LP and square weight solve.
- Equal weights are meaningful and must still satisfy the Gaussian moments;
  equal-weight quadrature can require many nodes because of Gaussian tails.
  Theoretical rule weights, by contrast, are undefined on these domains:
  the existing family prescribes a boundary-related geometric density, which
  is not the Gaussian weight function of the integral. Theoretical weights
  and boundary-collocated rules are not search targets for these domains.
- No numerical search is necessary in one dimension; the Gauss–Hermite
  reference family covers the optimal unconstrained quadrature.

## Native positive, signed and symmetric solvers

- For `plane_gauss`, Verlinden–Cools (1992), Theorems 1 and 4, §5 ([DOI](https://doi.org/10.1007/BF01385517)), excludes equality in Möller’s bound at degree 4k+1 for k=2..25. Hence N ≥ k(2k+4)+2 for degrees 9,13,…,101; the hypothesis allows signed weights. This result is not transferred to other dimensions or other radial measures.

- `code/gaussian_search.py` optimizes unconstrained nodes in normalized Hermite products with an analytic Numba Jacobian and positive, signed or fixed masses. The fully symmetric alternative `code/gaussian_symmetric_search.py` expands signed-permutation orbits (D4 in 2D) and fits nonredundant moments with analytic derivatives. Workspace budgets use available RAM. Both accept literature warm starts and target node counts; the line and inapplicable families are excluded by the dispatcher.
- Plane PI q8/16 and q10/23; next smaller attempts failed with normalized residuals .01198 and .0006686. Space PI q9/45–52 and hyperspace PI q7/51–54 numerical fits failed strict proof; do not repeat blindly (N44 .009688 and N50 .02437). Plane EQW q5/12 converged repeatedly to six nearly coalescent central nodes, withheld; N13 has separation .2169, N11 .04897 failed.
- Symmetric starts use exact signed-permutation orbit types, not bounded charts. Plane q5/9 and q9/20, space q5/14 and q9/53, hyperspace q5/24. Space q7/27 and hyperspace q7/49 reproduce Stroud up to rotation; retain original literature attribution instead.

## Joint embedded pairs

- `code/embedded_search.py` supports the 2D–4D Gaussian domains directly in unconstrained Cartesian coordinates, with positive independent upper/lower weights and shared-node constraints. Its normalized Hermite Jacobian uses the exact derivative h'_k = sqrt(2k) h_(k−1); neither coordinates nor starts are clipped to a bounded chart. The line remains a classical one-dimensional integration problem rather than a numerical search target.
- Degree 1/3 starts use the axial 2d-node rule (opposite pair for the lower formula). Other starts use existing literature or Atlas nodes, independently varied with an unchanged numerical and joint-certificate acceptance criterion.
- Joint PI fits (lower/upper degree, K/H) plane 2/4 3/7, 3/5 4/9, 4/6 6/14, 5/7 7/17; space 2/4 4/12. All shared-node proofs passed. One fewer total evaluation respectively failed best normalized residual .08394, .0004946, .009570, .009793 and .0002480. Space q5 6/19 had a numerical fit but no shared-node proof; withheld. Hyperspace q4 H15 with K5–7 failed .08308; plane q8 H21 with K10–12 failed .009572.

- Equal-weight row-space damped Hermite Newton (`gaussian_equal_row_newton.py`) with close-pair spreading (`gaussian_equal_row_spread.py`) improves E3 q9 732→589, q10 2800→2710 and E4 q8 1350→908. Smaller E3 q9/588 and E4 q8/907 had collapsing nodes (separation 2.55e−5/7.92e−5); E3 q10/2705 stalled at 2.26e−5. All selected stock checks passed, interval proofs pending.
- B4 positive invariant orbit LP from q17/5160, followed by nonlinear pruning (`gaussian_symmetric_prune.py`): q13/520 and q15/808, both exactly as many free orbit parameters as invariant equations (27/38). Further whole-orbit deletion would be underparameterized; q13 N504/496 best 1.06e−4/4.85e−4. Next try demotions or replacement strata, not repeated random extension.

- E3 interpolation q19/1540 and q20/1771 exact full polynomial ranks via rotated Hermite support elimination, conditions 1.0352e10/1.3888e11, stock residuals 2.15e-13/1.02e-13. q19/20 alternate seeds produced higher condition up to 9.46e11.
- Lower degree equal-weight warm deletion: E2 q8/203 from q9/225; q8/202 failed Hermite 7.64e-6. E3 q8/596 from q9/732 by ordinary warm fit to 619, random spreading, random deletion and minimum-norm Newton polish, final spreading. q8/595 repeated small residuals but collapsing nodes; not submitted. Nested source seed lists previously crashed gaussian_search.py in np.atleast_1d; preserve prior list and append seed directly.
- E3 symmetric q15/185 via extension, withheld (Pinkse q15/184). Pinkse orbit replacements 167–183 yielded best 6.08e-4. E4 symmetric q13 N288–424 extension from q11/200 best 1.039e-3; no candidate. E2 q13 D4 warm from non-D4 q15 not supported, cold N32–33 residual >4e-3. E4 q8 embedded H128/132 K46/50 dual even warm from Pinkse q9/116 and Van Zandt q6/43 exceeded per-fit soft budget before converging; no valid pair.

- Higher B4 degrees by positive invariant LP and whole-orbit pruning from q19/6240: q17/1376 and q19/1928 (seed1301/1302), stock residual≤1.94e-15. N1360/1312 and q19 N1864 had low invariant residuals but did not pass stock/symmetry validation; q17 N1368 1.60e-5, q19 N1896 9.24e-7.
- Nearby signed-permutation strata projection (`gaussian_symmetric_demote.py`) reduces E4 q13 520→488→449, stock residual6.11e-14; smaller N433/409 failed normalized residual9.94e-4/1.01e-3. Match donor absolute coordinates/radius, then refit with positivity.
- Antipodal degree lift, pair deletion and close-partner spreading (`gaussian_equal_central_lift.py`) give E2 q11/1156 and E4 q9/1032, stock residual≤1.14e-15, separations.00116/.00363. One-node-smaller odd counts1155/1031 failed Hermite1.33e-5/2.63e-5; N1154/1030 failed1.33e-5/4.25e-5. Unspread E4 q9/1100 collapsed to separation8.2e-11 despite exact moments.

- E3 equal weights q11: exact antipodal reflection of q10/2710 followed by warm pair deletion (`gaussian_equal_central_lift.py`, seeds1403–1406) gives N3112; releasing antipodality (`gaussian_equal_row_newton.py`, seed1407) reduces to N3111. Stock q11/3111 residual 1.53e-15, min separation .00309, equal weights. Direct antipodal assignment or direct degree elevation at N2600–2900 failed (best Hermite 1.85e-4); central N3110 and 3108 failed 1.84e-7 and 3.99e-6. Free N3110/3109/3105/3100 failed 9.02e-7/2.68e-6/1.32e-5/2.38e-5. E4 q11 replication from q9/1032 failed N4800 (2.44e-3), N4200 (1.22e-2).
- E4 q15 B4 808→721 by nearby orbit stratum demotion (`gaussian_symmetric_demote.py`, seed1410): replace (2,1) by origin and (1,), stock residual 4.78e-16, sep .3952, min w 6.26e-10. Smaller N641–713 failed; selected family check passed.

- E3 q3/5 K6/H15 and E4 q3/5 K8/H24: antipodal orbit expansion on the analytic Hermite pair Jacobian, axial lower start, `code/embedded_gauss_central_search.py` seed325. H14 (E3) missed .1045; E4 H23/H22 missed .06547/.09084. Strict joint distances 3.795e-14/1.10e-12. E4 q2/4 K7/H17 (H18→17, `code/embedded_gauss_warm_fit.py`): H16/K7–8 missed .0004701; H17/K6 numerical fits lacked joint proof. E3 q4/6 H27/K10 failed .015.
- E4 q9 fully symmetric 153→152, explicit B4 layout `1;1;4;2;3;3,1`, seed4021 (`code/gaussian_symmetric_layout_search.py`): N144/145 missed .0018552, N128 .023737; strict residual≤1.8e-16. E4 q8 interpolation N495 exact full-rank lower count, condition96231.24, residual5.55e-16; q9 N715 LP timed out. Warm E4 PI q6/N42 and q7/N48 missed .0002222/.03494; q7 EQW 64–76 and 100–112 missed .04981/.03687.
- E2 D4 q17/N64 (N61 failed .0001519); E3 B3 q13/N139 by demoting 48-point orbit to coordinate-plane 24-point orbit (165→164→163→139), N138 failed .0003339. Stock residuals1.45e-12/4.346e-16. E2 q7 EQW30–42 missed .02072; E3 q7 EQW60–81 .02715, symmetric q15/N250 .0007435. Existing exact compatible sources E2 q3/4,5/7,7/12,9/19,15/44 are better than new larger D4 starts; reuse those nodes and weights unchanged.

- E2 q7 56→55 using mixed angular C4/C8/C12 rings and radial moment solve, then successive Hermite pruning; residual3.60e-16, sep .012459, N54 best .000955 and smaller through31 failed. E3 q7 142→120 B3 equal orbit masses then prune/unrestricted minimum-norm polish; residual1.91e-16, sep .010676, N119 .00061614, N118 .00139998; N121 numerical outside stock tolerance. E4 B4 152–257 best .10755 no fit. `gaussian_equal_rings.py`, `gaussian_equal_orbits.py`, `gaussian_equal_prune.py`. All stock family checks pass; CI proof pending.

- QR support elimination q19/1540 and q20/1771 E3, exact rank, condition1.0156e10/6.22069e10, res8.50e-14/1.74e-13; E4 q13/2380 condition1.94e8, res9.29e-15. All stock family checks passed. E4 q14 exceeds assigned worker memory, not submitted. E4 q13 B4 warm q11/200 extension 287 fits N300–410 best .001039 at408; diverse starts .004046 N416, homotopy .0674 N464. No fit, no oversized product submitted.

- `embedded_gauss_odd.py` fits antipodal pairs in the even-total-degree Hermite basis. The lower support receives independent positive weights; both rules share physical nodes. On E2, q7/9 K14/H26 passed joint Krawczyk; H24 with K12/14/16 failed (best 3.28e-4); H26/K12 failed (1.82e-3).
- For E3 q5/7, independently warm high and low rules, randomly rotate the lower pattern, optimally match antipodal representatives and fit both. H34/K16 passed joint Krawczyk. H30/K22 best 1.68e-4 and H32/K22 best 2.37e-10; H32/K18 and H32/K24 were numerically exact but joint existence not certified.
- `embedded_gauss_even.py` uses unrestricted physical coordinates and normalized Hermite moments, analytical Jacobian and warm positive rules with light-node removal or weight-preserving splitting. E2 q6/8 H22/K12 passed the joint Krawczyk test; H20/K12,14,16 failed (best 6.86e-10); H21/K12,14,16 failed (best 1.15e-5).
- E3 q4/6 H28/K14 passed generic joint Krawczyk; H27/K12,14 failed best 1.08e-3, H27/K16 had a numerical solution but joint proof failed; H28/K12 failed best 2.89e-4.

- E2 embedded q9/11 K20/H38 joint strict distance3.61e-12; H36/K22 best2.5666e-4, H34/K22 best4.873e-4. Warm support reduction to q8/10 K18/H34 (embedded_gauss_warm.py) joint distance8.8125e-11; H33 best1.1896e-6 and H32 best0.005862. Direct q10 H32 best.0019448.
- E3 q7/9 K34/H68 joint distance1.058e-11; H66/K34 best.00260165, H64/K32 best.00641238. Warm lower-degree refit gives q6/8 K28/H58→57 joint distance2.417e-12; H56 best.00220528. E4 q4/6 dual warm from Van Zandt q6/43 and q4/16 yields K18/H54, joint distance2.53e-11; H52/53 warm timed out, H50 K18/20 best .01081/.01352. embedded_gauss_dual_even.py.

- E4 embedded q5/7 K26/H68: warm B4 q9/152 and joint lower q5/24, 76→72→70→68, strict joint distance1.294e-11. Direct H68 numerical and K24/H68 numerical failed strict joint proof; K22/H68 best.00017955; H66/K26 and K28 best1.22e-10/6.69e-10, H64/K28 .01615. E2 q11/13 K38/H54 from CHD87 q13/36 and joint lower q11/38, H58→56→54, strict joint distance1.72e-9; H52/50 numerical candidates rejected by stock geometry/weight or exact-degree check. K34/H54 best1.683e-5, K32 .00002960. E2 q12 H42–50/K28–32 missed best.00003009. E3 q10 H94–102/K46–48 timeouts; q11 H108–116/K54–56 largely timeouts (H112/K54 best.002704).
- E2 EQW q9: rounded antipodal mass allocation of B2 q9/19, N100 timeout, N130/160/190/220 best.01004/.00724/.00394/.00056338; N260 exact then sequential deletion to225. N224/223/222 failed (best3.973e-5/.00013596/.00024225). Equal-weight spreading + minimum-norm Newton polish improves separation from2.28e-5 to.00102946 at N225, stock residual6.58e-16, exactly equal weights. Replay Gaussian equal mass start, prune, and spread.

- E2 B2 q19 extension from q17/64, then stratum demotion (seeds1607,1609), reduces 80→76→72→69 versus pending100. Stock residual1.59e-15, minw1.29e-7, separation .683. E3 B3 q17 from Pinkse's immutable q19/354 via invariant LP/pruning and demotion+equilibrated SVD polish (seeds1610/1611), 354→288→282 versus pending550. Stock residual8.06e-16, minw1.63e-8, sep.708; N277/276 fail2.75e-5/2.77e-5. Smaller symmetric q19 E3 from354, N319–348 best1.53e-4; E2 B2 q11≤24 and q13≤35 via q17/64 LP pruning never reached requested counts.
- E2 EQW q10 direct reduction from q11/1156 stalls at N1155 4.08e-6 (minsep1e-5); close-pair mass homotopy only succeeds through alpha .476, then residual >1.75e-9, clustered. E4 EQW q10 antipodal lift from q9/1032 with N3200–4800 best1.72e-3, no new rule; avoid repeating these starts.
### Gaussian equal-weight lower bound

For normalized exp(-|x|²) in dimension d, set m = floor(q/2), t = |x|², with moments E[t^j] = (d/2)_j. Choose s = 0 for odd m, s = 1 for even m, and k = (m+1-s)/2. If a rule is supported on t ≤ R, then the polynomial t^s (R-t) p(t)² must have nonnegative integral for every deg(p) < k, because s+1+2(k-1) = m and its physical degree is 2m ≤ q. The maximal generalized Rayleigh quotient of the shifted Gamma moment matrices is the largest root of the generalized Laguerre polynomial L_k with parameter d/2+s-1. A rational radius R0 and rational p with strictly negative localizing integral certify that some node has t > R0.

Rotate that node y to (sqrt(t),0,...,0), leaving the measure unchanged. For normalized Hermite products h_α of total degree ≤ m, the evaluation kernel P_y(x) = Σ h_α(y) h_α(x) satisfies E[P_y²] = K_m(y,y) and P_y(y) = K_m(y,y). An equal-weight rule of size N thus satisfies K_m(y,y) ≥ K_m(y,y)²/N, hence N ≥ K_m(y,y) > 0. The diagonal kernel at the axis is a rational polynomial in t; nonnegative coefficients in its expansion at R0 certify monotonicity on [R0,∞).

The supplied script uses a floating-point generalized eigensolve only to suggest R0,p, and performs all actual inequalities with exact rational arithmetic. For degrees 12 and 13, the certified integer lower bounds are 4472 (plane), 9337 (space), 17538 (hyperspace); for degrees 14 and 15, they are 24073, 54579, 110030. These are mathematical lower bounds, separate from the empirical filter estimate. Reproduce: `python code/gaussian_equal_rank_bound.py`. Do not infer the existence of rules attaining these bounds.

- E2 EQW q13/5456 (also covers q12): lift q11/1156 to7000 and remove pairs through6000,5600,5548,5480,5456; numerical family passed (5.19e-14). N5450/5448 had near-collisions, N5440 missed1.88e-6. Integer bound4472 is 22% below the achieved size; planner uses the exact bound through20 and retains the degree20 bound at higher degrees, separate from the empirical search estimate.

- E4 interpolation q14/3060 and q15/3876 reach exact dimension using compact rotated exact support pools and in-place BLAS rank-one simplex pivots (`gaussian_interpolation_warm.py`, seeds2302/2303), stock residual≤3.47e-14, conditions5.32e8/4.26e8. Broader q15/721 source at q14 produced condition7.36e11 and tiny weights; withheld.

- E3 equal weights q13 (covers q12), antipodal Hermite continuation from q11/3111 and pair spreading (`gaussian_equal_central_lift.py`, seeds2403/2405): 18000→15500→14000→13998→13996→13990→13970, stock1.23e-15, sep.00011784, exact floor9337. N13950/13930/13910/13908 failed5.39e-7/1.33e-6/3.11e-6/2.23e-6 with collapsed points withheld; larger target jumps also failed.

- E2 embedded q10/12 H50/K38, all shared, warm q13/54 seed2501; stock upper6.469e-13 lower5.385e-13, defect.00254715; strict joint157eq distance2.737e-9. H49/48/47 K38 rejected; q14 H68→60 K48/44 best1.27e-5.

- E4 embedded q11/13 H449/K417/S321/U545, fixed high orbit coordinates plus lower-only orbit deletion and refitting, seed2603. U625→545, U529/537 residual≥.001; stock upper6.112e-14 lower1.154e-12 and next defect.02619. `embedded_gauss_orbit_reduce.py`.
 
- E2 equal-weight regular polygons with aligned mirror axes: q5/13 = centre + two hexagons (D6, separation .29464); q6/7 = three concentric rings of 8, 24 and 24 nodes (D8, staggered inner polygons), N56, stock residual2.40e-16, separation .17063. The radial masses are 1/7,3/7,3/7 and the squared outer radius solves 4a³−12a²+3a−31=0. Both q6 and q7 are provided because the viewer selects exact declared degrees. Mixed aligned even polygons at N46–55 (up to 7 rings, 2 starts per phase layout) failed best .001067 (N54); pure polygons with at least eight outer nodes need N≥55 from the degree-three radial localizing and degree-one Christoffel bounds, and the tested N55 layouts failed .001087. `gaussian_equal_regular_rings.py`.
- E3 equal weights q9/516 (also covers q8): concentric regular icosahedra/dodecahedra, 31 shells of 12 or 20 nodes, independent radial Gamma(3/2) and angular Cartesian moments; exact I_h geometry, Atlas signed-permutation key th (not full B3). `gaussian_equal_polyhedral_shells.py` and `gaussian_equal_polyhedral_reduce.py`, seeds2739/2769: 586→576→552→532→528→516, final spacing .0120022, stock residual2.013e−14, strict proof pending. N504/N496 at degree9 missed5.49e−5/7.71e−4; B3 orbit layouts N538–588 collapsed nearly coincident orbits; q7 B3 N70–119 missed .01150 and I_h N70–120 missed .03167. At degree5 two equal 12-vertex icosahedral shells with squared radii 3/2±sqrt(3/2) give N24, stock2.67e−16, spacing .55165 (geometric alternative, no node reduction; `gaussian_equal_icosahedral_q5.py`).
- E4 equal-weight full B4 concentric shell orbits (`hyperspace_shell_equal.py`): degree 5/40 (8 axial and two 16 cube-direction shells, analytic Gamma(2) radial moments); degree 7/232 (seven shells, normalized invariant Hermite fit and widened coordinate gaps). Stock raw residuals ≤7.55e-15, minimum separations .51765/.02862. q5 fills the fully symmetric equal-weight gap; q7 improves the unrestricted 300-node incumbent. Whole-orbit deletion N224/208/200/168/216 and demotion to184 failed (best .006272 at208); independent smoke regeneration from rounded orbit starts yields q7/232 residual3.46e-16 and separation .03360. CI interval proofs pending.

- Fully symmetric Gaussian embedded pairs (E3 upper 3/7, 5/15, 7/32; lower 1, 7, 20 nodes; E4 upper 3/9, 5/25, 7/56; lower 1, 9, 32 nodes) all use complete shared B_d orbits, with no lower-only evaluations. The degree-three upper uses centre mass 1/2 and axes of radius √d carrying mass 1/2 (masses normalized); the lower is the centre. Degree five uses centre, axes and cube vertices with squared axis coordinate 1/t and squared cube coordinate 1/(2−2t), t=.5 (E3) or .4 (E4); total axis and cube masses (d/2)t² and (2−2t)²/4, respectively, and the lower reweights centre and axes. Degree-seven joint analytic-Jacobian fits use independent upper and lower orbit masses with shared orbit gaps; seed 3301, cap65/105. Smaller enumerated layouts in the same full-orbit constrained search missed (not a mathematical lower bound). Stock family and independent moments pass, residuals ≤2.9e−16; CI proofs pending. `code/gaussian_symmetric_embedded_joint.py`.

- Complete positive Gaussian interpolation, exact fixed rational nodes: stream the orthogonal Hermite moment matrix in Arb blocks, solve only for relative weight corrections and certify the binary64 preconditioner with outward-rounded BLAS products. For E4 p14/N3060 (#4007) the unchanged rule passes with stored residual 2.141e-14, contraction bound 1.088e-4 and weight displacement ≤3.355e-10 (92 s on a shared two-thread workstation). No nonlinear Jacobian or loosened tolerance.

- E2 symmetric EQW p9 cap700, seed44409 (#4408): after finite failed fits through N541, SciPy SVD did not converge for one orbit layout and aborted the request. Reject and diagnose individual nonfinite residual/Jacobian or failed SVD trials, continue independent layouts; if every attempted numerical fit fails technically, preserve the requested state. Do not retry unchanged code.

- Full B3/B4 equal weights at degree 9: the old orbit enumeration exhausted 3716/1256 finite fits at E3/E4 caps1050/1900 (#4431), with 3/2 invalid numerical trials correctly skipped and late residuals .34–.40 from axis-heavy layouts. Use lower-degree mixed shell replication with independent radial splits and seeded diverse orbit populations; exact residue reachability preserves the requested point count without a cap-sized array. E3/603 (stratified angular layout) and E4/1856 (eight copies of established degree7/232 shell populations) each found in ≤30s; `--refine-rule` warm complete-orbit deletion reached E3/590 and E4/1592 in ≤35s per domain (stock numerical residuals 9.37e-13/2.40e-13, minimum separation7.26e-6/1.97e-6; strict proofs pending). Further E3 deletions and E4/1568 fits did not yield an accepted improvement in these budgets; retain the independent legacy count ladder.
