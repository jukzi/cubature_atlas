# Search notes: square pyramid

Start with [SEARCH_PROMPT.md](SEARCH_PROMPT.md). deg/N means degree/nodes. Rule files: `CA-P3-<degree>-<nodes>-...`.

## Targets

- Degrees 7 to 42: rules from `pyramid_elim.py` have the fewest nodes, from 2 below Z (9/53) to about 2 % above it. With only rotations (family `minimal_pointcount_for_degree_n_PI`) they need fewer nodes than with full symmetry (family `minimal_fully_symmetric`).
- Fully symmetric, 11 to 16, 18 and 23 to 26: still no rule below Diallo and Worku (family `diallo_worku_2026`) except 18/340.
- Degrees 43 to 60: historically Polyquad WV rules, far above Z; the useful verified high-degree rules are retained in Best PI/Best symmetric. Not tried: elimination at these degrees. The run from 45/6220 to degree 42 took about 42 minutes; reduced rules make good parents for the degrees below.

## What worked

- **Local orbit mergers and demotions** (`code/pyramid_merge_refit.py`): geometry ranking followed by actual orthogonal moment perturbation ranking. Numerical PI improvements from stored rules 46/5143 (C4), 47/5450 (C4v), 51/9020 (C4v) reached at least 5065, 5337, 8725 points respectively; all pass unchanged monomial/family checks. Reject near-coincident points and halve failed batches; more aggressive batches can stall.

- **Degrees 1 to 5.** `python code/pyramid_pi.py --quadratic --out results`: four equal weights on two perpendicular diagonals at z = 1/4 ± sqrt(3/80) (2/4). At degrees 1, 2 and 4 the counts 1, 4 and 10 reach the rank bound dim P_floor(n/2).
- `python code/pyramid_symmetric.py --out results` solves the independent moments x^(2i) y^(2j) z^k, i >= j. With c = centre-line node, a = axis cross, d = diagonal square the layouts c, cd, ccd, ccad, cccaad give 1, 5, 6, 10, 15 nodes. At degree 5 fix the lower axis cross at z = 0.007 (14 unknowns for 14 equations).
- **Degrees 6 to 10, C4v** (`code/pyramid_orbits.py`; orbit counts in the order centre, axis, diagonal, general): layouts 3230, 3331, 3451, 3552, 5664 gave 23, 35, 47, 59, 85 nodes (seeds 0, 3, 4, 29, 26).
- **Orbit elimination** (`code/pyramid_elim.py`). Always use `--moves axis`: orbits then move onto mirror planes and onto the axis. Without the axis move, orbits collapsed onto the axis; the rules had coinciding nodes and a nearly singular Jacobian, and several interval proofs failed. Degree 34: 2062 without, 2010 with it.
- Fully symmetric rules: start 2 to 4 degrees higher from archived (or transferred) Polyquad WV rules, or from an already reduced rule of a higher degree (20/455 from 23/1005, 30/1408 from 32/1688). Starting from the best rule of the same degree gains less.
- Fewest nodes: start C4 or C2 from the best fully symmetric rule of the same degree (30/1380 from 30/1408, 27/1027 from 27/1044). At degrees 7 to 10 many short runs from random parents up to 5 degrees higher worked best (9/53 from 13/142, 10/73 from 11/91).
- **Node deletion from a parent rule, then refinement without symmetry** (script since removed because of its GPL license): 6/23, 8/44 (from 47), 9/58 (from 59), 10/79 (from 85 via 80), 13/168 (from 180).
- With the vector hinge (separate weight and coordinate violation residuals) also 7/31 and 9/56 (from a new 9/57 parent): better Gauss–Newton curvature than one scalar boundary norm.
- A 22-node degree-6 PI rule was reported from a symmetric rule by keeping one mirror and dropping one node, but the atlas stores only 6/23 (state of this split): reproduce it first.

## Tried without gain

These are misses of sampled starts, not nonexistence results. Try other ranks, seeds or continuation instead of the same starts.

| Cells | Method | Best residual |
|---|---|---|
| 5/14 | `pyramid_pi.py --search 5 14 --starts 150` (seeds 0–149) | 1.305e-4 |
| 3/5 | `pyramid_pi.py --search 3 5 --starts 20` (seeds 0–19) | 1.74e-2 |
| 7/31, C4v layouts 3340 and 3430 | `pyramid_orbits.py`, seeds 0–44, 220 evaluations | above 1e-8 |
| 6/22, 11/109, 12/135, 14/204, 15/236 | node deletion from the older, larger parents | no PI |
| 6/22, 7/29, 8/42, 9/52, 10/72 | `pyramid_elim.py`, `--moves all`, about 75 short runs per degree with random parents and C4v, C4 or C2 | no PI |
| Fully symmetric below 11/92, 12/120, 13/142, 14/175, 15/203, 16/254, 23/665, 24/756, 25/843, 26/942 | `pyramid_elim.py --group C4v --moves axis`, a few runs per degree | no PI |

## Prescribed weights in collapsed angles

- Degree 11, facet_weight_search.py found 151 nodes with theoretical weights after trying 136, 141 and 146. Check separation as well as residuals, since angles may represent nearly coincident nodes.

## Axis-weight continuation

- Full D4: `code/pyramid_axis_homotopy.py` gradually fixes one positive central-axis orbit weight toward zero while refitting others. DW q16/254→253 and q23/665→664; follow-up 252/663 axis trials did not converge. q11/92→91 direct deletion is overdetermined; splitting/demotion attempts reached two alternative exact 92-point layouts but no lower count.

- q25 from q27/1044 (seed129, axis null-space ranking) reached alternative C4v 843, tying the incumbent; further elimination and axis homotopy failed (best axis mass fraction0.681). q24 from q26/942 (seed130) reached761; q25/843→q24/766 (seed731), both above756. Moment-ranked merging from q26/942 stalled at894 (trial838 residual8.03e-3).

## Boundary-collocated pyramid starts

Use the square base at z=0 with a positive rule of degree p. Each slanted triangle uses degree 2 floor((p+1)/2), as for triangular prism faces. The affine side coordinates are ((t+1-z)/2,z). Face and volume weights are independent. `code/pyramid_sbp.py` starts from edge-midpoint layouts, compact symmetric face rules or a collapsed Lobatto lattice and removes complete C4v orbits only if positive volume and all face moment fits remain feasible.

Numerical results (interval proof left to CI): degree 1 / 8, 2 / 10, 3 / 27 (reduced from 44 and 33), 5 / 71, 7 / 120 (reduced from 168). The degree-2 nine-point start with only base edge midpoints fails the square degree-2 trace condition; adding its centre repairs it. Degree 9 and 11 initial lattice-only starts failed positivity; compact face reuse and further lattice variants are next.

- Boundary collocation q12 506→260, q13 347→317 using fixed positive independent face/base traces and interior D4 elimination, stock3.33e-16/1.665e-16. Smaller q12 252/256/259 and q13 313/316 failed; q12/264 and q13/318 robust variants retained for proof repair. `pyramid_sbp_warm.py`.
- Boundary collocation q14 507→358, q15 658→433, q16 731→480 using fixed positive independent face/base traces and interior D4 elimination (`code/pyramid_sbp_warm.py`, seeds 20253014–16). Base/each triangular trace counts 48/42, 48/55, 57/55. All stock residuals ≤1.665e-16, stock family check 3/3, CI proofs pending; failed further orbit deletion q14/355 (9.024e-4), q15/429 (1.611e-3), q16/476–479. No new code.

- Embedded q4/6 K11/H28 fully shared PI after H29→28, stock35/44; K10 at H29 missed .0009112, H27 best .01293; q5/7 H39 K19/21 best .007588. Joint lower1.328e-14 dist2.149e-10; upper2.4e-14 dist2e-11; stock family PASS. Seed482.

- Embedded q2/4 K4/H11 and q3/5 K6/H19, seed155 layout search. q4 H10/K4–5 failed .09463; q5 H18 numerical fit rank-deficient in joint proof, withheld. Both accepted pairs locally joint and upper strict proven.

- Theoretical weights q16: degree descent from q17/481 using unconstrained collapsed angle deletion reached 472, not competitive with the estimate, so withheld. Complex-step Jacobian at degree 16 consumed most of the bounded time; need cheaper symmetry or analytical derivatives.
- Theoretical weights q14: from q15/203 full-D4 positive rule, add separated generic orbits and fit fixed density using analytic orthogonal moments. q267 failed .001848, q283 converged then q282; stock1.665e-16, density2.046e-16, margin .000723, spacing .0002684. q281/278/274 failed best .001725/.0005099/.001762. `pyramid_density_warm_start.py`; exact q283 with spacing .01374 retained as fallback, not submitted. First exact lower rule than q15/323, still above empirical estimate.
- Follow-up nearest-first positive-gap orbit reduction of q14/282 to281: minimum spacing improved .0002684→.002012, stock1.665e-16, density2.041e-16, margin .000595. q280/277/273 failed best .001144/.001964/.002640; final q281 candidate.

- Boundary-collocated lower-degree warm continuation with unchanged positive facet supports: q9 220→206 (from q10, previous q9/234) and q11 260→236 (from q12, previous q11/382), full C4v. Stock residual1.665e-16 both, separation .027735; smaller q9 198–205 and q11 232/235 failed. Existing `pyramid_sbp_warm.py`, seeds32109/32111, CI proofs pending.
- TW q14 from q15/323, warm re-evaluation and point deletion reached 288 (stock residual1.55e-15, density2.08e-16), withheld because min separation1.24e-5 and count well above estimate227. Smaller283 best orthogonal residual1.453e-12; further fit needed, retained exact numeric candidate for continuation.
- Embedded q6/8: warm exact high43 + lower22 union, H65→64→63 with K22 fully shared; H62 failed .003821. Stock upper1.23e-14 margin5.71e-12 and strict joint lower3.32e-15 distance2.90e-11; backup H64 has margin1.18e-5. Seed725, `embedded_union_warm.py`.

- TW q16/457 from q17/481 (seed1416, batch24 deletion and full orthogonal fit), N433 best2.169e-7; an initial 457 fit collapsed with sep2.932e-10 was rejected and distinct alternative accepted. Stock residual2.136e-15 density3.245e-16, sep5.754e-5 margin9.9997e-5. q18 from q19/756 target721 best5.958e-8, no accepted; pending CI proof only for q16.

- Pyramid embedded q5/7 K21/H40 (44→40, K23→21), upper-degree9/53 source, same seeds. H39 K22 best .002850, K21 best .005539. K22/H40 had near-zero weight; reducing lower support gave robust K21. Stock upper2.429e-15 lower2.475e-15 joint dist2.735e-11, ordinary rigorous <=5.4e-15 dist6e-14; margin2.518e-6 minw.0013804 sep.10051. `embedded_high_seed.py` and `embedded_cert_prune.py`.

- Interpolatory q4,6,8,10 and q16–20: three exact positive Gauss-Jacobi collapsed products, m=ceil((q+1)/2), mixed orders m,m+1,m+2; QR selection and positive simplex pivots followed by a square orthogonal moment solve yield dim(P_q)=35,84,165,286 and 969,1140,1330,1540,1771 independent nodes, stock residual <=1.57e-15. Smaller supports cannot be unisolvent. See `code/volume_interpolation_eliminate.py`.

- Fixed-density lower-degree continuation q13/202→q12/172, by inverse Duffy angle mapping and removal in batches 5→2→1. Multiple near-coincident candidates rejected by existing geometry check, q12/171 residual1.998e-15 but separation <1e-8, no admissible fit; q12/172 separation5.493e-5. Existing density and wall constraints unchanged. `code/facet_tw_warm_degree.py`.

- Even BC q4/52, q6/84 (89→84), q8/168 (196→168), compact lattice positive mass for volume and independent face traces then interior orbit removal. Stock residual ≤1.665e-16 and boundary family pass. Smaller q4/48 best.2179; q6/83 best.006871; q8/164 best.007593 and 160 best.1270. q10 lattice no feasible fit. Existing `pyramid_sbp.py` and `pyramid_sbp_warm.py`.
- q10 BC warm downward q12/260 fixed traces, interior orbit removals to 220 (stock residual4.163e-17, minw5.389e-8, sep.02773); q219 best.003127, q216 best.03761, q212 best.1216. Existing `pyramid_sbp_warm.py`.
- q14 TW lower-degree warm q15/323 only reduced to313 (well above heuristic227), q308 best4.118e-7; no compact rule submitted. Try a different start rather than repeat.

- Embedded degree 7/9 H60/K32/S2/U90 (91→90), positive chart joint projected Newton, rank/separation guard (seed1611); numerical upper residual1.665e-16 and strict joint lower1.016e-15 distance9.315e-13, upper proof CI pending. U89/S3 also subsequently certified; U88 missed2.089e-4. #3969.

- TW q18 from q19/756: N708 orthogonal4.847e-13 but near-coincident spacing7.77e-7 rejected; N732 best2.327e-10, no proposal.
- BC q20 from q19/713 with retained triangular traces and replaced square base, 770–1027 nodes; best orthogonal residual .05227 at999. Independent compact lattice failed positive fit.

- TW warm degree/node reduction q7 41→40, q8 64→58, q9 80→75, q10 121→101, q11 151→128, q13 202→199 (`facet_tw_batch_warm.py`, seeds20262407–11/14). Stock≤3.03e-15, density≤4.86e-16, sep≥4.46e-5; next smaller N39/57/74/100/127 failed .005398/.002364/.000959/.0001877/.0001477, N198 near-collisions rejected.

- TW18 from q21/802 seed2502 N772 four moment fits≤9.2e-15 but spacing3.84e-8–9.71e-6; N787 similarly rejected. Try spreading instead of unmodified warm starts.

- Embedded q12/14 H172/K118/S6/U284 (U289→284), seed20262614; lower/upper stock4.16e-17, defect3.92e-6, sep.0152. U283 failed8.651e-6. q13/15 H203/K142 rank deficient. TW q18 spread/delete 756→720, next708 residual6.22e-9; candidate withheld because independent q19/625 #4030 is pending.

- Full-symmetry interpolation: rotations by 90° and 180° fix exactly the same axial nodes, but the complete polynomial traces differ for every odd degree (trace generating functions 1/((1−t)²(1+t²)) and 1/(1−t²)², respectively). Equivariance of an invertible evaluation map therefore excludes every odd degree. At even degrees use the character-matched axial, edge-plane, diagonal-plane and generic orbits in symmetric_axial_interpolation.py.
- Complete positive fully symmetric interpolation q4/35 (seed3304), stock residual1.67e−16, minimum margin .00797, interpolation condition64.6. Complete dimension fixes the node count.
- q6/84 (seeds3306 and3396): independent positive interior fits reduced the interpolation condition from1.88e6 to5554, then2873. Complete dimension fixes the count. Minimum positive margin .0262; numerical stock checker passes.

- Symmetric EQW q3/7,4/16,5/23,6/46 via independent D4 orbit layouts, fixed masses and orthogonal refit; q5 axial spread increased min spacing 2.54e-5 to .01654. Smaller q4 14–15, q5 20–22, q6 40–45 sampled misses (best residual .114,.01539,.01508). Seed31031, spread54321; stock numerical checks <=7.50e-16.
