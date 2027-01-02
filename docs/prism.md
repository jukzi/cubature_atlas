# Prism search notes

- Equal weights, degree 21: angular farthest-orbit densification, 2280 nodes (0.0181 residual), 3240 and 4200 timed out; scaled row-space fits at 6120 and 8040 stalled at 0.253 and 0.169. Allocate integer full D3h orbit copies proportional to the source rule mass instead, then jitter and refit with ordered barycentric gaps (`code/prism_equal_mass_search.py`); 6513 distinct interior nodes, nearest-orbit removal yielded 6495.

## Compact variable-weight rules

- D3h q9: DW60→59 by merging centroid plus axial pair into one axial pair. q16: DW264→255 via z-reflected smooth interior mass fading; vanishing-node coordinates move during the fade (`code/prism_literature_reduce.py`). Further removal attempts missed.
- High-degree `code/prism_compact_extend.py`: degree elevation from compact q27/1080, add farthest angular orbits and solve invariant projected Dubiner/Legendre equations (q29: 495 instead of roughly 2500 mirror equations; ~35 MiB for 1430 points). Real family wrappers q29/1430 and q31/1750; bounded 10% growth, no oversized tensor fallback. The old dense warm backend exceeded its workspace at q29+ and the naive fallback timed out. Use a proved lower-degree compact start, not a triangle × interval grid of ~2400 points.
- Full D3h variable orbit weights can be rigorously proved via exact rational orbit matching, invariant polynomial equations including the constant and interval Krawczyk inclusion, rather than a huge unrestricted prism matrix; local q29/1430 in44.5s, q31/1750 in24.5s. No tolerances changed; fallback unchanged. See `tools/prism_equal_sym_proof.py` variable-weights route.

- Degree continuation in local continuous searches: a proposed, numerically rechecked full-D3h Atlas PI rule is a seed (not a proof or cap). Previously q61–91 ignored the accepted q59/14762 and repeatedly used q47/6382. A bounded q29/1330 → q31 trial at N1640 stalled (norm 1.29); N1790 converged and orbit removal reached N1772 (monomial residual 1.11e-15), not an improvement over the existing q31 rule.

- Interpolatory q10/286, q11/364, q12/455 with positive LP on reflected-simplex × uniform vertical interior samples, stable Dubiner × Legendre, exact dimensions and stock residual <=8.88e-16. Conditions 982,1257,3821.
- D3h boundary-collocated q10 triangle-SBP × Lobatto 252→217 (positive minw9.17e-7, old213 fragile), q11 343→262 (minw4.74e-6); independent triangle traces36/49 nodes and square traces45/52. Further q10/214 failed 2.17e-9, q11/259 failed .0004527. `prism_sbp_warm.py` outputs only reduced warm starts.

- Prism BC q12 triangle-SBP × Lobatto 392→328, below estimate339; fixed actual face traces 49 triangle/64 square nodes each, D3h and positive volume, stock family PASS, residual1.2768e-14, minw8.44e-7, sep .03467. Earlier near-328 trial failed 5.51e-8, longer fits from 334 failed1.37e-9, another distinct layout succeeded.
- Prism BC q13 product480→388→385; resume from 388 with longer trust-region fits →382→379 (estimate381), positive independent faces 60 triangle/72 square nodes each. Stock family PASS residual4.44e-16, minw8.34e-7, sep .01246. Further 377 failed .02247. Generator prism_sbp_resume.py; no unchanged product emitted.
- Direct resume of final q12/328 to 322–327 failed; best 322 residual1.5312e-4. No smaller valid candidate.
- Prism BC q14 product 540→433 (`prism_sbp_warm.py`, 60s), below estimate452; stock residual4.122e-15, minw8.333e-7, separation .012457, independent positive triangle traces60 each and square traces77 each. Smaller q14/430 failed residual3.873e-5.
- Prism BC q15 product675→558 (60s)→532 (`prism_sbp_resume.py` 20s, fit-seconds4, max-nfev100), near estimate527. Stock residual2.220e-16, minw3.009e-6, separation .023463, triangle75 and square86 each. Attempt q15/531 timed out; q15/536 and537 fits from prior intermediate failed8.54e-9 and1.58e-7. Both stock family checks pass; CI proof pending. No new code.

- Prism BC q16 product750→603 (`prism_sbp_warm.py`, 100s), below estimate630; stock residual2.0894e−13, minw8.3333e−7, separation .023463, independent positive triangle traces75 each and square traces100 each. Other branches 605 failed6.35e−9 from609; final603 reached at deadline.
- Prism BC q17 product900→814 (100s) was dominated by degree elevation q16/603 replacing facet traces and adding farthest interior product orbits (`prism_sbp_degree_warm.py`, 60s): N657–681 failed (best .00137), N693 failed1.31e−11,705 exact; resume (`prism_sbp_resume.py`,32s) 705→690 (estimate725), attempt686 timed out. Stock residual3.331e−16,minw1.0204e−6,sep .016981, independent positive triangle traces90 each and square traces110 each. Both final rules stock family pass; no rigorous local proof.

- Embedded q1/3: K2/H6 fully shared PI, joint distance4.328e-13; K1/H6 five attempts min .1825. q3/5 H18/K6–7 best .001959; no valid candidate. `code/embedded_layout_search.py`.

- Embedded q4/6 K13/H28 fully shared PI, stock35/44, K12 missed .0008063; H27 best .00431. q5/7 H39 K19/21 best .002007. Joint lower3.12e-13 dist5.195e-10; upper2.4e-13 dist6.3e-13; stock family PASS. Seed482.

- Prism BC q20 elevation from proven q19/844 replacing independent traces and adding interior product orbits: 1027→1021→1018→1012→1011. N1009 missed1.028e-6 and 1024 2.513e-8. Stock residual5.55e-16, minw8.403e-7 sep.01167. Existing `prism_sbp_degree_warm.py` and `prism_sbp_resume.py`. CI rigorous proof pending.

- Embedded q2/4 K4/H11 (lower rank bound 4) and q3/5 K6/H19, seed155 layout search. Smaller q4 H10 failed .1081, q5 H18 failed .001959; lower K5 q5 failed .15. Both locally joint and upper strict proven.

- Embedded q6/8 H45/K24/S7, 62 total evaluations (68→62): successive closest physical-node sharing and damped projected row-space Newton (`embedded_partial_merge.py`, seed1210). U61 best1.624e-3; stock residual4.53e-14, min separation.1562; strict joint lower3.7e-17 and distance5.50e-12; upper proof CI pending.

- Fixed-density lower-degree continuation `facet_tw_warm_degree.py`: q16 388 (degree-17 source)→323; stock residual1.72e-15, density1.68e-16, sep .04606; further 318/321 failed best2.09e-4/1.04e-4. q18 514 (degree-19 source)→459→451, stock residual1.17e-15, density2.28e-16, sep .03968; smaller449 failed7.20e-5. All stock family checks pass; CI rigorous proofs pending.
- Embedded q6/8: initial warm high42+lower22 union H64 missed4.073e-10 in 10s; seed724, `embedded_union_warm.py`. A longer initial solve may succeed.

- TW q15 from q16/323, warm 3-node deletion then singleton deletion (`facet_tw_warm_degree.py`, seed1315) 323→272 (old283). Remaining N271 best orthogonal residual3.865e-5; stock residual6.66e-16, density2.848e-16, min separation .04059. Interval proof pending.

- Embedded q7/9 H63/K33/S4, union92 (191→92): analytic Cartesian basis and independent jitter with successive shared-node/weight reduction (`embedded_cartesian_analytic.py`, seed1315). U91 upper deletion missed1.14e-3, lower deletion4.19e-3; extra merge best1.39e-11 exceeded acceptance. Stock residual9.19e-14, joint lower3.04e-13 distance1.14e-9; upper CI pending.

- Prism embedded q5/7 K22/H40, H44→40 and K23→22 via upper-degree9/56 warm coordinates retained, Hungarian lower assignment and positive NNLS masses (seed751), joint-certified high/low pruning (seed752). H39 K23 best .002592, K22 best .005027. Stock upper residual1.832e-14 lower2.407e-14 joint dist2.789e-11; upper rigorous <=2.3e-14 dist1.5e-13, margin.0001307 minw.0005089 sep.142. `embedded_high_seed.py` and `embedded_cert_prune.py`.

- Interpolatory q1–9 and q16–20: three exact positive Duffy product measures of orders m,m+1,m+2 (m=ceil((q+1)/2)), with cyclic barycentric permutations, supply a full-rank candidate pool. QR selection and positive simplex pivots reduce this to dim(P_q) independent nodes; a square Dubiner solve gives the weights. Counts 4,10,20,35,56,84,120,165,220 and 969,1140,1330,1540,1771, all numerically exact (stock residual <=1.69e-15), no further reduction possible in the interpolatory family. See `code/volume_interpolation_eliminate.py`.

- Fixed-density lower-degree continuation q13/191 to q12/152, by inverse Duffy angle mapping and removal of low-weight/near-neighbour nodes in batches 5→2→1; q12/150 failed best1.301e-4, q12/151 best8.744e-6. Stock residual8.88e-16, density deviation1.61e-16, margin .00124528, separation.08235; heuristic 152. `code/facet_tw_warm_degree.py`.

- Fixed-density lower-degree continuation q15/283→q14/227 (heuristic227), inverse Duffy angle mapping and node deletion batches 5→2→1; N223 best2.767e-4, N226 failed. Stock residual1.721e-15, density3.597e-16, margin9.187e-5, separation.06568. Existing `facet_tw_warm_degree.py`.

- Embedded degree 9/11 H108/K65 U172 best1.377e-10 (seed1613), withheld.

- Fixed-density degree20 warm descent from q21/788 (`facet_tw_batch_warm.py`, seeds1620,1621,1622): 788→728→680→660. N650 failed orthogonal residual4.396e-5. Stock moment residual1.145e-15, density1.686e-16, margin .00013007, separation .033252. Further reduction may still be possible; CI proof pending (#3977).

- EQW q4 cold N12 best .1183/N13 .00207; warm N14 best8.88e-7 but no gain versus stock14.
- TW q11 from proven q12/152 via facet_tw_batch_warm seed20262232: 152→121, prior135; N120 missed7.36e-5, stock residual1.92e-15, density3.97e-16.

- Theoretical weights warm degree/node reduction (`facet_tw_batch_warm.py`): q6 31→29, q7 44→40, q9 74→73, q10 96→95, seeds20262306/07/09/11. Residual ≤3.86e-15, density error ≤4.13e-16; next smaller N28/39/72/94 failed .000839/.000398/.000556/.0000646.

- TW q13 191→187 using `facet_tw_batch_warm.py` seed20262413, stock3.48e-15, density2.01e-16, margin.000207, sep.05790. N186/185 failed2.99e-5/1.14e-4; q5 N18 failed .00146.

- Embedded q13/15 H220/K141/S9/U352 (U360→352), seed20262616; upper2.22e-16 lower5.55e-17, defect2.19e-5, sep.0338; budget ended on next reduction.

- Full-symmetry interpolation: equivariant unisolvent evaluation forces every polynomial character to equal the number of fixed nodes. For a 120° triangle rotation combined with z reflection, the generating function of traces on complete spaces P_q is 1/((1+t)(1−t³)), with coefficient −1 for q≡1 mod6. These degrees are impossible; `symmetric_axial_interpolation.py` solves the six independent orbit characters for nonnegative integral multiplicities at other degrees, then fits positive orbit masses and verifies full numerical rank.
- Complete positive fully symmetric interpolation, seed3303–3306: q3/20, q4/35, q5/56, q6/84; orthonormal interpolation conditions 12.1, 85.6, 120.5, 321.0 and normalized stock moments ≤4.45e−16. These are exact complete-polynomial dimensions, so fewer nodes cannot be unisolvent.
- Full D3h interpolation p8/N165: orbit multiplicities [1,1,4,9,2,7], seed68008, orthonormal condition 2445.44, stock residual 2.22e-16; numerical/family checks passed (#4420, CI proof pending). Degree p7 is character-obstructed, not a failed search. Feasible higher degrees use the same solver with available-memory guards.

- Fixed weights D3h low-degree independent orbit-count layouts (centroid/axis pairs/median/general barycentric orbits in one or two z layers), seeded by exact triangle × interval equal-weight or theoretical-density products when available; orthogonal Dubiner/Legendre analytic refit in `code/prism_fixed_product_search.py`. SEQW q3 12→10, q4 48→21, q5 48→27, q6 53, q7 96→69, q8 144→139→104; STW q4 24→21, q5 29→26, q6 48, q7 58→54. Lower-count attempts q3/8 .280, q4/20 .0843, q5/26 .199, q6/49 .00876, q7/68 .177, q8/138 .00178 and q8/103 missed (EQW); q4/20 .167, q5/25 .123, q6/47 .00439, q7/51 .0965 (TW). Full numerical/family checks passed, max residual2.11e-15, CI proofs pending; use optional positive-gap warm fit to avoid near-facet theoretical-weight nodes (q4/21 separation improved to .02275; q6/48 margin 1e-7→6.67e-5, minw 3.81e-8→2.54e-5); q8/104 separation 1.39e-5→.00322 by positive-gap warm refit.

- D3h theoretical-weight degree elevation (`prism_fixed_continue.py`): begin from proved q8/82, add independent centroid pairs, median or general triangular orbits on one or two z layers until the positional degrees of freedom meet the invariant moment count, fit with positive gap coordinates, then remove whole orbits. q9 118→92 (estimate100), q10 146→127, q11 172→149, q12 214→193. All four passed the unchanged stock family checks and full D3h symmetry test; no tensor product was emitted. Examples of unsuccessful smaller layouts q9/90 residual .0181, q10/127 .0135 before a different layout succeeded, q11/147 .0162, q12/190 .0126. Seeds 44109–44112, budgets115s each. CI strict proof pending.
- D3h fixed-weight continuation extended to EQW: from p8/104, p9 133→119; p10 252→216 after adding 33 extra positional variables (140–164-node starts stalled ≥.038 orthogonal residual). For TW, p13 247→228, p14 345→300 then distinct layout 298→284, p15 400→345, p16 510→459, p17 562→525. At p14+ many exact-moment attempts coalesced independent orbits (e.g. p15/377 separation2.5e−9; p16/464 separation1.1e−7); a zero-at-feasibility minimum-separation hinge on canonical orbit representatives resolves such collisions without relaxing stock checks. The higher-degree boundary gap fit needed smaller separation (8e−5) at p16. All seven final rules passed stock family/moment/full symmetry, residual≤6.67e−16; CI proof pending. q14/278 .00122, q15/333 .00838, q16/453 7.31e−5, q17/513 .00184 missed during deletion. Seeds/budgets in rule provenance.

- Unrestricted EQW even degrees: balanced orthogonal-moment thinning from proved p17/1552 and p19/2663, with Numba analytic homogeneous Dubiner–Legendre derivatives in positive angles, active-boundary damped Newton and optional removed-mass fading (`prism_equal_thin.py`). Nearest-pair deletion and zero-at-feasibility spacing hinge .0005 resolved near-coincident exact-moment starts. p16 1552→1452→1402→1377→1352→1327→1302, stock residual1.33e-15, margin2.18e-7, minsep .0005; 1337 orthogonal1.94e-14 but sep1.13e-6 rejected, 1277/1290 fade missed2.41e-5/4.02e-6. p18 2663→2563→2463→2363→2313→2288→2258, stock residual6.00e-15, margin2.25e-6, minsep .0005; 2263 fade reached6.26e-11 in 30s stage, withheld. Longer 55s stages gave 2258; p2228 direct norm5.12e-6, fade reached 50% exactly but budget ended before 100%. Stock numerical/family checks passed; strict proofs pending CI.
