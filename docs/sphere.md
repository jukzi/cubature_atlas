# Sphere search notes


- Positive square sphere interpolation (N=(p+1)^2): `tools/sphere_fixed_interpolation_proof.py` fixes the exact normalized stored directions and certifies only the weights, using the full harmonic basis and outward inverse contraction. It proves rank, proximity, positive weights and actual stored residuals without nonlinear coordinate variables. Related [Womersley maximum determinant archive](https://web.maths.unsw.edu.au/~rsw/Sphere/MaxDet/MaxDet1.html#CubW); no numerical source condition number is a certificate. Dynamic memory guard and stock fallback remain.

## Antipodal PI records

- Warm Lebedev antipodal reduction with analytic harmonic Jacobian, positive log weights and actual pair removal (`code/sphere_grid_search.py --mode central --from-rule ...`) produced q23/186, q29/292, q31/334 and q41/582.
- Degree35: warm Lebedev434 →424, then fixed pair-mass homotopy with variable node positions (`code/sphere_antipodal_fade.py`) →422. Degree47: direct Fibonacci grid at target754 worked (seed44); warm Lebedev and direct orbit exchange missed. Genuine pair elimination tested; rank guards are not global impossibility proofs.
- Full-symmetry attempts q41/47 with orbit exchanges and compact grids did not beat the literature. Equal-weight q15/118 and q19/190 resisted warm deletion, antipodal grids, proper icosahedral and cyclic variants (best norms 0.00363 and 5.39e-5); equal weights must remain exact.

## Positive global lower bounds

- Bannai–Damerell (1979), [Theorem 1](https://doi.org/10.2969/JMSJ/03110199), excludes tight spherical designs of even degree 2s≥6 for every ambient dimension d≥3, independently of symmetry. Taylor (1995), [Cubature for the Sphere and the Discrete Spherical Harmonic Transform](https://doi.org/10.1137/0732030), applies this to spherical cubature. Let r=dim P_s restricted to the sphere. If N=r, exactness through degree 2s in an orthonormal basis for normalized measure gives VᵀWV=I with square invertible V; hence VVᵀ=W⁻¹. Its diagonal is the rotationally invariant reproducing kernel K_s(x,x)=r at every unit node, forcing w_i=1/r and a forbidden tight design. Thus N≥r+1 for any positive on-sphere rule of degree 2s or higher (signed rules already require at least r+1; no new exterior restriction). On S² this strengthens the composed bounds at degree 8 (25→26); on S³ at degrees 6 (30→31) and 8 (55→56). Take the maximum with all existing bounds, with no degree cap.

- Yudin (1997), [Theorems 1–2](https://doi.org/10.1070/IM1997V061N03ABEH000132): if a nonnegative equal-weight spherical design has degree p, N is at least the inverse normalized cap area at the largest zero γ of the Gegenbauer polynomial C_p^(3/2). On S² this is 2/(1−γ). The same proof extends to arbitrary positive normalized weights: the nonnegative zonal kernel energy is at least F(1) sum(w_i²) and at most F_0, since exact moments eliminate low harmonics and higher coefficients are nonpositive with positive-semidefinite harmonic kernels. Cauchy–Schwarz then gives N ≥ F(1)/F_0. See `code/spherical_lower_bound.py` for rational root brackets and FLINT/Arb certification (p≤200, higher degrees inherit that bound plus their own Fisher bound). No signed or exterior rules, and no empirical estimate changes.

- Cheng–Yu (2026), [arXiv:2609.40210](https://arxiv.org/abs/2609.40210), Thm 1.1, 3.4 and Prop 4.2–4.4: distinct S² nodes, strictly positive weights, all real polynomials up to degree n. No antipodal/other symmetry restriction. N7=22, N9=32; odd n=2m+1, m≥3, N≥(m+1)(m+2)+2. Section 6.1 also proves N>(160m²+400m+220)/147; use the floor plus one and max with the other bounds. The q8 claim has no proof in this paper. Not applicable to signed weights or off-sphere nodes.
- Gorbachev (2026), [arXiv:2610.14287](https://arxiv.org/abs/2610.14287), Section 5: exact rational Legendre-polynomial coefficients give N≥3520/207>17 for positive q6, so N6=18. Independent exact coefficient verification confirmed the argument. q4 min10: rank9 would force equal weights 1/9 and off-diagonal inner products (-1±sqrt(6))/5 from K2; a row's degree-one sum would then force the noninteger multiplicity 4+3/(2sqrt(6)), impossible. Both counts attained by Popov (1994) as reproduced in Gorbachev p. 2 (also by distinct, proved Tanaka data).

- Joint fits (degree low/high, K/H) 2/4 7/10, 4/6 12/22 PI; both strict joint surface proofs. q4 H10 K4–6 failed (best .01464); q6 H21 K11–14 failed (best .03053), H22 K11 best 1.071e-11; no global minimality claim. Use `code/embedded_layout_search.py` with warm spherical angular charts.

- Embedded q7/9 K22/H46 fully shared antipodal, lower bound K22 reached; joint lower5.26e-16 distance4.82e-14. H42/44 .00971/.002529, H45 .006415. q10 H62 min .02197, warm union H88 residual1.169e-11, no candidate.

- Warm-union deletion (`code/embedded_union_reduce.py`) q6/8 K18/H40 from union45 (joint surface proof); H39 failures ≥.01577. Antipodal q7 H24 and q9 H40–42 layouts failed (q9 best .01329); q9 initial nonsymmetric union H54/K22 residual 2.24e-9, no valid output. 
- Sphere embedded q3/5 K6/H14 and q5/7 K14/H26 (H28→26), antipodal even harmonic fits seed202612310525 (`embedded_round_central.py`). Stock residual1.414e−15/1.272e−15, joint residual1.820e−15/1.624e−16, joint dist1.962e−14/9.319e−15. H13 best .1574, H12 .1893; H25 .07443, H24 .1279, K13/H26 .1172.
- Hypersphere embedded q6/4 direct 48 high/15–16 shared low, best residual2.68e-5 at K16; no valid candidate.
- Sphere q1/4 and hypersphere even q2–18 (14,55,140,285,506,819,1240,1785,2470 nodes) positive interpolation at exact restricted polynomial dimension. Rotated Gauss-Legendre/azimuthal and Hopf-angle product pools, positive support elimination. Stock residual <=1.80e-15, q18 S3 condition4208.16. `code/round_interpolation_rank.py`.

- Embedded q8/10 H52/K35 high q13/64 low q9/32 warm start failed best .04159; try symmetry-matched layouts.

- Embedded q9/11 H64/K36–40 antipodal warm fits failed best .02924, q11/13 H90/K50–56 best .01837. No numerical solution.

- Embedded q9/11 H50/K38 S2 U86 via relative rotation and coalescing an antipode; stock upper/lower1.555e-15/1.272e-15, sep.13470, family passed, strict joint certificate unavailable; further single-node coalescence rank deficient. Withheld.

- Embedded q8/10 H48/K28/S10/U66: rigid rotation, jitter and actual shared-node coalescence U75→66 (seed25010), U65 best .0004276; stock upper/lower1.272e-15, defect.00134452, strict joint 202eq distance2.23453e-14. `embedded_sphere_rankwarm.py`.

- Full-symmetry embedded upper degree 3 is impossible with exact lower degree 1: a normalized signed-permutation invariant rule on the unit sphere has zero odd and mixed second moments; all diagonal second moments agree and sum to 1, so it integrates every polynomial through degree 3. The lower degree-1 defect required by the embedded validator cannot occur.

- Full octahedral embedded q7/9 K26/H50/U50, independent positive weights on shared axes, cube, edge and generic 24-point orbit; q9/11 K38/H50/S14/U74 jointly shares the axes and cube, with 24 lower-only points. Stock upper/lower residuals ≤2.13e-15, nonzero lower-degree defects. H62 shared-layout attempts failed. `code/surface_embedded_orbits.py`; strict shared-node proofs pending.

- Full O_h equal/theoretical weights from independent signed-permutation strata (axis 6, cube 8, edge 12, zero or repeated coordinate 24, generic 48) and normalized e2/e3 moments: degrees 5/24, 7/48, 9/72, 11/96, 13/144. Seeds 3405/3407/3409/3411/3413, stock residual <=1.70e-15, minimum separation .0855. Last lower admissible counts 20/44/68/92/140 missed respective invariant residuals .4167/.01367/.01821/.00471/.0001824 after mixed-strata fits; code/sphere_equal_full_orbits.py. No global minimality claim.

- Large exact full octahedral rules: `tools/sphere_octahedral_proof.py` proves the complete invariant basis `(3e2)^a(27e3)^b`, `4a+6b <= p`, using exact Dirichlet Gram moments, a graded invertible dyadic Arb basis transform and interval Newton on squared-coordinate charts. The harmonic derivative bound is obtained from the addition theorem and trigonometric Bernstein inequality; a separate exact-witness distance bound certifies the actual stored monomials and normalized harmonics. Related invariant-harmonic interval Newton method: Wuttke, [s2q-explore v1.1.0](https://doi.org/10.5281/zenodo.25519638). Degree 125 has 352 variables/equations; degree 131 has 385. No source rule is modified; failed attempts fall back to the existing generic sphere proof.

- A surface-chart witness has all exact nodes on the sphere and cannot prove an exterior quality merely from the stored decimals. Positive exactness at degree p≥4 integrates (|x|²−1)² with zero integral, forcing every positive-mass node onto the sphere. The separate ambient degree-one centroid proof is unaffected; other exterior candidates need their own ambient witness.
