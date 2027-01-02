# Disk search notes

- Proven unrestricted lower bound: Verlinden–Cools (1992), Theorems 1 and 4, §5 ([DOI](https://doi.org/10.1007/BF01385517)), excludes equality in Möller’s bound at degree 4k+1 for k=2..20 on the uniform disk. Thus N ≥ k(2k+4)+2 at these degrees (9,13,…,81), also for signed/exterior rules. Degree monotonicity applies to higher degrees; no empirical extrapolation. Equality at degree 5 is possible (Radon).

## Degree 51 with prescribed weights

- Equal weights: an interval EQW degree-25 rule (54 radii after mapping to squared radius) with 52 angles gives 2808 nodes; the 2756-node radial-only refits fail (residual 0.000376). Split the rings into two 26-angle orbits and solve the additional complex angular harmonic; this gave 2678 nodes after true ring deletions. See `code/disk_ring_fixed_search.py`.
- Exact lower bound for degree 51 with equal weights: at least **2275** nodes. See `code/disk_fixed_weight_bounds.py` for the rational arithmetic.
- Theoretical weights are proportional to sqrt(1−r²) (since 2026-12-30). The former density r forced about n³ nodes; its rules were removed and must not be searched again.

### Derivation of the lower bounds

Normalize the disk measure to mass one and write t = r². Its marginal is uniform on [0,1]. Any degree-51 rule integrates all polynomials in t up to degree 25. Let alpha be the largest zero of the shifted Legendre polynomial L_13(t) = P_13(2t−1). The polynomial (t−alpha)[L_13(t)/(t−alpha)]² has degree 25 and integral zero by orthogonality. If all t_i < alpha, it is strictly negative unless every node lies at another root; the latter contradicts exact integration of the square of the degree-12 quotient. Thus max t_i >= alpha. The exact rational t0 = 9920915/10^7 satisfies L_13(t0) < 0 and L_13(1) > 0, so alpha > t0.

Let K_25(t) be the diagonal reproducing kernel of disk polynomials of total degree at most 25, for the normalized measure. In terms of the real Zernike basis,

K_25(t) = sum over n=0..25 and m=0..n with n−m even of (n+1)(1 if m=0 else 2) t^m [P_((n−m)/2)^(0,m)(2t−1)]².

The square of a reproducing kernel polynomial has degree 50. Evaluating it in the positive quadrature gives p_i K_25(t_i) <= 1 for every normalized node weight p_i. The exact rational program checks that each shifted Jacobi factor has positive Taylor coefficients at t0. Hence K_25 is nondecreasing there, and K_25(t0) > 2274. For equal weights p_i=1/N this implies N >= 2275.

- Unrestricted Zernike warm deletion (`code/disk_pi_warm_reduce.py`): proven q19/68 → q18/65; all 65 next q18/64 trials failed, best orthogonal norm 0.00625. Proven q21/84 → q20/79; all 79 next q20/78 trials failed, best 0.03904. Compared with imported applicable PI literature Takaki q21/85 (no same-degree point tables), both are genuine reductions of the previous Atlas upper bounds; numerical checks passed, no minimality claim.

## Prescribed weights and boundary collocation

- `code/fixed_weight_design_search.py` (damped Newton, hemisphere parametrisation, node removal) reaches far fewer nodes than the ring constructions, e.g. degree 51 equal weights 2576. TW (density sqrt(1−r²)) starts from nodes uniform on the hemisphere and reaches about n²/4 nodes, e.g. 678 at degree 51.
- `code/disk_boundary_collocated_search.py`: D2 orbits plus boundary ring, odd degrees up to 31 found (degree 31: 218 nodes, about 600 s).

- High q97/99/101 boundary-collocated D2 rules: exact dyadic expansion of existing orbits (`snap_disk_d2.py`) removes roundoff between reflected boundary nodes, max coordinate displacement1.21e-15, no float weight changes; stock family unchanged. Strict stored residuals2.5e-16/1.7e-16/1.8e-16 rather than >1e-11; all three strict PI local proofs pass within1.3e-13. No proof tolerance or boundary ring changed.

- Joint fits (degree low/high, K/H) 2/4 3/7, 3/5 4/9, 4/6 9/13, all PI with genuine sharing and local joint proof. q4 H6 K3–5 failed (min residual .103); q5 H8 K4–6 failed (.122), K7 numerical fit invalid; q6 H12 K8–10 failed (.00827), K11 numerical fit invalid. At H13 K8 minimum .004389. q5 needs exact central expansion and high-precision joint correction (`code/embedded_disk_polish.py`): snapping the nearly antipodal layout then solving both even-moment systems in 220-bit arithmetic yields a rigorous joint proof.

- Embedded q9/11 K22/H38 fully shared, q10/12 K33/H46 partially shared with 32 shared plus one extra (47 evaluations); joint lower≤7.59e-17, dist≤2.95e-14. q11 H36/37 .01609/.01972, H38/K20 .01515; q12 cost46 candidate invalid, H50/K24 fully shared dominated by total cost.

- Warm-union deletion (`code/embedded_union_reduce.py`): fully nested PI (lower/upper K/H) 6/8 11/23 (27→23), 7/9 12/26 (31→26), 8/10 16/37 (49→37); all joint proofs. q8 H22 failed ≥0.01065, q9 H25 best 5.21e-11, q10 H36 best .006128. q7 H16 from boundary stock H17 K9 with changed lower support failed (best 1.80e-8), central H14–15 also no valid pair; central-only q9 H23–24 failed. The union starts preserve exact lower nodes while upper-only points are removed.

- EQW q20: direct warm nearest single deletion of q20/210 at 209–201 failed (best norm .000401 at209); alternate lower-count degree lifts not repeated. `round_equal_free_warm.py`.

- EQW q20 warm q20/210 deletion N208–194 stalled (best orthogonal norm .001032 at 208, near-collision). Splitting q19/172, fitting q19, then lifting q20 at N202/198/194/190 also failed (best .009807 at198).

- Disk q5/7 K8/H16 (H17→16 using high-only deletion), stock residual4.241e−16, joint residual1.008e−16 dist1.597e−15, minw3.001e−6 margin.02628 sep.26520. H15 .06972, K7/H16 .1089, K7/H17 numerical fit failed joint proof. Disk q13 H54 K28 best .0003422; no fit. All three fully shared PI and family checks pass.

- Embedded q11/13 K42/H57 (68→57; H56 best9.617e-10), q12/14 K54/H67 (84→67; H66 1.075e-12 joint failure, K53 9.382e-8). Warm high support + cert pruning (`embedded_high_seed.py`, `embedded_cert_prune.py`). Both stock and ordinary strict ≤2.8e-15, joint lower≤2.42e-16 distance≤3.17e-9.

- Embedded q13/15 K55/H79, q14/16 K65/H88, q15/17 K68/H98 from 84/90/103 via joint warm refit and support pruning; stock upper residuals <=7.07e-16, joint strict distances <=1.12e-10. H78 best3.768e-9, H87 best1.607e-6 and K64 best1.263e-6, H97 3.04e-5. `embedded_high_seed.py`, `embedded_cert_prune.py`.

- Positive unisolvent q1/3,q2/6,q17/171,q19/210,q20/231 from rotated Jacobi radial and uniform azimuthal products by support elimination; stock checks pass, residual <=8.49e-16, q17 condition679.92. All N=dim(P_q), smaller N cannot interpolate degree q. `code/round_interpolation_rank.py`.

- Embedded q16/18 H112/K82 warm q25/114 upper q21/84 lower: short fit2.52e-11, extended 35s fit1.85e-13 but failed stock pair acceptance. H114/K86 best8.267e-12 also not admissible. q17/19 H118/K85 best1.309e-8; no candidate.
- Fixed mass degree 16 from proven q17/128: unrestricted polar Zernike Newton and cyclic fresh starts failed; gradual single-mass fade .8→0, deleting then jittering near pairs, gives 127→126 (residual4.37e-15, margin .02807, sep .000534). q125 fade failed best5.68e-4; q18 from q19/172→170, smaller169–164 failed best6.78e-4. `disk_equal_fade.py`, `round_equal_free_warm.py`.

- EQW concentric regular polygon rings (`disk_mixed_regular_rings.py`): common D2 or higher mirror axes through half-step phases, exact angular Fourier averaging, fixed-weight Zernike fitting. q5/12 D6, q7/16 D8, q9/36 D6, q11/48 D12, q13/84 D14, q15/96 D16, q17/155 D2, stock residual ≤1.13e-15, margins ≥.02336. q7 and q15 replace the same-count rotational-only alternatives with additional mirror symmetry; q17 reduced 162→158→155, N154 missed1.05e-4; q13≤82 missed4.82e-6. All numerical candidates, CI proof pending.

- Fully symmetric prescribed-density disk rules q5/10, q7/18, q9/28, q11/40 use independent circular D2 orbits (centre, axis pairs and general four-point reflection orbits) with normalized sqrt(1−r²) weights. Analytic Zernike Jacobian includes both radius dependence and weight normalization. Seeds 3455/3457/3459/3461: lower counts q5 6–9 (best N8 1.10e−5), q7 14–17 (best N17 .003108), q9 24–27 (best N26 .001531), q11 36–39 (best N39 .0007363) did not fit; no impossibility claim. At accepted sizes stock moment residuals ≤8.49e−16, density deviations ≤2.02e−16, minimum separation ≥.14218 and minimum margin ≥.007347. `code/disk_theoretical_orbits.py` is dispatched by the symmetric theoretical-weight family; actual degree-5 domain wrapper accepted 10 nodes. Numerical candidates, CI interval proof pending.
