# Hypersphere (S³) search notes


- Hypersphere embedded q1/3 K2/H8 (joint dist9.27e-14), q3/5 K8/H24 (dist4.18e-14), and q5/7 K24/H58 (dist2.503e-13). Antipodal even harmonic fits with warm upper and lower orbit pairing, seeds625/633 (`embedded_four_central.py`). q3 cardinality8 reaches centrally-symmetric lower bound, K2 minimum on sphere. q5 H22/K8 failed .11756, K10 numerically valid but joint rank deficient. q7 H52/K24 numeric valid joint/upper fail, H54/K24 and H56/K24/26 joint fail; H58 strict. q2/4 H18/K6 joint passes but ordinary proof lacks bijective antipodal pairs; q4/6 H44/K20 warm residual .01226, no fit. All final stock numeric/family and strict ordinary/joint passed, joint residual≤6.77e-16.

- S3 even EQW from q11/120, q15/336, q19/720 via warm unrestricted balanced deletion: q10 N116–99 best orthogonal .04207; q14 N332–324 best .01144; q18 N716/712 best .007977; no candidate. Use antipodal or other structured starts for large S3 to suit certifiable proof dispatch.

- Embedded q4/6: exact high42 and lower20 starting union after coordinate overlap H60/K20, all shared; H59 five high-only deletion fits failed min .002088. Stock upper1.75e-12 and strict joint lower1.145e-13 distance1.43e-10; seed723, `embedded_union_warm.py`.

- Embedded q2/4 K6/H22, mixed antipodal upper and unrestricted lower chart (`embedded_four_mixed.py`), 26→24→22; H20/K6 and H22/K5 failed. Robust sep .91940, joint lower1.98e-16 distance7.05e-15, upper strict1.62e-15 distance4.2e-14. q6 H58/K23 near numeric invalid, partial H42/K18 union59 joint failed.

- Hypersphere equal (and therefore theoretical) weights at even degrees using unrestricted harmonic Newton on unit tangent spaces, balanced deletion: q8/114→97, lower96–93 best .000485; q12/308→275, lower274/273 failed .00013045/.00026925. Stock residuals <=1.44e-15 and separation >=.31278. `round_equal_free_warm.py`.
- Hypersphere q16/624→599 same approach, residual1.41e-15, separation .23908; N598 best2.10e-5 and N597 .02152 failed. EQW and TW identical surface weights.

- Existing #3590 q4/6 H46/K20, unchanged JSON: unrestricted sphere3 rigorous upper PASS (residual≤4.3e-17, witness distance9.4e-13), independent joint PASS (lower9.31e-17, distance2.30e-14,195 equations). Earlier failure was from the old antipodal-only route. CI retry on current main remains pending.
- Hopf products (Okuda 2015, Lindblad 2025): regular q+1-gons in complex Hopf fibers over a PI S² base of degree floor(q/2), with weights multiplied by π/(2(q+1)), deliver PI S³ cubature. Derived q14/330, q16/476, q20/882, q21/924; EQW q16/612, q20/1260, q21/1320, all stock numerical/family residual ≤2.16e-15. Direct one-fewer polygon vertices fail (residual 8.29e-8–1.52e-5); five phase-optimization starts at q20/840, q16/448 stagnated at normalized holomorphic residual .01804 and .24374. Further scope: q24/1450, q26/1728 and higher via compact S² rules; no claim of optimality.

- Fixed-node interpolation proof: rational stereographic nodes, homogeneous nested Gegenbauer polynomials (inner Chebyshev T/U) and native Arb matrix allocation instead of Python M-by-M object list. Stock q16/1785 fixed-node proof succeeds (distance1.22e-15, 73.2s, measured peak RSS1.86GiB); q18 budget still requires sufficient free RAM, no claim of q18 proof yet. All original stored residual and distance checks unchanged.

- Regular Hopf product proof: project proposed fibers to S², prove the lower-dimensional base with the existing sphere interval verifier, rigorously bound the lifted exact points/weights and match all nodes bijectively. Fourier cancellation and the Hopf pushforward justify exactness. All seven unchanged #4010 candidates locally pass full radial stored residual≤1.35e-14, witness distance≤2.97e-12 in .15–.38s; generic first proof failed after5723s. No change to family or stored residual checks.

- Seven regular Hopf-product rules from #4010 now strictly proved in actual CI (job164348517226 each .2–.5s, stored≤1.3e-14), after merged radial proof route. Embedded q8/10 H144/K108/S69/U183, aligned Hopf product release U216→183 seed26012; U182 failed6.712e-5, stock upper/lower1.44e-15, lower defect7.978e-4, sep.05996; q9/11 H168/K120/U264 rank deficient1.68e-14. See `embedded_s3_hopf.py`.

- Embedded q5/7: exact published F4 upper 48-node configuration, lower uniform 24-cell (axes + hypercube vertices, or the two-coordinate orbit). Replacing a numerically rotated nearly-antipodal F4 warm fit by the original exact source coordinates gives a common exact algebraic witness, separately verifies all even moments and lower degree-six defect, and bounds the joint distance below 8e-17. `embedded_f4_exact_copy.py`; no source data adjusted. In #4033 the q4/18 and q8/98 original pairs also pass the joint numerical-input interval checks locally.

- Full-symmetry embedded upper degree 3 is impossible with exact lower degree 1: a normalized signed-permutation invariant rule on the unit sphere has zero odd and mixed second moments; all diagonal second moments agree and sum to 1, so it integrates every polynomial through degree 3. The lower degree-1 defect required by the embedded validator cannot occur.

- B4 embedded q3/5 K8/H24/U24 uses the axes and hypercube vertices with independent lower weights on the axes. q5/7 K24/H48/U48 is an exact copy of the proved F4 pair. Stock numerical and both symmetry checks pass; new destination proofs pending.

- Unrestricted fixed equal weights p16/N599 (#3852): exact stereographic charts and orthogonal Hopf Fourier–Jacobi equations (1784 equations, 1797 coordinates) with streamed Arb derivative blocks and certified outward BLAS products. Unchanged EQW and TW inputs pass strict PI, stored residual 1.251e-14, physical witness distance ≤4.073e-10, 37–49 s; all weights exactly 1/599 of the surface measure.
