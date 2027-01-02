# Efficiency and filter-specific node-count references — decision note

Research on 29 December 2026. **Proposal, not a change to the website.** The owner wants to choose the reference after comparing formulas against actual Atlas rules. Keep the mathematical source and status visible in chart/tooltips and documentation. Do not equate an equation count with a proof of nonexistence.

## 1. Three different quantities

Use \(p\) for algebraic degree and \(N\) for the actual number of nodes. Let \(d\) be the intrinsic dimension of the region, and \(D(p)\) the dimension of restrictions of polynomials through degree \(p\) on that region.

**A — node-count efficiency (McLaren).** McLaren (1963), [original paper](https://doi.org/10.1090/S0025-5718-1963-0159418-2), defined the ratio of integrated independent functions to free constants. Ahrens–Beylkin (2009), [§3.1, equation (3.5)](https://amath.colorado.edu/faculty/beylkin/papers/AHR-BEY-2009net.pdf), uses:

\[
\eta_M=\frac{D(p)}{(d+1)N},\quad R_M=\frac{D(p)}{d+1}.
\]

For full-dimensional regions \(D(p)=\binom{p+d}{d}\); on a sphere \(S^d\subset\mathbb R^{d+1}\), \(D(p)=\binom{p+d+1}{d+1}-\binom{p+d-1}{d+1}\) (a binomial with upper index below the lower index is zero). On S² this is precisely \((p+1)^2/(3N)\). Use the unrounded ratio for efficiency; round up only when displaying a candidate node count. It measures compactness across families and does not change just because the user toggles a filter. Values >100% are meaningful: fewer nodes than the naive parameter count, not a violated lower bound. [Potter, eq. (2.6), §2.4](https://sampotter.github.io/papers/cut-cell-quadrature.pdf) likewise discusses the general polynomial ratio following Xiao–Gimbutas and its generic rather than universal interpretation; [Takaki–Forbes–Rolland, Eq. (2)](https://doi.org/10.1016/j.cam.2021.114076) uses the ceiling of this 2D value for the disk.

**B — family-specific target or estimate \(R_F\).** For free weights, exploit the actual geometry and the symmetry group required by the *filter*. For fixed weights, one overall normalization equation is automatic; the generic unstructured estimate is \((D(p)-1)/d\). This is an Atlas parameter-count adaptation, not a new published theorem: it assumes generic independent equations and no extra geometric constraints. For free negative versus positive weights and outside versus inside, the local dimension is not automatically changed by an inequality, so this counting estimate cannot honestly distinguish every filter. Published symmetry targets below are more informative than a naive generic orbit model.

**C — proven lower bound \(L_F\).** Show \(100 L_F/N\) if the question is how close a rule is to a *proved* necessary number of nodes. The bound is filter-dependent where a theorem covers the specified conditions. The ratio is at most 100%; it can be low merely because the lower bound is weak. Keep it separate from an estimated target. For a numerical evaluation of a proven formula (e.g. Gauss-weight bounds below), only use an integer ceiling in a certified bound after a conservative enclosure or exact verification.

There is also a fourth, application-dependent comparison: [Diallo–Worku (2026), §6.1, Eq. (7)](https://arxiv.org/pdf/2601.14488) defines node savings \(1-N/N_r\) versus a constructed reference (Gauss products or combinations of lower-dimensional rules). This is useful as a separate optional chart mode; it is not efficiency relative to an attainable theoretical optimum.

## 2. Domain and family rules

| Region | intrinsic \(d\) | D(p) | degrees of basic invariants for the Atlas full symmetry |
|---|---:|---|---|
| Interval | 1 | p+1 | 2 |
| Triangle | 2 | C(p+2,2) | 2,3 |
| Square | 2 | C(p+2,2) | 2,4 |
| Disk | 2 | C(p+2,2) | 2,2 (D2 convention) |
| Sphere S² | 2 | (p+1)² | 4,6 (octahedral, eliminate squared radius) |
| Tetrahedron | 3 | C(p+3,3) | 2,3,4 |
| Cube / Ball | 3 | C(p+3,3) | 2,4,6 |
| Pyramid | 3 | C(p+3,3) | 1,2,4 |
| Prism | 3 | C(p+3,3) | 2,2,3 |
| Hypersphere S³ | 3 | C(p+4,4)−C(p+2,4) | 4,6,8 |
| Pentatope | 4 | C(p+4,4) | 2,3,4,5 |
| Tesseract / Hyperball | 4 | C(p+4,4) | 2,4,6,8 |

An invariant dimension is obtained by counting nonnegative exponent tuples with weighted sum at most p using the displayed generator degrees. These follow from the symmetric polynomial ring on barycentric coordinates, signed-permutation invariants (elementary symmetric polynomials in squared coordinates), and the quadratic sphere relation; the direct product groups give the prism and pyramid lists. They count independent invariant equations, not nodes. A symmetric rule has an integer number of orbits of each type, each contributing its orbit size to N and its number of position parameters plus (for free weights) one weight. [Witherden–Vincent (2015), §§2–3](https://arxiv.org/pdf/1409.1865) tabulates orbit types and dimensions; [Wang–Papanicolopulos (2023), Eqs. (7)–(13), (27)–(28)](https://doi.org/10.1007/d00366-023-01845-4) gives consistency conditions for the tetrahedron. A naive orbit count without consistency constraints can allocate too many nodes on low-dimensional strata. A feasible orbit structure only estimates a candidate count, not existence of a positive rule. True symmetry-specific lower bounds can also derive from equivariant rank via irreducible representation multiplicities ([Collowald–Hubert (2018)](https://doi.org/10.1111/sapm.12240)).

### Published symmetric target formulas

- Triangle and tetrahedron: [Worku–Hicken–Zingg (2025), Eqs. (7)–(12)](https://arxiv.org/pdf/2409.02027), using earlier symmetry consistency estimates. Existing Figure F already implements these under `efficiencyEstimate`; they should be applied only where full simplex symmetry and free weights are required. For p=21 they give respectively 85 and 472 nodes.
- Square: [Zaidi (2026), Thms. 6.6 and 7.1, Eq. (7.2)](https://www.preprints.org/manuscript/202612.0607) distinguishes the proven fully symmetric lower bound \(B(k)=M_{\mathrm{Möller}}(k)+[k\equiv2\pmod4]\) from the balanced feasible configuration estimate \(N^*(k)=2A+2C-c\), where \(k=\lfloor p/2\rfloor\), \(A=\lfloor(k+2)^2/4\rfloor\), \(C=\lfloor\lfloor k/2\rfloor^2/4\rfloor\), \(c=(A-C)\bmod2\). Full symmetry makes an even degree automatically exact at the next odd degree. At p=21 \(N^*=84\), \(B=72\); the paper explicitly does not claim existence at \(N^*\) or a universal lower bound from it.
- Other symmetry groups: use verified orbit types and constraints before publishing an orbit-based estimate. A simple generic orbit count can fail spectacularly at low degree. E.g. on S² p=21 there are 14 octahedral invariant moments, but assuming only 48-element generic orbits with 3 parameters would give 224 nodes as a continuous estimate, whereas the Atlas already has a fully symmetric rule with 170. Special orbits matter.

### Equal weights

For any normalized one-dimensional affine marginal of the domain, take \(m=\lfloor(p+1)/2\rfloor\). If \(\lambda_1,\lambda_m\) are the normalized outer weights of its m-point Gaussian rule, [Bernstein'd bound as stated in Peled (2010), Thm. 1.6](https://arxiv.org/pdf/0903.4625) gives
\[
N\ge \left\lceil1/\min(\lambda_1,\lambda_m)\right\rceil.
\]
The projection preserves degree-p exactness and equal weights even if some projected nodes coincide. Take the maximum with existing valid rank/other lower bounds and over available marginals. Uniform simplex barycentric coordinate has Beta(1,d) distribution, pyramid height Beta(1,3), ball coordinate Jacobi exponents (d−1)/2, sphere S^d coordinate exponents (d−2)/2. For cube/square/tesseract a diagonal sum of independent uniform coordinates has an Irwin–Hall marginal; its outer weights can be computed by a stable univariate quadrature recurrence on the polynomial pieces. The real-valued bounds in the examples below were evaluated numerically; verify conservative rounding in a production rigorous-bound calculation.

The sharp orders of growth do not give finite constants: [Korevaar–Meyers (1994)](https://pure.uva.nl/ws/files/2851991/179_2354y.pdf), [Dai–Feng](https://arxiv.org/pdf/1705.04864), [Gilboa–Peled](https://arxiv.org/pdf/1507.01505). Interval p²; square/triangle p⁴; disk p³; S² p²; tetrahedron/cube/prism/pyramid p⁶; ball p⁴; S³ p³; hyperball p⁵; tesseract/pentatope p⁸. These orders explain why fixed-weight volume rules cannot be judged adequately by just the generic coordinate count.

For spherical designs, [Delsarte–Goethals–Seidel (1977), spherical codes and designs](https://doi.org/10.1007/BF03187604) gives the familiar special lower bound on S^d: for p=2k, \(\binom{k+d}{d}+\binom{k+d-1}{d}\); for p=2k+1, \(2\binom{k+d}{d}\). E.g. S² p21 equal weights needs at least 132 points.

### Theoretical weights

The Atlas uses \(w_i=|\Omega|\rho(x_i)/\sum_j\rho(x_j)\). All weight parameters are determined by nodes, so generic counting uses \((D-1)/d\). According to the current family definition the physical weights are constant on Sphere, Ball, Hypersphere and Hyperball: there the Equal Weights bounds apply exactly. On other domains the density varies, so do not import the equal-weight inequalities or their asymptotic constants. No published universal stronger finite-degree bound for these nonconstant Atlas weights was identified.

### Interpolation

For recorded interpolation degree k and full-column-rank Vandermonde, \(N\ge D(k)\). Degree-p exactness already requires P_floor(p/2) to have full rank, since a polynomial of that degree vanishing at every node would have its squared integral equal to zero. A filter that only identifies intentional interpolation families does not prescribe a higher k, hence it does not by itself have a universal stronger degree-p count. An independent interpolation utilization \(D(k)/N\) and the existing condition number \(\kappa_2\) are meaningful. [Vioreanu–Rokhlin (2014)](https://doi.org/10.1137/110860082) treats stable polynomial interpolation together with quadrature, not a universal p-only optimal point count. Atlas example [CA-T2-08-21-PI-VR14](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/literature/2d/triangle/interpolation/vioreanu_rokhlin_2014/CA-T2-08-21-PI-VR14.json): p=8, k=5, N=21, D(k)=21, interpolation utilization 100%, κ₂=3.421, McLaren efficiency 71.4%.

### Boundary and recursive collocation

[Worku–Hicken–Zingg (2024), §2](https://arxiv.org/pdf/2311.15576) discusses diagonal-E SBP facet degree conditions. The actual Atlas checker requires p_f=p on square/cube and p_f=2 floor((p+1)/2) on triangle/tetrahedron. Other domains do not currently define the same boundary filter (except interval Lobatto in the UI).

A rigorous derived interior bound for a convex polytope: let b be the product of its F affine facet functions, positive inside and zero on the boundary. Since every \(b g^2\) with deg g≤floor((p−F)/2) integrates exactly and vanishes at all boundary nodes, the interior node evaluations must be injective on that polynomial space. Therefore \(N_{int}\ge\dim P_{\lfloor(p-F)/2\rfloor}\), zero when p<F. Add distinct face/edge/vertex counts, then take max with the ordinary lower bound. For polygons, each of F edges needs at least ceil((p_f+1)/2) nodes and at most F shared vertices can be counted twice, yielding \(N\ge N_{int}+F(\lceil(p_f+1)/2\rceil-1)\). For recursive polygons, the endpoints are prescribed so use Lobatto count ceil((p_f+3)/2). For 3D recursive cases sum disjoint strata: vertices + each edge'd open-edge rank count + each face'd interior bubble rank count + volume interior bubble rank count. The checker uses p_edge=2 floor((p_f+1)/2)−1. For the interval Lobatto case \(N\ge\lceil(p+3)/2\rceil\), achieved. These are lower bounds derived from published facet constraints, not a formula promising a realizable rule at the bound.

## 3. Concrete Atlas values and competing percentages

All examples below are actual rule files in main at snapshot `eac8b9b39ae51b93edc333d3fb5820a412f8674a` (29 December 2026). p=21 except the one explicitly shown for interpolation above. The right reference columns have different mathematical meanings: a tilde marks an estimate (not a necessary condition), ≥ marks a lower bound. Percentages use the reference divided by actual N.

| Domain / family | Actual N | McLaren efficiency | Family-specific reference | Ratio |
|---|---:|---:|---|---:|
| Sphere PI | [156](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/asym/PI/sphere/CA-S2-21-156-PI-MPC.json) | 103.4% | ordinary rank ≥121 (old Z was 121) | 77.6% |
| Triangle symmetric PI | [87](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/sym/PI/triangle/CA-T2-21-87-PI-MSYM.json) | 96.9% | ~85 Worku | 97.7% |
| Square symmetric PI | [85](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/sym/PI/square/CA-C2-21-85-PI-MSYM.json) | 99.2% | ~84 Zaidi balanced; ≥72 Zaidi/Möller | 98.8%; 84.7% |
| Tetrahedron symmetric PI | [504](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/sym/PI/tetra/CA-T3-21-504-PI-MSYM.json) | 100.4% | ~472 Worku | 93.7% |
| Triangle equal weights | [580](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/asym/equal_weights/triangle/CA-T2-21-580-PI-EQW.json) | 14.5% | ≥471 Bernstein (Beta marginal, numeric illustration) | 81.2% |
| Square equal weights | [432](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/asym/equal_weights/square/CA-C2-21-432-PI-EQW.json) | 19.5% | ≥261 Bernstein (diagonal marginal) | 60.4% |
| Tetrahedron equal weights | [5612](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/asym/equal_weights/tetra/CA-T3-21-5612-PI-EQW.json) | 9.0% | ≥3554 Bernstein (Beta marginal) | 63.3% |
| Cube equal weights | [3291](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/asym/equal_weights/cube/CA-C3-21-3291-PI-EQW.json) | 15.4% | ≥1057 Bernstein (diagonal marginal) | 32.1% |
| Sphere equal weights | [234](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/asym/equal_weights/sphere/CA-S2-21-234-PI-EQW.json) | 68.9% | ~242 generic fixed-weight count; ≥132 spherical designs | 103.2% (unrounded estimate); 56.4% |
| Triangle theoretical weights | [129](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/asym/theoretical_weights/triangle/CA-T2-21-129-PI-TW.json) | 65.4% | ~126 fixed-weight count | 97.7% |
| Triangle boundary collocated | [117](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/sym/boundary_collocated/triangle/CA-T2-21-117-PI-SBP.json) | 72.1% | ≥88 bubble + distinct edge bound | 75.2% |
| Square boundary collocated | [125](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/sym/boundary_collocated/square/CA-C2-21-125-PI-SBP.json) | 67.5% | ≥85 bubble + distinct edge bound | 68.0% |
| Tetrahedron recursive | [1015](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/sym/recursive_collocated/tetra/CA-T3-21-1015-PI-SBR.json) | 49.9% | ≥449 disjoint strata | 44.2% |
| Cube recursive | [1349](https://github.com/jukzi/cubature_atlas/blob/eac8b9b39ae51b93edc333d3fb5820a412f8674a/rules/atlas/sym/recursive_collocated/cube/CA-C3-21-1349-PI-SBR.json) | 37.5% | ≥518 disjoint strata | 38.4% |

In particular the present Sphere Z is the rank lower bound (121 at p21), not McLaren'd reference (484/3≈161.33). The difference explains 77.6% versus 103.4% for the same 156 samples. For equal-weight triangle the naive fixed-weight estimate is only 126, whereas the marginal yields a necessary count near 471. Do not use equal-weight asymptotic order with an invented coefficient.

## 4. Decision options

1. **Counting target**: replace/augment Z with a labeled filter-adaptive estimated reference and use 100 R_F/N in Figure F; preserve proven L separately. For constraints without established counting criteria, mark the estimate as generic or unavailable.
2. **Proven lower bound only**: replace/augment Z with L_F, use 100 L_F/N. This has a precise meaning and never exceeds 100%; progress may look small when bounds are weak.
3. **Both (recommended)**: chart/table reference-mode selector, e.g. classical McLaren, family target, proven bound. In the table show the currently selected reference in a clearly named column (retain existing L where applicable), same reference in chart; labels/tooltips identify source, formula, assumptions, and proof/estimate status. Use the same p and active filter for table and chart. Don't let a filter that merely allows negative or exterior points imply those properties are mandatory, and don't imply all intentionally interpolatory rules have the same interpolation degree. A separate Savings vs product option is possible and is an application-dependent metric, not a substitute for the theoretical optimum. No fabricated reference where knowledge is insufficient.

The efficiency chart should use exact p for plotted rule markers, ignore null/missing counts, and respect the active filter. Keep available actual higher-degree rules as eligible for the requested-degree table, but compute actual-rule efficiency from actual attained degree when describing the rule itself. Never clamp >100% for estimates; never claim an estimate proves impossibility.

## 5. Frozen empirical lower-envelope factors (30 December 2026)

The owner selected a **fixed documented factor per domain/filter**, designed to be approximately a lower envelope, not a typical count or a theorem. The baseline formulas above are unchanged and identified in the hover. The factor table is [reference_data/efficiency_factors.json](../reference_data/efficiency_factors.json), calibrated from main at commit `261fec0a558d5ae97bb2d88a424c5e2fa7ab603d`.

Use the smallest PI rule of each exact degree in the intended interpolation literature folders, the Atlas SBP/SBR families, or the Atlas EQW family (including the interval literature EQW folder). For an explicit interpolation degree include a smaller collocated rule of that degree if present. For each domain/category with at least five distinct grades ≥11, use those grades; otherwise require at least three distinct grades ≥5. Compute the 10th percentile of N / R_math(p) using the unrounded original mathematical reference, then round the factor down to two decimal places. The JSON records grade range, independent sample count and how often the scaled reference is at most the sampled count. Below the calibrated grade range or without enough data use the unmodified model. Use the maximum of applicable multipliers for intersecting filters, not their product; retain the moment-rank and equal-weight projection/design floors. In particular a multiplier below one does not override those necessary constraints. The estimate can exceed an observed count; it is **not a proven lower bound**. No live refitting or use of the current rule count in the webpage. The openly reproducible script `python tools/calibrate_efficiency_factors.py --revision 261fec0a558d5ae97bb2d88a424c5e2fa7ab603d` reproduces the JSON; run manually when revising the calibration.

Examples at degree 21 (smallest count in the above sample):
| Filter/domain | Original Z | Factor | Revised Z_F | Observed N |
|---|---:|---:|---:|---:|
| Interpolation, sphere | 162 | 3.00 | 484 | 484 |
| Interpolation, triangle | 85 | 1.02 | 87 | 91 |
| Boundary-collocated, triangle | 96 | 1.12 | 107 | 117 |
| Boundary-collocated, tetra | 561 | 1.72 | 965 | 1015 |
| Boundary-collocated, cube | 574 | 1.85 | 1061 | 1349 |
| Equal weights, triangle | 471 | 1.22 | 575 | 580 |
| Equal weights, tetra | 3554 | 1.56 | 5545 | 5612 |
| Equal weights, cube | 1057 | 2.16 | 2284 | 3291 |
| Equal weights, sphere | 242 | 0.96 | 232 | 234 |

Numerical search: the shared estimate supplements the existing local same-family scaling for equal weights and boundary collocation (and equivalent theoretical weights on round domains). It raises an implausibly low cold-start centre but never changes the independently proved lower bound, real-resource checks, admissibility, incumbent caps or subsequent deletion. Interpolation currently has no dedicated Atlas search family. Exact low-degree or sparse-domain estimates remain unchanged.
