# Search notes: solver, all domains

Lessons on the numerical methods that hold for more than one domain. Start with [SEARCH_PROMPT.md](SEARCH_PROMPT.md). "Sum" is the sum of N − atlas over the PI cells of a test range; smaller is better. deg/N means degree/nodes.

CI search diagnostics: the family driver runs specialist subprocesses unbuffered and prints a bounded initial/final log on completion or timeout, including partial stdout/stderr. A completed numerical miss is not an impossibility proof; use actual attempted counts and residuals with `result_seconds` to choose a changed strategy.

## `code/cubature_generic.py`
- **4D pentatope**: degree 3, 8 nodes, symmetry none, seed 41, variable projection reached PI (normalized monomial residual 4.2e-17). All eight one-node deletions followed by 100 LM steps on relative monomial errors stalled above 4.7e-3.


- **Automatic N** (no `--points`): the ladder takes N from dim P_{floor(n/2)} upward, all groups per N, stops at the first PI rule, then retries N − 1, N − 2, ... with more Halton starts. It reached the atlas count in every cell tested: square and triangle 1 to 20, cube 1 to 12, tetrahedron 1 to 11 (up to 21 minutes per cell on 4 cores). Do not start the ladder at Z: cube degree 10 has a Td rule with 71 < Z = 72 nodes. Extra start rounds matter (cube 9/48 appears only in round 2).
- **Stratum test** (in the solver): for every stratum S (axis, mirror plane, centre) the orbits outside G.S need at least M_G − dim P_n(S) unknowns. It skips hopeless starts and made the ladder 2.9 times faster on 78 cells.
- **`--single-start`** (one start per group at N_G = ceil(|G| M_G / (d + 1))): PI in 119 of 124 cells within 2.5 minutes, but N <= Z only in 20; N_G is too high, for the tetrahedron with full symmetry by up to 50 %. Choosing the smallest N with enough unknowns instead gives PI in only 52 to 55 of 124 cells.
- **`--weights varpro`** (default): a variable projection stage V (nodes only, weights by linear least squares) before stage A. Sum: square 3 to 45 334 -> 213, triangle 3 to 30 166 -> 156, cube 3 to 21 406 -> 299, tetrahedron 3 to 17 731 -> 716. A continues from V only if V reached a residual below 1e-2, else from the original start; always continuing from V is worse on the tetrahedron. The gain is a better basin for A, not that V solves.
- **Stage B** (free, unsymmetric or PO) is kept: without it more cells reach PI, 1.5 times faster, but the sum grows (square 206 -> 257, triangle 122 -> 142).
- **Large runs**: a tetrahedron run at degree 60 needs about 4 GB, from degree 63 about 6.5 GB; parallel runs were killed on 16 GB. Checkpoints: `CUBATURE_CHECKPOINT`. Several BLAS threads while the other cores are busy are far slower (956 s instead of 20 s in one case).
- **Speed changes must keep results bitwise identical**: a change of rounding at 1e-16 already lost a rule (tetrahedron 18/354 PO).

### Favorable (degree, group) pairs (`code/favorable_pairs.py`)

Pairs whose default start reaches N_G without filling or trimming converge more often (62 of 73 against 110 of 227 up to degree 60), but N_G is usually above Z and the atlas. On the square the rotated angle lattice only has the sizes 2k(k+1) and 2k(k+1) + 1; C4 is favorable at 1, 2, 3, 6, 7, 10, 11, 24, 25, 62, 63. A D4 rule of even degree p is exact to p + 1. Cube: no PI rule below the atlas. Tetrahedron up to degree 40: only 2 favorable pairs.

### Tried without gain in the solver

| Idea | Result |
|---|---|
| Normalised monomials as moment basis | PI only up to square degree 14 and triangle degree 8 |
| Orthonormal basis scaled to maximum 1 | about the same N, 20 to 80 % slower |
| Damped angle coordinates (a = 0.9, 0.99, 0.999, a(N)) | no trapping at the boundary, but not better than cartesian; gains and losses in single degrees; 1.2 to 1.6 times slower |
| Pure angle coordinates | nodes get trapped on the boundary (cube sum 1566 against 406) |
| Coarse-to-fine displacement fields (K = 1, 2, 4, 8, 16) | 25 cells better, 10 worse, success rate per start not higher, 10 to 30 % slower; in `cube_cheb_s6.py` 0 of 18 against 11 of 18 |
| Frequency-ordered orthonormal basis of the same unknowns | only the damping changes; 3 cells better, 4 worse |
| Stopping hopeless runs from the residual history | loses 6 to 32 of 117 converging runs (they still had residual 0.27 at step 50) |
| Pointwise stopping tests (left null space share, Gauss-Newton step length) | stop useful runs |
| sum(w^2) direction from the damped factorisation | 3 to 25 % faster, but loses PI cells; tetrahedron 9, 11, 14, 15 much larger |
| Dense block form of the symmetry projection | up to 2 times faster, changes rounding (see above) |

What does stop only hopeless runs (in the solver, stages A and B, off when A starts from V): the residual fell by less than 1 % over 10 steps and the relative moment gradient |J^T r| / (sigma_max |r|) stayed below 1e-3. It saved 7.7 % of the time (3 % with stage V); most hopeless runs crawl with a good linear model, so no pointwise test can save much more.

## Maps for weights and nodes

Triangle, all nodes and weights free, 40 random starts per cell with the same seeds, `scipy` trf; success = residual below 1e-12 and all weights above 1e-8. Only large differences count.

| Map | 6/12 | 8/16 | 9/19 |
|---|---|---|---|
| weights s^2 (box nodes) | 22 | 5 | 26 |
| weights e^s (box nodes) | 37 | 4 | 22 |
| weights softplus (box nodes) | 33 | 4 | 29 |
| weights \|s\| (box nodes) | 3 | 0 | 2 |
| weights free (box nodes) | 3 | 0 | 2 |
| nodes barycentric squares (softplus) | 40 | 12 | 24 |
| nodes sigmoid on Duffy (softplus) | 40 | 5 | 31 |

- Positivity is the hard part: with free weights 36 of 40 runs converged at degree 6, only 3 with positive weights.
- The sigmoid was fastest in wall time. Neither node map reaches the boundary exactly, so polish rules with boundary nodes afterwards.
- Pull boundary nodes inside by solving again with b = delta + (1 − 3 delta) s^2 / sum s^2.
- With w = wmin + v^2 a node with v = 0 is a dummy node: drop it and solve again, this gives a rule with one node less.

## Levenberg–Marquardt

- Stagnation stop: stop when over the last `win` steps neither the residual fell by `gain` (relative) nor an unknown changed by `dq`. Start damping 0.1 worked where 1e-4 gave wrong minima; test your own.
- Exact geodesic acceleration (`code/square_cheb_c4.py`; Transtrum and Sethna 2012): second derivatives from the Legendre ODE, Cholesky, residual-only trial steps, delayed gratification (`lam /= 1.5`, `lam *= 5.0`), monotone descent until `res < geo_tau = 1e-3`. All 9 test rules converge with 17.7 times fewer iterations and 11.1 times less time. Finite-difference acceleration stalled at 4.1e-7 on square 51/452.
- In x = sin(s) coordinates outer nodes freeze on |x| = 1 at high degree. Solve in plain coordinates and add a smooth boundary hinge afterwards.
- `dsyrk` instead of `J.T @ J` was slower (Fortran-order copy).
- Evaluate basis recurrences once per index, not once per basis function (30 times faster on the tetrahedron).
- Variable projection inside basin hopping: no gain over the full system (triangle 16/52).

## Moment continuation (`code/moment_ladder.py`)

Fixed orbit structure, coordinates and square-root weights carried through rising degree. Test case: triangle, 16 angular rows, 136 nodes.

| Schedule | Degree 24 | Degree 26 | Degree 27 |
|---|---|---|---|
| `--reciprocal` (default ladder, weights 1/(p−k)) | solved | PI, 3.67e-15 | 0.0702 |
| `--weighted` (weights 2^-(p−k)) | solved | | |
| `--direct` | | 8.91e-15, but nodes outside; 6.11e-10 after repair | 0.0918 |
| `--frequency-ascending` | | 0.002653, weights not positive | 0.12010 |
| `--frequency` (descending, linear weights) | | PI, larger minimum angle than reciprocal | |

- Keep all target degrees in the system even at k = 2, use even warm stages 2, 4, 6, ... and finish with the target once. An unweighted ladder stalled at degree 24 (0.0671). A solved intermediate stage is not a target hit.
- Triangle, 708 nodes: degree 34 is reached with and without continuation, so the gain cannot be attributed to continuation; the damped solver matters. Continuation gave the larger margin (5.55e-4 against 1.44e-7).
- Use the weight barrier first; `--weight-teleport fallback` retries only after all solvers miss the target. Keep the angular barrier in both passes. Randomise only the fixed centre weight: randomising every relocated weight lost five hits and added one.
- `--both` compares both frequency orders. `--trio` runs unrotated grids with angular projection (1/16 spacing, barrier below 1/8 spacing): try every target from d − 2 to d + 1 around the inverse atlas Z count d, even after a miss.
- Odd cube p: count cell centres as rows and run both nonempty phases with full axis permutations. The cube sweep p = 2 to 50 gave nothing below the fully symmetric family; change the orbit selection before repeating it.
- Large tetrahedra: measure the basis construction separately from the solve.

## L2 minimisation and proofs

- `tools/minimize_l2.py` works on orbit parameters and invariant moments. The minimum often has a node on the boundary (distance 1e-12); then the rule is kept unless `--allow-closer` is given.
- Large systems: before the symmetry reduction (2026-12-12) it did not finish on cube S6 from about degree 43 and tetrahedron A4 from about degree 36. Since then tetrahedron 49 to 53 took 16 to 25 minutes for at most 0.4 %; cube 73 (3537 unknowns) ran out of 15 GB. It overflowed on triangle 77/1030 and 146/3636. Overlapping minimisers were killed for lack of memory, so run them one at a time. `code/minimize_cube_orbits.py` handled cube degrees 69 to 75 in orbit variables.
- Krawczyk failures: nodes close to an edge or very small weights. Remedies in this order: the current verifier; the double-word pass (`SIMPLEX_DW_PAIRS`, raised to 1e8 for tetrahedron 65/12711); a few null-space steps inward (`code/pull_triangle_inward.py`, `code/pull_cube_inward.py`); on the cube, lifting the smallest weight (`--lift-steps`).

### Degrees 1–11 on the prism and round domains

- On the prism, reduce a symmetric triangle times Legendre product by
  deleting whole D3h orbits. Also try moving them to medians, the axis
  and the midplane. Pure deletion left 142 and 168 nodes for degrees 10
  and 11. With specialization, code/prism_full_reduce.py reached 92
  and 122. The full sequence is 1, 5, 8, 11, 16, 31, 40, 54, 66, 92, 122.
- On the sphere, specialize the octahedral orbit types and search by
  increasing total size. Degrees 1, 3, 5, 7, 9, 11 used 6, 6, 14, 26, 38,
  50 nodes. On the ball, testing removals from the corresponding SYM
  rules with code/low_degree_orbits.py gave no further reduction.
- For tetrahedron degree 9 with theoretical weights, direct random starts
  at 74–94 points failed. Refit in sphere angles from degree 10, dropping
  low-density points one at a time. This reduced 96 to 73 before the next
  deletions failed. The degree-10 cube solved from a random start at 98.
- Ball degree 8 with free weights failed from direct starts at 42–50
  points. Descending from 51 reached 49. Equal weights at degree 10
  reduced to 124, with no convergence at 123 in the tried starts.

### Family gap search

For tetrahedron degree 3, seed 42, the negative-weight solver fitted
five nodes with one negative weight. A four-node refit failed. The five
nodes passed strict NI verification. Short NO attempts at tetrahedron
degrees 3 and 6 did not beat the positive comparison counts. A triangle
degree-6 PO test reached the moment matrix bound of ten nodes.

## Literature counts and continuation

- Distinguish a known dimension/point lower bound from a heuristic estimate. A small moment residual, timeout, rank-deficient Jacobian, and failed interval enclosure are distinct outcomes. Record the actual target and residual. Use a proved equal/higher-degree rule as a compact start or count cap; don't relabel it as an independently found record. Search limits must bound real workspace and approximate point-count growth, not just memory allocations; avoid a large tensor or dense fallback that cannot reasonably reach the target.
- Orbit exchanges can increase degrees of freedom without increasing point count: in S3, splitting a 6-orbit into two 3-orbits adds a free variable at fixed N; in S4, 24→12+4+4 reduces N by4 while increasing free variables by3. Combine exchanges with centroid swaps and fixed-mass continuation. Refit and apply full exactness, quality and symmetry checks, especially when dropping symmetry for Best PI.
- 4D high-degree warm route (`code/four_d_warm_search.py`): B4 orthogonal Legendre products and homogeneous S5 Bernstein moments, analytic Jacobians, whole-orbit continuation and RAM-checked workspace. From proven tesseract degree17/1384, seed42, cap2218 reached degree19 2193→2185→2177 (full residual 4.22e-15); another 2169 trial stalled at 6.23e-7 after 25s. Pentatope degree17 from 16/956, cap1500, reached 81.6% continuation at 1496 nodes but no accepted rule in 45s (best invariant residual 0.0214); do not report an intermediate hit.
- **4D, 2026-12-30**: hop_4d.py (delete one node, relocate 1-3) lowered PI on tesseract 8/9 and pentatope 6-10. Pentatope TW degrees 12-14 solve numerically but the interval proof finds a singular Jacobian (condition 8e13 to 1e16), also with extra nodes and after breaking symmetry.

### Embedded pair search

`code/embedded_search.py` fits the full upper and lower orthogonal moment systems jointly with a mapped interior node chart and positive weights. The first S of H high nodes are shared; E low-only nodes can supplement the lower rule, with K=S+E<H. The combined cost H+E is minimized. Each coordinate-chart direction perturbs all node columns together to obtain the pointwise Jacobian blocks; a pair is checked independently at both degrees and the lower rule must fail the next degree. Try removing high-only, low-only or shared nodes, or merge a low-only node into a high-only point first; then reduce the lower support at unchanged union count. Existing fixed-coordinate subsets are read-only incumbents; CI must prove shared-node existence, not just two unrelated exact rules.

### Fully symmetric interpolation

A complete interpolatory rule has exactly `dim(P_q)` unisolvent nodes. On a centrally symmetric domain, evaluation intertwines inversion on polynomials with the node permutation. The latter has trace 0 or 1 (only the origin could be fixed), whereas the complete polynomial trace is the alternating sum of homogeneous dimensions, of magnitude at least 2 for positive degree in dimension at least 2. On spheres and the torus the even defining polynomial subtracts the corresponding lower-degree trace; the resulting trace is still negative or greater than one. Thus `sym/interpolation` excludes those domains. Prism and pyramid degree 1 are also excluded by the orbit-size constraints of their reflection groups. Simplex barycentric lattice orbit templates can give full-rank positive rules on triangle, tetrahedron and pentatope; cone degree 1 and prism degree 2 have analytic starts. Higher grades on cone, prism and pyramid need specialized solvers. This is a structural exclusion, not a heuristic point-count cap.

Symmetric embedded rules require independently full symmetry of each weighted subrule (including lower-only nodes); fixed-node positive lower orbit masses can be solved by LP and whole-orbit deletion, then checked against the complete moment equations. This is distinct from a joint movable-node solver and can miss smaller or partial pairs.

- Quality-independent deletion: `quality_reduce_asym.py` removes one node from an already checked rule; `quality_reduce_sym.py` removes a full orbit while retaining affine stabilizer coordinates. Neither fit constrains real masses or coordinates to a desired class. Geodesic acceleration reuses the LM factorization. On spheres and torus, include the full ambient polynomial span (not only the surface quotient), with an independent nonsingular basis/reference measure and true surface moments. Classify PI/PO/NI/NO only after convergence via the stock tests. The moment-matrix rank is the only pre-deletion count bound; workspace limits derive from available RAM.

- Degree-one ambient exterior cubature on S²/S³ admits the exact singleton at the origin with weight 4π/2π² respectively. Certify the unprojected constant and linear moments and the enclosed physical-area witness in `sphere_singleton_proof.py`; spherical charts apply to surface nodes only. The degree-two and higher proof routes are unchanged.

- 4D fixed-weight simplex initialization: use the analytic homogeneous Jacobi norm product rather than a (p+1)^4 Gauss grid of all Dubiner values. Sample the group-averaged basis in proportion to its exact nonconstant invariant rank (Burnside monomial traces), verify full rank, and account for live RAM before the compact SVD and derivative workspace. Pentatope C5 p17/p20 rank 1196/2125; basis initialization measured 12.3/62.5s, peak RSS 0.60/1.19 GiB, invariant discrepancy <=1.51e-13; old p17 single full-grid matrix alone was 5.03 GB, with multiple copies. Two interrupted #4283 searches had no numerical outcome; retry only after this initialization repair.
