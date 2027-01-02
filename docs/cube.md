# Search notes: cube

Start with [SEARCH_PROMPT.md](SEARCH_PROMPT.md); solver lessons are in [solver.md](solver.md). deg/N means degree/nodes. Counts called "stored" are those of the time of the entry. Rule files: `CA-C3-<degree>-<nodes>-...`.

## Structure of good rules

In the angle space theta = arccos x the PI rules near Z lie near a body-centred cubic lattice (all k_i of equal parity) with g = 1.82 h, h = pi / (n + 2); 8 nearest neighbours at 3.0 to 3.2 h; first shell about 0.59 g from the face. Best groups: S6 at odd degrees (contains −I, no mirrors), Td at even degrees; full symmetry is almost never best. Odd degrees fit Td badly (degree 25: 831 nodes against 774 with S6).

## What worked

### Odd degrees: S6 (`code/cube_cheb_s6.py`)

A BCC lattice in Chebyshev angles, twisted by 3 to 8 degrees about (1,1,1), trimmed in an L_p norm, solved by geodesic LM.

- **Degrees 25 to 39**: `--coords plain --steps 300 --win 30 --lam0 0.5 --geo-tau 0.05`, scan `--angle` 3, 4, 5, 6, 7, 8, 10, `--r0` 0.2, 0.25, 0.3, `--pnorm` 0 or 12 (42 starts per N, up to 60 s each): 25/773, 29/1179, 31/1427, 33/1708 (all Z − 1), 35/2021 (Z − 3), 37/2375 (Z), 39/2763 (Z − 2). Nothing below these counts (down to Z − 6 at 25 to 33, Z − 4 at 35 to 39). Degree 27 reached only 961 (stored 958).
- **Degrees 43 to 53**: `--angle 6 --r0 0.25 --steps 120 --win 20 --pnorm 12 --lam0 0.5 --geo-tau 0.05 --coords plain --pull-margin 0.0012 --pull-steps 35` and only `--nodes` changed: 43/3670, 45/4187, 47/4750, 49/5374, 51/6026, 53/6741; 47, 51 and 53 lie at Z.
- Centre node: N even for p = 1 (mod 4), N odd for p = 3 (mod 4).
- `--merge-tol` merges near-coincident diagonal pairs; `--lift-steps` raises the smallest weight when the proof fails.
- Low degrees: 17/262, 19/358 in seconds.
- `cubature_generic.py --symmetry chiral --single-start --weights varpro` gave 43/3677 (310 s).

### Even degrees: Td (`code/cube_cheb_td.py`, then elimination)

- Start exact with many spare unknowns, then `code/reproduce_cube_warm_start.py --degree <n> --group Td --moves 60` (80 at degrees 48 to 54). More spare orbits leave the elimination more to remove:

| Result | `--extra-unk` | `--eps` | `--r0` |
|---|---|---|---|
| 46/4544 | 100 | -0.0145 | 0.30 or 0.35 |
| 48/5138 | 100 | -0.0135 | 0.30 |
| 50/5784 | 100 | -0.015 | 0.30 |
| 52/6482 | 100 | -0.0135 | 0.30 |
| 54/7210 | 50 | -0.012 | 0.30 |

  Common: `--pnorm 12 --steps 250 --win 35`. No convergence at 54 with 100, at 56 (50, 60, 100; residual 2e-3 to 1e-2) and 58 (1.4e-2). Degree 44 ends at 4102 (stored 4038).
- **Degree 74**: `--extra-unk 250 --eps -0.0092 --r0 0.35 --pnorm 12 --varpro --steps 200 --win 40`, then `code/pull_cube_inward.py --symmetry demi` (null-space walk, then `--mode move --target-margin 1e-5`): PI 74/19357. With 116, 120 or 200 extra unknowns the walk stalls outside; 300 works with more nodes. Not tried: 220 to 240; degrees 70, 72, 76, 78 with more extra unknowns.
- **Odd degree from the next even one**: the degree-74 start with `--extra-unk 116 --save-ckpt`, then `--degree 73 --resume td74.npz --write-po` and `pull_cube_inward.py` gives PI 73/18661. `--prune-below-z` gives 17953 nodes, but only PO.

### Other

- **Degrees 69, 71, 73, 75**: `cubature_generic.py --dim 3 --domain cube --symmetry demi --single-start --weights varpro --max-extra-points` 683, 719, 761, 797: 16848, 18252, 19734, 21294 nodes; up to an hour each, 13.61 GiB for four runs. Minimise with `code/minimize_cube_orbits.py`.
- **Refine in a subgroup**: `cubature_search.py --group T --refine 3300` from a Td rule removes half-orbits: 28: 1133 -> 1132 in 90 s, where Td found nothing in 60 minutes.
- **Without symmetry**: `BOXOUT=0 python code/po_elim.py cube 16 <seconds> 41`: 244 -> 243 in 2012 s (two other seeds nothing).
- **Raising a literature rule** (`code/reproduce_cube_extension.py`: Oh rule of degree d, orbits added to degree d + 2, elimination to d + 1) works at 45 -> 47 -> 46 because the raised rule is only 5 % above Z.
- **PO**: `cubature_generic.py --symmetry central --single-start --weights varpro` gave 33/1709 and 35/2024.

## Tried without gain

| Cells | Method | Best residual or result |
|---|---|---|
| 6/21 | `po_elim.py` with `BOXOUT=0` from 22, 43 minutes | none |
| 6/21, 14/168 | PO to PI by moving the outer orbits | none |
| 16 | Td, Oh refine; T fresh then refine | 252, 282; 245 (stored 243) |
| 16/243 | `cubature_generic.py`, demi or central | PO only or none |
| 17, S6 and 18, Td | random starts with the orbit structure of the atlas rule, 300 seeds | none |
| 28 | `po_elim.py` without symmetry from 1133 | no round finished |
| 36 from 35/2102 | extension via degree 37 | 3806 nodes at 37, far too many |
| 37/2376, central | `--single-start`, varpro | numerical PI, Krawczyk test fails |
| 39/2766, central | same, 3600 s | no result |
| 43 from 44/4038 | Td warm start | stalls at 3794 |
| 43/3669, 45/4186 | S6 settings above | 1.9e-3; 7.2e-8 |
| 49/5364 | S6 settings above | 1.6e-5 |
| 49/5372 | generic S6, then null-space walk | PO; margin stops at -3.6e-3 |
| 51 from 49/5739 | adding 16, 26 or 32 generic Oh orbits (38 worked) | 4.85e-2; 3.31e-2; 5.18e-4 |
| 55/7511, 55/7517, 57/8338 | S6 settings above | 6.7e-7; 3.0e-5; 3.5e-4 |
| 73 | Td directly; S6 at 17224 | 2.0e-3; 2.4e-2 |
| 74 | Td with extra 44 or 46 | 6e-3 |

- More S6 failures at single N (one run each): 43/3671 to 3673, 47/4745, 4747, 4749, 4752, 4754, 49/5363, 5370, 5372, 5373, 51/6016, 6020, 6023, 6025, 53/6731, 6735, 6738, 6740, 6750, 6755, 6760.
- S6 start variants that fail: dropping the diagonal 2-orbits (empty tunnel); simple or face-centred cubic lattices; twists of 20 to 56 degrees; degree continuation n − 6 -> n on a fixed grid; step scaling to the boundary in sin(s) coordinates; `--pnorm 8` (12 is right).
- Random starts over orbit structures (`code/orbit_structure_search.py`): equal to the atlas only at 3 and 5, else 1 to 87 nodes more; nothing for 18, 22, 24, 26, 29, 30. The two-sided equidistance bound excludes every symmetric best atlas rule; use `--window upper`.
- `cubature_search.py --refine` silently skips start rules that are not invariant under the chosen group: check the `start m=` line.
- Expected to fail, not tried: 45 from 46 and 49 from 50 by Td warm start.

## Literature

- Xiao–Gimbutas (2010): 74@10 has no node data (the published code has 73 nodes).
- Pinkse (2026): 82@11, 128@13, 188@15, 266@17, 612@23, 964@27 have node data; even degrees are covered by the next odd degree.
- One cube weight pair was wrong in print and was recomputed by least squares: always run the moment check.

## Full Oh literature warm reductions

- DW q37/2506→2490→2466→2459 with `code/reproduce_cube_warm_start.py --degree 37 --group Oh --moves 15 --seed 41`; strict PI proof passed. Same stock warm reductions at q13/15/17/19/21/23/27/31/33/39 did not reduce the literature count. Replacing large single orbits by multiple smaller strata at q15/17/21/23 also missed; change starts/layouts rather than repeating.

## Oh orbits with free weights (`code/cube_oh_freeweights.py`)

- Angle-lattice cold start (like the square D4 solver) needs about 1.3 times the equations as unknowns: degree 25 solves with 1095 nodes (the atlas MSYM rule has 815), 1.1 to 1.25 stall at 3e-2 to 6e-2.
- Orbit elimination from the MSYM rule q97/51389 removes only 8 to 40 nodes in 20 minutes on two cores (51389→51349); q25/815 has no removable orbit among the 6 lightest. Not worth continuing without a structured start.
- Oh angle-lattice starts (`code/cube_oh_freeweights.py --lat bcc|fcc --m M --edge 0.5 --excess X`, orbits with the smallest prod sin t removed, free weights): the smallest solved node counts are 21/599 (atlas MSYM 495), 25/877 (815), 29/1281 (1243), 35/2159 (2093), all 3 to 20 % above the atlas rules; below excess 1.0 to 1.1 the residual stalls at 1e-3 to 5e-2. Even M gives a simple cubic lattice after folding (BCC/FCC differ only for odd M); FCC is worse than BCC (29/1320 unsolved, 25/1099 for M=13).

- Embedded q3/5: K6/H15 fully shared PI, strict joint distance2.049e-15. H14 K6/K8 min .08414; H15 K5 min .2042. `code/embedded_layout_search.py` seed116.

- Embedded q4/6 K10/H29 fully shared PI (K rank minimum) from H31→30→29 by high-only warm deletion, stock 35/44. H28 missed (see cube6-red.log), q6/8 H54 K28/31 best .01015. Joint lower residual9.368e-14, dist3.661e-11; upper1.2e-13, dist2e-9; stock family PASS. Seed482.

- Embedded q5/7: analytic central Legendre Jacobian gave K16/H34, reduced to K14/H34; smaller H33/K16 .04749 and H32/K18 .01174 failed. Strict upper ≤1e−14, joint lower1.052e−14, distance2.769e−12. `embedded_cube_central.py`.

- Fixed-density antipodal warm reduction (`code/box_density_warm.py`): q16/356→q15/248 (old q15/344), q18/540→q17/350 (old381), q20/720→q19/476 (old566). Exactly 371, 524 and 714 independent nonconstant even-total-degree Legendre moments; all three node counts attain the corresponding coordinate counting estimates. Smaller N246/348/474 failed (best orthogonal max 3.758e-5/7.006e-6/2.584e-5). Stock moments ≤1.472e-15, density deviation ≤1.110e-15, min separation ≥.07223; no local proof claim.

- Fixed-density antipodal lower-degree chain (`code/box_density_warm.py`, seeds 1313,1311,1309,1307,1305,1303): q15/248 → q13/168 → q11/108 → q9/64 → q7/34 → q5/16 → q3/6. Previous counts 217/126/76/41/19/8; further N166/106/62/32/14/4 failed (orthogonal max best 1.339e-4/5.002e-4/7.458e-5/4.592e-4/2.045e-2/.4167). All six pass stock family checks (residual≤2.013e-15, density≤5.439e-16, separation≥.1811); interval proofs left to CI.
- Equal-weight q11 center fade from proven 215 to214: reduce the center's relative mass from 1 to 0 in ten increments and refit the remaining antipodal pairs (max orthogonal residual9.74e-15, stock1.11e-16, separation .031365). Direct pair deletion N213 failed; from the improved even rule N212 failed3.095e-4; independent q13 descent to q11/219 with N215 best2.97e-4. Center fades q5/17→16 and q9/103→102 missed (first step .001023/7.079e-5), q13/403→402 reached .8 then stalled .7 at1.938e-5. `code/box_equal_warm_degree.py`.

- Cube embedded q6/8 K32/H56 (65→56), degree10/71 upper, degree8/42 lower, seed753 and prune752. H55 best .001217; smaller direct q9 source H59/K23 best .001622. Stock upper2.22e-16 lower1.28e-16 joint distance7.753e-14, ordinary rigorous <=5.6e-15 dist4.4e-14; margin9.42e-6 minw.001814 sep.1700. `embedded_high_seed.py` and `embedded_cert_prune.py`.

- Embedded q7/9 K34/H68 using inversion-symmetric matching of q11/81 upper and q7/26 lower warm rules; stock5.55e-17, joint4.81e-17 distance3.99e-14. H66/K36 best3.16e-4, H64/K40 best1.91e-3; asymmetric H68/K35 best7.03e-4. `embedded_cube_central.py`.

- Fixed-density unrestricted q12: release q13/217 into all Legendre parities, single-node warm deletion 217→197→177→157→152; stock residual3.123e-16, density deviation0, margin .0010417, separation .23212. Actual lower N151 best1.405e-4 and N150 best5.757e-4, neither exact. `code/cube_theoretical_release.py`.
- q14 warm release of q15/344→320→296→272→248→242→236→230→227, stock residual6.939e-17, density2.398e-16, margin.00044477, separation.14535; N224 best6.56e-4, N226 failed. Same unrestricted solver, no artificial parameter-count cutoff.
- Embedded q8/10 H91/K51 from q12/114 and q10/71 warm rules failed best .03183; no candidate.

- Fixed-density unrestricted even-degree descent (`box_full_density_warm.py`): q4/14→12 from q5/16 (seed1604; N11 best6.59e-3); q10/98→96 from q11/108 (seed1610; N95 best1.83e-4, N94 2.80e-4). Stock moment residuals ≤2.22e-16, density deviations≤6.45e-16; minsep .817/.217. q6 from q7/34 N27 failed best .00131; q12 from q13/168 N151 .0001779 and N152 .00009128, q14 from q15/248 N226 4.4458e-5; no gains. CI proof pending (#3975).

- EQW9 103→99 seed2529 best .00640458; no valid fit.

- Embedded q15/17 K199/H425 all shared. Joint O_h union of q17/282 and q15/199, orbit elimination H481→433, inversion release + pair deletion 433→425 (`embedded_cube_oh_union.py`, `embedded_cube_central_release.py`); H423 missed1.03e-4. Stock upper1.865e-14, lower2.498e-16, q16 defect1.641e-5, separation.0478. Strict joint-central Krawczyk 897 equations, distance7.118e-12. q14/16 needs noncentral symmetry.

- Full B3 equal weights via variable signed-permutation strata, including axes, edge planes, repeated-coordinate and generic triples, normalized invariant Legendre moments and analytic Jacobian (code/cube_equal_orbit_layout.py). q5/20, q7/62, q9/116 and q11/238; all numerical/family checks passed with residual ≤2.22e-16. Smaller bounded layouts missed; q9 N113 reached .0024754 and q7 N60 .0045247. Numba-assisted layout scheduling and final Newton polish retain positive interior geometry. No minimality claim.

- Symmetric theoretical weights, zero-coordinate strata (`code/cube_theoretical_orbit_layout.py`): q5/20 (two axis orbits and one body-diagonal orbit), q9/90 (mixed axes, diagonals and 24-node strata), invariant residuals 4.47e-16/1.21e-15, stock numerical/family checks passed. Lower q5 layouts N18/19 missed .200/.222; q9 N88/89 missed .00235/.00355. q11/160→159 (seed32121), invariant residual1.06e-16, separation .19746, margin .01577. q13/250→249→248 (seed32123), invariant residual4.96e-16, separation .12135, margin .01704; N247 missed .000519. Legacy angle-lattice solver omitted the zero-coordinate strata.

- Full B3 TW p15/443: mixed zero-coordinate strata, seed42115, p15 cap448; stock residual4.44e-16, density2.24e-16, min margin.00556, min separation.1063. N442 missed invariant4.975e-5. Legacy angle lattice p15/448 had zero weights (NI); mixed orbit solver preserves strict interior PI.
