# Search notes: triangle

Start with [SEARCH_PROMPT.md](SEARCH_PROMPT.md); solver lessons, the comparison of weight and node maps and the moment ladder are in [solver.md](solver.md). deg/N means degree/nodes. Counts called "stored" are those of the time of the entry. Rule files: `CA-T2-<degree>-<nodes>-...`.

## Basics

- Best group: C3 (`chiral`). The C3 system has exactly Z equations, so a C3 rule at N = Z is an isolated point. C3 needs N = 0 or 1 (mod 3); where Z = 2 (mod 3) use an unsymmetric or mirror symmetric rule.
- Angle space s = sqrt(lambda) on the sphere octant, h = pi / (n + 2): the nodes lie in rows parallel to the edges at about (0.75 + 0.96 k) h, sharp in the outer 4 to 10 rows. Node counts of neighbouring rings differ by 6 near the edge and 9 further in.
- Whether a structured start converges depends on small details (orbits per ring must match the solution). Every start constant hits a different, almost random subset of degrees: **run several starts instead of tuning one**.

## Which method for which degree

| Degrees | First choice |
|---|---|
| 1 to 20 | `cubature_generic.py`, automatic N |
| 10 to 50 | shell patterns (`tri_search.py --mode shell`, `shell_c3_bary.py`); `asym_remove_node.py` for Z = 2 (mod 3) |
| 51 to 73 | `cubature_generic.py` C3 ladder from Z upward |
| 50 to 150 | ring, ring-lattice and row-tensor starts at Z, then Z + 2, Z + 3, ... |

## What worked

### Shell patterns, degrees 10 to 50

- `tri_search.py --mode shell --rot 0.5 --degree <n> --nodes <N> --noise 0.05 --seed <s> --max_found 1 --out <file>` draws a random C3 pattern (steps of 1, 2 or 3 points per edge). Seconds to minutes for 10/24, 11/27, 16/52, 20/78, 22/93; 15 to 35 minutes per core for 35/222, 41/301, 42/316, 44/345, 48/411. Several cores with different seeds beat one long run.
- From degree 46 on add `--near "<p1>;<p2>" --near_prob 0.5 --starts_per_pattern 6` (patterns of neighbouring degrees, outer ring about degree / 2): 46/376 and 50/442, where 100 starts per pattern found nothing. Quote the argument in `reproduce`.
- `shell_c3_bary.py --target <N> --turn 2,all --offsets 0,-1,1 --pull-inside` with `--part`/`--parts`: Z + 2 or Z + 3 at degrees 41 to 50 in 30 to 90 minutes; 33/199 with C3.
- Mirror rules (N = 2 mod 3): `tri_search.py --mode mirror` finds 6/11, 12/32, 14/41; `--mode mirrorshell` finds the last two faster.

### Unsymmetric, Z = 2 (mod 3)

- `code/asym_remove_node.py`: remove one node of a stored rule, share its weight among the three nearest, add noise, solve. 40/287 (= Z), 41/302, 42/317, 44/347 and in a chain 48/409 (= Z). Drop dummy nodes with `--drop-below`; finish with `--refine --pull-inside`.
- `code/shell_asym_search.py` (all shell patterns, no symmetry) gave only the PO rules 8/15 and 10/22.
- 49/425: `triangle_ring_start.py --symmetry none --fitted --extra 0`.

### C3 ladder, degrees 51 to 73

- `cubature_generic.py --dim 2 --degree <n> --domain simplex --symmetry chiral --start-rounds 1 --max-extra-points 15 --weights varpro`: 0 to 4 nodes above Z, 10 to 110 minutes each, for example 59/610 and 73/925 (both = Z).
- Full symmetry (`--symmetry full --single-start`) gave 85/1290 and 99/1734, but no rules at 82, 83, 84 and 86 to 91.

### Structured starts, degrees 9 to 150 (one deterministic solve each)

| Start | Settings | Results |
|---|---|---|
| Rings, `triangle_ring_start.py` | constants 0.75 + 0.96 k | at Z 17 of 52 degrees from 9 to 60; 51/460, 54/514, 56/552, 58/591, 66/760, 67/783, 74/951, 78/1054, 79/1080, 82/1162, 84/1219, 85/1248, 94/1521 |
| Rings, `--fitted` | degree-dependent constants | at Z 55/532, 62/672, 64/715, 90/1396, 91/1426, 98/1650, 101/1752; also 89/1368, 86/1278 and 96/1587 (Z + 2) |
| Rings outside, lattice inside, `triangle_ring_lattice_start.py` | `--inner-fraction 0.6` | 69/829, 72/901, 76/1002; 103/1822 (Z + 2) |
| | `--inner-fraction 0.8` | 52/477, 60/631, 75/976; 99/1686 (Z + 2) |
| | `--inner-fraction 0.4` | mostly PO: 57/571, 71/876 |
| | `--rows perpendicular` | 63/694 |
| | `--ring-counts six` | 61/651, 77/1027 PO |
| | `--extra 0 --first-row 0.75 --spacing 0.96 --inner-fraction 0.6` | 87/1306 |
| Row tensor, `triangle_row_tensor_start.py` | Z + 1 to Z + 4 | 71/879, 75/979, 79/1083, 81/1137, 83/1191, 85/1251 |
| | `--seam-free` (even degrees) | 82/1164, 88/1338, 90/1398 |
| Lattice plus honeycomb disk, `triangle_honeycomb_start.py` | rings to 0.6, disk 0.3 or rings to 0.8, disk 0.2 | few hits, but 53/495 and 77/1030 |
| Sphere energy, `triangle_sphere_energy_start.py` | N = Z | 12 of 52 degrees; PO 80/1107, 87/1306 |

- At Z all ring and lattice starts together hit 62 of the 71 degrees from 9 to 79. No start has hit 10, 16, 17, 18, 25, 37, 68 or 70 (53 only the honeycomb start).
- Above degree 103 use the fitted rings at Z, Z + 3, Z + 6, Z + 9: 104/1861, 106/1929, 110/2082, 115/2271, 116/2307, 117/2350, 121/2502, 124/2631, 125/2673, 126/2716, 146/3636. No rule up to Z + 9 at 105, 107 to 109, 111 to 114, 118 to 120, 122, 123, 127 to 145 and 147 to 150. Above 140 one attempt takes 1 to 2 hours.
- A run converges within minutes or not at all; at 99 and 103 a limit above 720 s could still help.

### From other rules

- C3 elimination from a higher degree (`code/triangle_orbit_elim.py <rule> --degree p --seconds 1200`): 82/1240, 83/1243, 88/1366, 90/1426, 92/1489. It stalls 30 to 80 nodes above Z, so the structured starts are better.
- PO to PI by moving the outer orbits into the largest gap worked once: 89/1368.
- C3 orbit swapped for the centre (`code/triangle_orbit_swap.py`): only PO 70/853.
- C3 versions of unsymmetric PO rules (`c3_from_rule.py`, removed, in git at a4dac57): PO 14/40, 18/64, 19/70 closer to the triangle; never fewer nodes.

## Tried without gain

### PI at low and medium degree

| Cell | Methods | Best residual |
|---|---|---|
| 6/10 | C3 and unsymmetric shells, node removal | 2.9e-2 |
| 8/15 | same | 9.5e-2 |
| 10/22 | C3 shells; node removal to 23 | 2.4e-2; 2.0e-2 |
| 11/26 | unsymmetric shells | none |
| 12/31 | C3 shells; node removal | 1.2e-2; 3.2e-3 |
| 13/34 | node removal; mirror (`triangle_mirror_drop.py`) | 6.8e-2; 4.7e-2 |
| 14/40 | C3 shells (4200 starts), basin hopping, `shellasym`, mirror | 1.6e-3 |
| 16/51 | same | 7.5e-4 |
| 18/64, symmetric | C3 shells; mirror | 2.97e-4 every time; 1.4e-3 |
| 20/77 | basin hopping, `shellasym`, mirror, node removal | 5.3e-4 |
| 22/92 | same | 2.1e-4 |
| 29/155, mirror | random mirror starts | 3.5e-4 |
| 31/176 | node removal, 330 runs | 6.7e-5 |
| 32/187, C3 | `shell_c3_bary.py`, wide run | 3.6e-4 |
| 38/260 | node removal, `shellasym`, `mirrorshell` | 2.8e-4 |
| 47/392 | node removal, `shellasym` | 2.1e-5 |
| 49/425 | node removal, 61 runs | 5.0e-5 (rings worked) |

The same residual from independent runs (14/40, 16/51, 18/64) suggests that no such rule exists. The Möller lower bound at degree 13 is 31 (`code/triangle_moeller.py`).

**Proven all-degree lower bound:** for total degree $2s+1$, $N\geq {s+2\choose2}+\lfloor(s+1)/2\rfloor$ (Rasputin 1983; Berens–Schmid 1992, [DOI](https://doi.org/10.1007/978-94-011-2646-5_3); Cools–Schmid 2003, Theorem 1, [DOI](https://doi.org/10.1016/S0885-064X(03)00013-X)). It is a necessary bound for any real weights and nodes, not an existence claim.

For an explicit certificate, on $0\le x\le1$, $0\le y\le1-x$ write $t=y/(1-x)$ and choose the monic orthogonal basis $Q_{s,j}=(1-x)^jL_j(t)R_{s-j}^{(2j+1)}(x)$, $0\le j\le s$. Here $L_j$ is the shifted monic Legendre polynomial and $R_m^{(a)}$ is monic Jacobi for weight $(1-x)^a$. By the one-variable recurrence $tL_j=L_{j+1}+b_jL_j+c_jL_{j-1}$, with $c_j=\|L_j\|^2/\|L_{j-1}\|^2$, projections onto orthogonal degree $s+1$ are $xQ_{s,j}\mapsto Q_{s+1,j}$ and $yQ_{s,j}\mapsto Q_{s+1,j+1}-b_jQ_{s+1,j}+c_jQ_{s+1,j-1}$ (omit nonexistent terms). The norm factorizes as $\|Q_{s+1,j}\|^2=\|L_j\|^2 H(s+1-j,2j+1)$, where $H(m,a)=[(2m+a+1){2m+a\choose m}^2]^{-1}$.

The skew top-degree commutator is tridiagonal in this basis up to congruence: its $(j,j+1)$ entry is $\|L_{j+1}\|^2[H(s+1-j,2j+1)-H(s-j,2j+3)]$. Each is nonzero because the denominator factors have common $2s+4$ and distinct successive binomial coefficients with upper index $2s+3$. A skew tridiagonal matrix of size $s+1$ with nonzero adjacent entries has rank $2\lfloor(s+1)/2\rfloor$ by the even leading principal determinant. Evaluation of $P_s$ at the nodes has nondegenerate exact moment Gram matrix, even for signed weights. Compress commuting diagonal coordinate operators to this subspace using its weight-orthogonal projection. Their commutator factors as the difference of two products through the complement of dimension $N-\dim P_s$; hence its rank is at most $2(N-\dim P_s)$. This proves the bound without assuming positive weights or interior nodes. Zero weights may be discarded, only strengthening the conclusion. Even-degree rules retain their stronger moment-rank bound.


### PI at higher degree

- Shells: 48/409 (2.6e-3) needs an unsymmetric rule; C3 shells at 51 to 70 found nothing in twenty sessions of four hours, 68/805 stalled at 8.9e-3 (`shell_c3_search.py`). Use the ladder or the structured starts there.
- Node removal: 56/551 (1.0e-4), 57/572 (1.4e-4), 65/737 (1.6e-5), 67/782 (8.1e-6), 68/807 (1.7e-4), 70/854 (no start finished).
- Elimination toward Z at 51 to 55: worse than the direct C3 solve. D3 rules are singular points of the C3 system. No step within 20 minutes: 76 from 77/1032, 84 from 85/1251, 86 from 87/1308, 94 from 95/1555, 96 from 97/1620, 100 from 101/1755.
- PO to PI by moving orbits: none at 6 to 31, 57/571, 71, 77, 80, 81, 87. 70/853 stays 7.9e-4 outside.
- Orbit swap: 57/571 and 81/1135 stop at 4e-5 to 1e-4; 88/1335, 89/1366, 102/1789 did not finish.
- 86, 96, 99, 103 at N = Z (1276, 1585, 1684, 1821): none of eight structured starts.
- Honeycomb start at 57, 68, 70, 71, 77, 80, 81 and 83 to 104, all C3 counts below the stored rule (74 runs): none; closest 89 at Z + 1 (8.8e-7) and Z (1.4e-6), 103 at Z + 1 (2e-6). Not tried: other disk fractions or `--lattice-coset dual` at 83, 89, 103.
- Structured starts with mirror symmetry at exactly Z: no rule at any of 22 degrees. Without symmetry PI only at 3, 17, 27; nothing from 52 on.
- 53/495 and 80/1107 were not reproduced by the ring or ring-lattice starts.
- Merging nodes on the kite borders, twisting the row tensor, ring counts by error diffusion in steps of 6 and 9, a hexagonal centre in the fitted rings: no gain.

## Proofs

- Rules near Z have nodes close to an edge (lambda about 3e-4), which cannot be pulled inward at N = Z. The double-word pass of `tools/verify_rigorous.py` proves them (15 to 28 minutes at degrees 115 to 126, 77 minutes at 146/3636).
- With spare unknowns, `code/pull_triangle_inward.py --steps 8` made 98/1653 and 99/1689 provable; `code/pull_triangle_inside.py` helped at 99/1734.
- `minimize_l2.py` changes nothing on nearly square C3 systems.

## Proven boundary-node lower bound

For positive fully symmetric boundary-collocated and recursive triangle rules of degree p, set m = floor((p+1)/2). Multiplying by the barycentric bubble xyz gives a degree p−3 cubature with Jacobi weight xyz solely on interior nodes: [Xu (2011), Theorem 2.1](https://doi.org/10.1137/100792263) requires at least m(m−1)/2 interior nodes for odd p, plus floor((m−1)/2) for even p (trivial for p ≤ 2). The same restriction applies with or without corner nodes.
Each edge must integrate degree 2m; an edge with j nodes including k endpoints has degree at most 2j−k−1, by the nonnegative polynomial of degree 2j−k that vanishes at those nodes. Full D3 symmetry implies either no corners or all three. Hence at least 3(m+1) distinct boundary nodes: without corners there are m+1 per edge, or with corners m+2 per edge minus three double-counted corners. So N ≥ (m+2)(m+3)/2 for odd p, plus floor((m−1)/2) for even p. This necessary condition is used by `admissible_lower_bound`; it is not an existence claim or an empirical filter estimate. Xu's degree-five and degree-seven examples have Lobatto edge precision below the Atlas requirement and do not qualify as boundary-collocated.

## Literature

- Xiao–Gimbutas (2010): 110@24 and 118@25 have no node data (the paper lists reflection-symmetric rules; the authors' repository `zgimbutas/triasymq` has only rotationally symmetric ones with 111 and 117 nodes).
- Printed tables of Xiao–Gimbutas and Wandzura–Xiao: `code/import_xiao_wandzura.py`. A 6-orbit weight in one table was doubled: always run the moment check.
- Where a cell has only a literature count, reproduce it from published formulas or find an equal or smaller rule.

## Prescribed weights in collapsed angles

- Degree 4, facet_weight_search.py found TW with 7 nodes and EQW with 8. At degree 6, EQW with 14–18 nodes stalled at residual 0.0037 over three starts per count (140 iterations each).

- Degree 151 warm extension: start from proven q150/N3916, split 150 separated C3 orbits (N4366), joint physical LM then log-barycentric/log-weight polish with `triangle_warm_degree.py`; full invariant norm 3.2e-13, monomial 3.3e-16. N3916 and N4006 time-limited attempts did not converge; a further 3-node deletion was attempted.

## Recent literature reductions and failed starts

- Full S3 q43: WHZ337 →336 by deleting the centroid, distributing its mass over three nearest surviving orbits, then geodesic LM (`code/triangle_s3_restructure.py` or `code/triangle_centroid_reduce.py`). Further 333/334 layouts missed. q45: stock `minimal_sym_elim.py` from higher q46/382 reduced to364 (literature367); q361/363 missed.
- q42/319: near-coincident 3-orbits produced a near-singular fold; smallest residual norm 2.66e-7 while interior. Pseudo-arclength continuation held the other 168 invariant equations to ~1e-14 but did not remove the last residual. q10 PI23 and q11 PI26 lower-count fits did not converge to interior rules.

- Same-degree q151 closest-angle C3 pair mergers (`triangle_warm_degree.py --merge-remove`): 4366→4363→4354→4336→4333 (norm 8.87e-14); aggressive 20-orbit batch to4303 stalled at norm 1.32e-3, and batch to4312 reached 1.10e-5 after 250 s, not exact. Prefer small batches and resume from each converged rule. q250/11599 is full D3 hexagonal-lattice chunked-LM, not a C3 ring result; a separate full-D3 warm route is needed.

- q151 follow-up: two nearest-angle merges from 4333 gave 4327 (norm 8.14e-13, stock PI check passed); single further merge to4324 failed at norm 8.71e-4/100 s. Resuming the independent 4312 checkpoint in log-barycentric/log-weight coordinates improved norm 1.10e-5→1.02e-6/150 s, not exact. Keep the warm checkpoints rather than restart either layout.

- Embedded q4–8: K/H 3/7,6/9,6/14,9/18,11/23 fully shared PI with joint strict proofs. Smaller H best residual .1131,.05408,.05410,.0573,.009396; q7 K8/H18 .0350, q8 K10/H23 .04753. `code/embedded_layout_search.py`.

- Embedded q11/13 K34/H56 fully shared (stock78/120), joint lower7.5e-17 distance4.379e-13; H55 .00107,K33 .0001431. q12/14 H66 K45 fits1.178e-14 but joint proof fails; H65 best8.226e-6. q15 H70/K43 .004802; do not repeat layouts.

- Triangle q12/14 K43/H72, warm degree20/78 and degree15/46 retained upper coordinate assignment + positive NNLS (seed861), joint-certified pruning seed865 H78→72 and K46→43. H71 failed (three numerical fits not jointly certified, two visible best nonzero .0001190/.0003289); stock upper1.457e−16 margin1.2058e−5 minw1.2985e−4 sep.00321; strict lower residual4.56e−17 dist4.197e−13. Triangle q13/15 K51/H81 from degree21/85 + degree16/52 warm (seed862), H85→81 via cert gate seed866 and K52→51; H80 numeric best1.804e−15 but no joint proof. Stock upper5.551e−17, margin.001953 minw.000171 sep.006971, joint lower4.52e−17 dist1.525e−13. Triangle q14/16 H93/K57 from degree22/93 plus degree17/57 warm seed864, numerical moments6.74e−15 but joint not certifiable; H92/K57 numeric8.828e−16, K56/H93 8.001e−16 all joint failed (seed868). No submission q16.

- Embedded upper q9–12 compact high-degree warm starts yielded K/H18/28,23/35,24/42,27/49 via high-only deletions. Smaller H27/34/41/48 fits failed .00008827/.0001329/.0003696/.002097; all four local strict upper and joint pass.

- Theoretical weights q18: release the q19/112 chiral start and delete nodes in collapsed angles, 112→109→106→103→100→97→95. Further 94 yielded best orthogonal residual 2.522e-4; stock monomial residual 6.106e-16, density deviation 0, separation .01835. `facet_tw_warm_degree.py`.

- q19 fixed-density warm run from q20/117: 117→114→111→108→105, versus old112 (seed1319; `facet_tw_warm_degree.py`). N104 failed7.19e-5. Stock residual2.22e-16, exact density, minimum separation .02479. q17 from q18/95 only reached existing85, N84 best2.35e-4; do not resubmit.

- TW q20/115 from q21/129 with batched collapsed-angle deletion (`facet_tw_batch_warm.py`, seed1420), 129→124→119→117→116→115 (old117), smaller114 failed best4.125e-5. Stock residual2.498e-16, density0, separation .024785 margin .000347126; CI proof pending.

- Embedded higher warm starts q14 H68/K45 best2.902e-9, q15 H74/K48 1.615e-12 invalid, q16 H85/K54 .0002683; no certified pair. Try genuinely different starts rather than repeating.

- Embedded q14/16 H99/K63 warm numeric1.568e-15 but no strict joint proof; withheld. Pending high-precision verifier #3674 has separate certified q16–18 data, avoid duplicates.

- Embedded q17/19 H98/K66 and H98/K70 warm source q25/117 and q23/100 respectively failed best .02169/.002108. q18/20 H108/K72 best .01849; try different paired layouts, not identical starts.

- EQW q3 6→5 and TW q3 6→5 (seeds20262031/32); N4 best .20234/.03931. TW q6 16→15→14 from q7/18 (seed20262033), N13 best .001265 (seed20262035). Stock residuals≤6.94e-15, density deviation≤2.19e-16, sep≥.138; #3992. EQW q6 N18 .002211/N16 .0481 no gain.
- Embedded q17/19 H76/K62 12 fits residual≤9.41e-14, but lower next-degree defect is below the exact-degree threshold; withheld. TW8/22 tie, N20/21 missed .00407/.00361.

- Equal-weight warm degree reduction from q9/39 and q11/72 using `facet_tw_batch_warm.py`: q8 36→34 and q10 64→61 (seeds20262308/10), stock ≤1.67e-16; N33 and N60 failed best whitened .00112/.00131. At q12, near-coincident N102 candidates were withheld.

- Embedded q17/19 next-degree defect: constrain normalized marginal Jacobi P18^(1,0) target while preserving original moments; H76/K62 target -1.1 failed .02086, H80/K65 target -.86 reached two numerical fits but near distinct-node collisions (.0006255/.0009783); not submitted (seeds2302/2305).

- Embedded q17/19 defect-constrained warm solve (seed2527, H73/K65) merged U137→125 (13 shared); stock upper2.22e-16, lower2.176e-14, next-degree defect1.1164e-11, separation.002033, strict joint 381eq distance1.09315e-14. U124 failed3.207e-4; q18/20 fails exact lower-degree defect. `embedded_triangle_defect.py`.
- EQW12 reduced to existing102, N101 .000288693; EQW14 N160 had near-collisions, mass fade toward159 stalled3.91455e-5. EQW6 N18 .002211.

- Embedded q18/20 H80/K67/S5/U142, seed2620 with defect-constrained warm coalescence. U146→142; U141 failed best1.731e-4. Stock upper2.22e-16, lower5.55e-17, raw next moment9.73e-13 but orthonormal defect.98834; margin1.208e-7, separation .004285. Search now uses the same orthonormal next-degree recognition as the existing family validator; no rigorous criterion changed.

- Full S3 triangle TW via orbit layouts (3-point mirrors, 6-point generic triples, optional centroid), fixed normalized sqrt(prod barycentrics), QR-whitened invariant moments. q4–11 N=9,12,18,21,27,33,39,45; stock residual <=1.97e-14, density <=5.88e-16; bounded deficitary smaller-layout searches best .000899–.0674. Seeds 34004–34010/34211; code/triangle_theoretical_orbits.py. No global minimality claim.

- Symmetric TW q14/69: CI raw bound initially 1.3e-11; high-precision Newton polish of exact barycentric symmetric moments reduced it to 5.2e-15 without changing orbit type or count. The regular solver now performs this numerical polish before submission; CI still independently proves the exact stored rule.

- Full S3 theoretical weights at p>=16 use the independent invariant projection of orthonormal Dubiner moments, avoiding ill-conditioned monomial whitening; batched orbit-local complex-step derivatives and the same exact-target high-precision polish preserve the residual gate. Parameter-count targets for p16–20 are N=87,96,108,117,129 (not proven lower bounds).
- p16–20 full S3 TW all found at the parameter-count targets (seeds 37116–37120); p16 used the earlier invariant QR, p17–20 the stable Dubiner projection. Stock monomial residual <=4.45e-16 and projected residual <=1.95e-15 after polishing. No local rigorous proof.
