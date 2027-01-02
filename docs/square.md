# Search notes: square

Start with [SEARCH_PROMPT.md](SEARCH_PROMPT.md); solver lessons are in [solver.md](solver.md). deg/N means degree/nodes. Counts called "stored" are those of the time of the entry. Rule files: `CA-C2-<degree>-<nodes>-...`.

## Structure of good rules

In the angle space theta = arccos x the PI rules near Z lie near a checkerboard lattice theta = g k (all k of equal parity) with g = 1.73 h, h = pi / (n + 2); nearest neighbours 2.35 to 2.6 h at 40 to 45 degrees; first shell about 0.66 g from the edge. Only the outer 1 to 2 shells are sharp. The row spacing of the triangle (0.96 h) does not fit here. Best groups: C4 or central symmetry without nodes on the axes.

## What worked

- **Odd degrees, C4 equilibrium start** (`code/square_cheb_c4.py`): a square lattice in Chebyshev angles, rotated by about 49 or 57 degrees, cut to N = 4k (+1), solved directly without randomness. All 14 odd test degrees from 9 to 41 in under 10 s; 47/384 (= Z), 53/489 and 55/525 (below Z). Projecting the lattice onto square shells gave 57/564 (`code/square_shell_record.py`, 28 radial bins). No improvement at 45 and 51 in the tested configurations.
- **Odd degrees 83 to 103, C4**: `cubature_generic.py --dim 2 --degree <p-1> --domain cube --symmetry chiral --start-rounds 1 --weights joint` (the even degree p − 1 is exact to p by central symmetry): 83/1185, 87/1301, 89/1356, 91/1417, 95/1552, 97/1617, 103/1821, 5 to 16 above Z; 30 minutes to 3.5 hours each.
- **N = Z at p = 5 (mod 6), central**: `cubature_generic.py --dim 2 --degree <p> --domain cube --symmetry central --points <Z> --weights varpro` gave 35/216 and 41/294 within a minute. Not tried: 47, 53, 59, ...
- **Node deletion plus soft-mode kicks** (`code/square_soft_mode_search.py`), for even degrees with an unsymmetric rule above Z (46 to 74): delete one node of the PI rule, polish with seeded kicks along the softest singular directions. Run four small-weight nodes in parallel and stop those that stagnate after about 20 attempts.
  - PI: 46/376 = Z, 48/409 = Z, 50/443, 54/518 -> 517 -> 516, 56/556, 58/595, 60/636, 62/678, 68/814. The distance to the boundary shrinks with every deletion and ends the chain.
  - Only PO: 52/481, 58/594, 64/720. `code/square_pull_inward.py` moved the outside node in at 56 but stalled at 52, 58 and 64.
  - No hit: 54/515 (4e-7), 66/765 (6e-7, 90 minutes), 70/861 (1e-6, stopped early).
- **Weight continuation to Z** (`code/square_counting_value.py`): continue the weight of one node to zero and give it to the nearest neighbour; column-scaled LM with curvature correction, pseudo-arclength through folds. 42/316, 38/260 (needs the arclength), 46/376.
- `code/square_weight_continuation.py --tangent-order --bound 1.0` (order: weight over null-space leverage) gave 44/346.
- **Degree 49, C4**: weight continuation and null-space orbit ranking took the Diallo–Worku rule from 433 to 421 nodes.
- **Warm start from literature rules** (`code/square_elim.py refine <deg> <rule.npy> <seed> 600 --free`, Festa–Sommariva): 44: 353 -> 349, 46: 387 -> 381, 48: 417 -> 413, 50: 454 -> 452. Most steps succeed at sigma 0.
- **Start from a higher degree** (same mode): 44/347 from 45/354, 46/380 from 47/386, 42/317 from 44/347.
- **Generic solver, one start, angle lattice** (see `code/README.md`, "Start on the square"): rotation along concentric squares instead of a rigid rotation, shift proportional to the boundary distance; missing orbits on the shell line for C4, on the central line for C2, into the largest gaps without symmetry. The filling is not the bottleneck at degrees 32 to 43.
- **Moment ladder**: 18 × 18 P0 with 324 nodes reached a numerical PI rule at degree 41 (descending frequency, weight barrier).

## Tried without gain

| Cells | Method | Best residual or result |
|---|---|---|
| 35/216, C4 | `square_cheb_c4.py --angle 49`; `cubature_generic.py --symmetry chiral` | 4.3e-4; 8.3e-4 |
| 38/260 | `cubature_generic.py`, unsymmetric 16 starts; mirror | 1.3e-4; none (use the arclength method) |
| 44/345 | `cubature_generic.py`, none and mirror, 24 minutes | none |
| 48/410 and 50/444, minus one | weight continuation, 15 smallest weights | 1.0e-5; 1.3e-5 |
| 51/452, 55/524, 63/684, minus one | antipodal pair merged into the centre, 25 pairs each | 4.9e-5; 2.1e-4; 1.7e-4 |
| 45 from 354, 47 from 386 | `square_elim.py --to-centre`, 900 s | cost 2e-6; 4e-7 |
| 44/346 | direct removal; hybrid from node 86 | 6.4e-4; 9.8e-4 |
| 95 from 1552 | central pair elimination, 3 seeds | none |
| 44/380 | random start, 540 s | cost 1e-7 to 1e-9; use a warm start |
| 28/146 PO, central | `square_elim.py --cs --po 3` | stops at 150 |
| 50 from 452 and 454, 51/456 | `refine`, 100 s each | none |
| 48/410, 52/482, 56/557, 60/637, 62/679, 74/962 | `po_elim.py` with `INSIDE=1 BOXOUT=0`, 240 s | no node removed |
| 8/15 PO to PI | moving the outer orbit inside | none |
| 98, 99, 100, D4 | favorable-pair start | none |

- Refine chains stall at 44/349, 46/381, 48/413, 50/452 from literature rules, and from other degrees at 40/290 (from 41/295), 44/352 (from 46/380), 46/383 and 48/416. Pinkse rules as start gave nothing for 38, 48, 49 and 50 (three seeds each).
- Moving the neighbour to the weighted mean when a node is removed: no further node at 40 and 44.
- Straight boundary-parallel shells in Chebyshev coordinates: large start residual (about 3) from edge resonance; solved only 21 and 31. The rotated lattice is better.
- Boundary warp of the angle lattice, finer lattice instead of filled gaps, smooth fit of a rotated lattice to atlas rules: no gain (the atlas rules have lattice defects).
- Not tried: 67/772 and cells with a gap of 2 or more by repeated continuation; a second deletion at 50.

## Literature

- Xiao–Gimbutas (2010), counts of the paper without node data: 18@9, 27@11, 35@13, 45@15, 71@19. The published code gives fewer nodes (17, 24, 33, 44, 68; current tables 17, 24, 33, 43, 67), stored in the family `xiao_gimbutas_2010`.
- Festa–Sommariva 52@16, 78@20, 93@22, 132@27, 153@29 and Omelyan–Solovyan 44@15, 56@17, 68@19, 81@21 have node data. The degree-23 rule of Omelyan–Solovyan has a negative weight; in their Table 5 the printed weight of (0, 0) is that of the central node.
- Never use a search result of the atlas as a literature rule. Importer: `code/import_burkardt_rules.py`.

### Degree 95, repeated nodes

Combine four coincident pairs in CA-C2-95-1896-PI-MSYM with
`code/merge_duplicate_nodes.py` before ranking orbits. Six elimination
steps with all moves, eight tries and two homotopy steps reached 1736
distinct nodes from 1892 in about 122 seconds. Strict verification passed.

## Recent D4 record reductions

- Full symmetry: stock center swap q43/336→333, axis demotion q49/433→429, center swap q61/660→657. q75/1001 has a nearly axis-coincident 8-orbit; `code/square_snap_near_axis.py` coalesces four pairs (997), then stock orbit elimination yields988. Further elimination stalled.
- `code/square_merge_close_nodes.py`: mass-weighted coalescence preserves D4 symmetry when close pairs are symmetric. Strictly verified q105/2121→2117, q111/2317→2309, q117/2589→2585, q119/2625→2609, q125/3017→2993, q141/3953→3949. Check same/higher-degree dominance first; q99 and129 merges were dominated.
- q25/117: simultaneous center insertion, orbit demotion and stratum replacement reached invariant norm9.75e-6 but an outer orbit, not exact PI. Unrestricted q12/30 best residual ~1.8e-3; NO15/42 not found.

- Embedded q4–8: K/H 3/7,4/9,7/13,8/16,11/22 fully shared PI and joint strict. Smaller H best residual .06017,.04775,.05454,.0594,.009382; K6/H13 .01894, K7/H16 .06105, K10/H22 .004396. `code/embedded_layout_search.py`.

- Embedded q12/14 K43/H65 fully shared (stock91/144), joint lower3.9544e-16 distance6.072e-11; H64 best3.219e-7,K42 1.157e-7. q13 H54/K33 .0001823; H58/K40 numerically2.652e-13 but invalid pair; q15 H67/K43 .001936.

- Square q13/15 K50/H75 from degree21/81 and degree16/51 warm seed863, 81→75 with K51→50 by cert gate seed867; H76/K51 fail 1.226e−6, H74/K50 .00003647. Stock upper5.551e−17 margin.005279 minw1.909e−7 sep.002481, strict joint lower9.6e−17 dist3.905e−13. All 3 stock family checks and strict ordinary proofs passed upper residual≤5e−15 and witness distances≤4.3e−14. Existing pending #3678 code/embedded_high_seed.py and code/embedded_cert_prune.py; no new solver/check changes. Fully shared PI.

- Embedded q7/9,8/10,9/11,10/12 K/H=12/25,16/33,25/41,29/48. q9 merge tiny near-duplicate then exact central polish (`embedded_merge_light.py`); smaller H24/32/40/47 fits failed .01572/.01135/3.853e−5/3.384e−4, q10 K15 failed .01108. All local strict upper and joint pass.

- TW q20/115 (old117) from q21/128 via unrestricted Legendre moment deletion (`box_full_density_warm.py`, seed1420), 128→123→118→116→115, counting estimate 115; N114 best1.667e-4. Stock residual3.712e-16 density1.226e-15, sep .074112, margin .0006928; CI proof pending.

- Embedded q11/13 K28/H55 (60→55 by alternating high-only pruning and lower support reduction; H54/53 numerical strict-fail, H52 invalid, K24–27 strict-fail), q14/16 K53/H81 (83→81; H80 best1.790e-6, K51/H82 strict but more total evaluations). Both fully shared PI with joint lower residual≤1.745e-16, distance≤3.503e-11; q15 H72/K48 stalled9.17e-8.

- Embedded q15/17 K64/H96 warm high support/cert pruning; H95 8.376e-11, K63 1.510e-5 rejected. Strict lower3.935e-17 distance4.332e-11, upper5.3e-15 dist2.1e-14. Margin4.3746e-5 sep3.2759e-4; stock passed.

- Embedded q16/18: H109/K77 resized coarse PI starts stalled 1.277e-5; correct q24/109 upper, q20/77 lower starts with K72 stalled 4.884e-8 (40 s). Try continued pairs or K77 with correct high-degree source.

- Embedded q16/18 q24/109 upper, q20/77 lower warm match, K77/H109→108, stock6.25e-16, joint6.30e-17 distance7.37e-10. H107/K77 best1.013e-6; H108/K76 best4.771e-7. Existing warm seed/prune scripts.

- Embedded q17/19 K81/H118 from q25/113 upper, q21/81 lower: initial 9s fit1.323e-9, extended 35s per-fit deadline converged1.84e-14, stock5.62e-16 and strict joint lower1.204e-16 distance1.847e-10. H117/K81 best1.757e-6, K80/H118 best7.62e-6. `embedded_high_seed_long.py`.

- TW q9 warm from q10/33, 33→28→26 (old29), `box_full_density_warm.py` seed20262040; N25 failed4.471e-5 seed20262041. Stock residual1.249e-16 density5.285e-16 margin.01829 minw.04944 sep.26766; #3994.

- EQW9 removal36→30 best .0688285; EQW11 56→54 best .00546243 (seeds2509/2511). No valid fit.
