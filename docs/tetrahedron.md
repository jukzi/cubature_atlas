# Search notes: tetrahedron

Start with [SEARCH_PROMPT.md](SEARCH_PROMPT.md); solver lessons are in [solver.md](solver.md). deg/N means degree/nodes. Counts called "stored" are those of the time of the entry. Rule files: `CA-T3-<degree>-<nodes>-...`. WHZ = Worku–Hicken–Zingg (2024).

Best group: A4 (`chiral`), at low degrees also C3 and S4. Full symmetry needs about Z + 40 % from a shell start.

## What worked

### Nested shell start (`code/tetra_shell_start.py`), degrees 21 to 64

Shells at depth (a + c k) h on S^3_+, h = pi / (n + 2), each an edge net plus rings on its 4 faces, A4 twisted, relaxed by Riesz repulsion, one solve. **Use c = 0.93 (`--spacing 0.93`)**, the spacing measured on atlas rules.

| N | PI results with c = 0.93 |
|---|---|
| Z + 3 % | 21/521, 25/843, 29/1277, 33/1838, 45/4454, 47/5047, 48/5363, 49/5691, 50/6033, 52/6756, 53/7138 |
| Z + 4 % | 44/4216, 46/4790 |
| Z + 4.5 % | 51/6480, 54/7644, 55/8061, 56/8494, 57/8940, 58/9403, 59/9880, 60/10375 |
| Z + 6 % | 61/11040 |
| Z + 10 % | 63/12584, 64/13175 |
| Z + 12 % | 62/12230 |

- 31/1518 came at Z + 1.5 %; at Z almost never a rule. Only PO at Z + 3 % for 44, 46 and 51.
- No rule: 54 and 55 at Z + 3 %, 61 at Z + 4.5 %, 62 at Z + 6 % to Z + 10 %, 63 and 64 at Z + 6 % (2 hours each), 47 at Z + 1.2 %.
- A run converges only when stage V gets small (3e-2 to 6e-2 was sometimes still enough for stage A). 20 to 95 minutes per run at degree 49 and above; see [solver.md](solver.md) for memory.
- The basin is small: 0.2 h noise on the solution still converges, 0.4 h rarely; the start is off by 0.4 h inside a shell. Random positions with the right orbit counts never converge at Z.

### Recursive shells, degrees 9 to 43 (`code/tetra_recursive_shells.py`, removed, in git at 6fe57c173f)

Sweep over `--extra-unk` 0, 4, 8, 12 and `--r0` 0.72, 0.76 with `--dr 0.86`, 1 to 3 minutes per run: 36/2317, 37/2508, 38/2713, 39/2915, 41/3341, 42/3628, 43/3848. Many runs do not converge; prefer results with min_bary > 0 (a node on a face left the proof open at 43/3867).

### Orbit elimination

- `code/tetra_block_elim.py --order linear` ranks orbits by the scaled moment Jacobian null space and usually hits on the first trial. From WHZ rules, S4: 37: 2671 -> 2660, 38: 3296 -> 3288, 39: 3436 -> 3428, 40: 3815 -> 3799. The recursive shells later gave fewer nodes at 37 to 39.
- `code/sym_elim.py` (subgroups of S4 only) needs a start with many spare unknowns, such as WHZ rules: 33: 1913 -> 1910 with C3 (`MI=40 NCAND=8 EXTTOL=1e-5 EXTIT=150`), 30/1368 (C1), 32/1654 (C3). Run it in stages of 2400 s with a sidecar per stage.
- From a higher degree: 36/2317 -> 35/2134 and 34/1991, both above the stored 2123 and 1982.

### Low degrees

- `cubature_generic.py` gave a C3 PO rule 11/89 and reproduces 6/22 PO and 8/42 PO.

## Tried without gain

| Cells | Method | Best residual or result |
|---|---|---|
| 6/22, 7/30, 8/43 minus one | weight continuation; node removal with penalty; PO rules pulled inward (SLSQP, up to 91 rules); relocating the outer nodes; `orbit_structure_search.py` with small groups | no PI; best margins -0.0187 (6), -0.038 (7), -0.0276 (8) |
| 4 to 15 | PO to PI by moving the outer orbits | none (16 to 22 not tried) |
| 17/284, 19/383, 20/441 (Chuluunbaatar et al., below Z) | full symmetry at that N; all orbit structures of Td, T, D2d, C3v, C2v with random starts; Td elimination (`tetra_s4_elim_chain.py`) | none; first Td rules at 305 (17) and 404 (19) |
| 8/43, 10/73, 12/116, 14/172, 16/245, 18/336, 22/578 minus one | `po_elim.py`, 240 s | no node removed |
| 30/1368, 32/1654 | `tetra_shell_start.py` | none |
| 31 to 35, 40 | recursive shells, wide sweep | 1674 (32), 1853 (33), 2001 (34), 2169 (35), 3157 (40), all above the stored rules |
| 33/1801, 34/1982, A4 | `sym_elim.py` from shell rules (6 spare unknowns) | cost 2.4e-5; 5.1e-7 |
| 33 from 1913 and 1910 | `sym_elim.py c3`, large orbits | cost 7.5e-9; 1.1e-5 |
| 34 and 36 | `cubature_generic.py`, chiral | 2e-2 to 3e-2 |
| 36 from 2475, C3; 39 from 3436 | light orbits, about 300 s | no trial finished |
| 38/3280 | A4, random order from 3292 | cost 2.89e-9 |
| 39/3428 | A4 `--order linear` | cost 3.46e-11 (S4 worked) |
| 40/3791 | S4 `--order heavy` from 3815 | cost 3.79e-12 |

- The Chuluunbaatar rules have a tiny basin: the solver returns from coordinate noise 0.01, not from 0.05. Td rules are isolated after elimination, so weight continuation fails at once.
- Random starts over orbit structures: equal to the atlas at 2 to 6, above it at 12 (121 against 116) and 22 (608 against 578), none at 23 to 25.
- Points equally spaced on the 3-sphere (`code/tetra_sphere_energy_start.py`): 25/852 PI (stored 822), 29/1284 only PO, 15, 21 and 34 none. Not better than the shell start.

## Proofs

- 65/12711 to 68/14927 first failed the Krawczyk test because the double-word pass was skipped above `SIMPLEX_DW_PAIRS`; with 1e8 the unchanged rule 65/12711 is proven (38 minutes, 4 cores). Pulling nodes inward hardly helped.

## Literature

- WHZ, 540@21 to 1564@30, have node data (`code/import_burkardt_rules.py`).

## Prescribed weights in collapsed angles

- Degree 9, facet_weight_search.py with theoretical weights, 74 to 92 nodes in steps of three and 140 iterations per count, best orthonormal residual 0.00845 at 80 nodes. Several nodes coalesced.
- Equal weights, degree 21: fixed D2 refits from 3376–4176 nodes stalled at 0.0017; S4 uniform lattices 3276–4960 stalled at 0.00079. Unrestricted Duffy logits at 5984 satisfied moments but coalesced. Ordered barycentric gaps with the S4 invariant Dubiner basis and nearest-orbit removal yielded distinct PI nodes; use `code/tetra_equal_gap_refit.py`.

## Whole-orbit exchanges and degree lowering

- Full S4 q22/616 (WHZ) →613 (4→centroid) →605 (12→4) →601 (24→12+4+4), with analytic Dubiner LM and inward/L2 polish (`code/tetra_orbit_exchange.py`, `code/tetra_orbit_recombine.py`, `code/tetra_orbit_chain.py`). Recombining large orbits can gain free variables while reducing points. Further ranked moves missed.
- q24/740→737 by 4→centroid and analytic bounded trust-region reflective refit plus LM (`code/tetra_orbit_center_trf.py`); higher-degree warm descent from q24/737 to q23/668, then inward/L2 polish. q17/284, q19/383, q20/441 and q21/504 extensive first/second-pass exchange and continuation not improved; don't restart identical streams.

- q22/579 full S4 from q23/648 via demote-first `tetra_orbit_chain_compiled.py` (seed109): 645→623→611→593→585→579; interior polish margin 1.53e-5, monomial residual 9.99e-16, candidate PR #2871. Further 20 orbit trials and 80 recombination fits to 575/577 missed (best recombination cost 4.81e-6).

- Compiled S4 degree lowering (demote-first): q22/579→q21/526 (seed421; incumbent504), q25/821→q24/775 (311;737), q27/1007→q26/923 (327;903), q29/1214→q28/1110 (329;1105). The last 23–24 moves each missed, best costs respectively 1.75e-6, 6.22e-6, 2.09e-6, 8.54e-8 (q28/1104). q26/903 whole-orbit recombination, seed326, 33 fits at 899/901, best cost1.33e-7; no improvement.

- Embedded q4/6 K12/H29 fully shared PI, stock35/44; K11 best .04425, H28 best .003778. q5/7 H39 K18/20 best .02399. Joint lower7.804e-15 dist5.614e-12; upper2.4e-14 dist9.4e-12; stock family PASS. Seed482.

- Embedded q2/4 K6/H11, q3/5 K6/H18 after reductions H21→20→19→18. q4 H10 failed .09823; q5 11 H17 deletions failed best .06520; q4 K5 deletion .0000003549. Both locally joint and upper strict proven.
- Tetra embedded q5/7 K23/H40 (44→40), degree9/55 source, same seeds. H39 five fits best .007349; K22/H40 best .006092. Stock upper1.665e-16 lower1.192e-16 dist1.829e-13, ordinary rigorous <=5.8e-15 dist3.3e-14; margin1.041e-6 minw4.669e-5 sep.04402. `embedded_high_seed.py` and `embedded_cert_prune.py`.

- Embedded q6/8 K35/H62→59, q7/9 K50/H86→83: higher-degree warm coordinates (q10/73 and q11/91), Hungarian support matching and joint-certified single-node deletion. Stock upper residual4.68e-14/4.16e-17, joint distances2.40e-10/9.36e-14. H58 best .007129, K34/H59 .0009074; H82 best2.315e-9, K49/H83 best6.158e-6. Initial H78/K45 q9 failed .00194.

- EQW q4 N13 best .0578/N14 .00929, no valid lower-count fit.

- Embedded q13/15 H209/K145/S3/U351 from U353, seed20262617 symmetric stock starts; upper1.665e-16 lower2.498e-16, defect3.015e-10, sep.00609. Compact H203/K141 one-overlap best9.786e-5.
