# Search notes: square pyramid

Start with [SEARCH_PROMPT.md](../SEARCH_PROMPT.md). deg/N means degree/nodes. Rule files: `CA-P3-<degree>-<nodes>-...`.

## Targets

From degree 11 on the fully symmetric rules of Diallo and Worku (family `diallo_worku_2026`) have the fewest nodes: 11/92, 13/142, 14/175, 15/203 (one below Z), 20/464, 30/1417. They are 15 to 34 % below the atlas's own rules, so use them as parents for node deletion. Degree 12 (120 nodes) is published but not stored: four nodes lie 5.9e-16 from the boundary.

## What worked

- **Degrees 1 to 5.** `python code/pyramid_pi.py --quadratic --out results`: four equal weights on two perpendicular diagonals at z = 1/4 ± sqrt(3/80) (2/4). At degrees 1, 2 and 4 the counts 1, 4 and 10 reach the rank bound dim P_floor(n/2).
- `python code/pyramid_symmetric.py --out results` solves the independent moments x^(2i) y^(2j) z^k, i >= j. With c = centre-line node, a = axis cross, d = diagonal square the layouts c, cd, ccd, ccad, cccaad give 1, 5, 6, 10, 15 nodes. At degree 5 fix the lower axis cross at z = 0.007 (14 unknowns for 14 equations).
- **Degrees 6 to 10, C4v** (`code/pyramid_orbits.py`; orbit counts in the order centre, axis, diagonal, general): layouts 3230, 3331, 3451, 3552, 5664 gave 23, 35, 47, 59, 85 nodes (seeds 0, 3, 4, 29, 26).
- **Node deletion from a parent rule, then refinement without symmetry** (script since removed because of its GPL license): 6/23, 8/44 (from 47), 9/58 (from 59), 10/79 (from 85 via 80), 13/168 (from 180).
- With the vector hinge (separate weight and coordinate violation residuals) also 7/31 and 9/56 (from a new 9/57 parent): better Gauss–Newton curvature than one scalar boundary norm.
- A 22-node degree-6 PI rule was reported from a symmetric rule by keeping one mirror and dropping one node, but the atlas stores only 6/23 (state of this split): reproduce it first.

## Tried without gain

These are misses of sampled starts, not nonexistence results. Try other ranks, seeds or continuation instead of the same starts.

| Cells | Method | Best residual |
|---|---|---|
| 5/14 | `pyramid_pi.py --search 5 14 --starts 150` (seeds 0–149) | 1.305e-4 |
| 3/5 | `pyramid_pi.py --search 3 5 --starts 20` (seeds 0–19) | 1.74e-2 |
| 7/31, C4v layouts 3340 and 3430 | `pyramid_orbits.py`, seeds 0–44, 220 evaluations | above 1e-8 |
| 6/22, 7/30, 8/43, 10/76, 11/109, 12/135, 14/204, 15/236 | node deletion | no PI |
| 7/30, 14/215, 15/247 | node deletion, vector hinge | no PI |
