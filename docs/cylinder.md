# Search notes: circular cylinder

- D4 planar signed-permutation orbits with height reflection (`round_volume_search.py`): q5/14 (norm 1.44e-15), q7/30 (2.15e-15); lower layouts were attempted, q7 below30 best norm .321. Stock numerical PI and symmetric Krawczyk checks passed. These are native Atlas searches, not literature transfers.
- q9 lower layouts 35–43 (monomial whitening) best norm .542/90s; direct Zernike/Legendre basis up to56 reached .146/70s. q11 low-count scan found no full-rank layout in 90s; start near the counting estimate rather than exhaust all low counts.
- q15 D4×horizontal-mirror disk44×GL8 product: 352→240 via invariant orbit deletion, then 240→218 with bounded physical polar demotions. Relaxed to D2h with .003 coordinate/angle separation: 218→216→214, stock numerical residual 5.30e-17, margin 1.00e-5, min separation .0060. Further omissions/demotions to 212 best invariant residual 7.397e-5, 210 best .00518; tighter systems not accepted. Earlier 214 with nearly coincident horizontal pair (3.98e-6) discarded.

- EQW q13 rotated/reflected proven177 union 354→324 C3; q12 warm down 324→276→274 symmetry release. Stock1.41e-16 each; minsep .0000682/.0002396, margins .01308/.01647. q13/321 failed .00282, q12/273 C3/free .0050/.0008546. `cylinder_equal_union.py`, `cylinder_equal_newton.py`.
