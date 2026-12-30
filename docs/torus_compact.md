# Torus compact PI improvements (30 December 2026)

Torus R=2, tube radius 1. Starting with Noskov–Fedotova 2003 original formulas (q5/24 and q7/48, source https://www.mathnet.ru/rus/zvmmf960, tracked in the separate literature import), perform warm deletion by merging a weak/nearby point into its nearest neighbor and refitting azimuth, tube angle and positive weights. Whiten independent polynomial moments with their exact normalized Gram matrix. Explore counts below naive equation/unknown parameter count as well; do not treat that count as a proof of nonexistence.

- Degree 5: 24 -> 23 -> 22 -> 21 -> 20 -> 19 -> 18 -> 17 -> **16**. 15 failed: best whitened norm 0.234. The final set has minimum separation 1.07969 and min weight 3.81988.
- Degree 7: 48 -> ... -> 34 -> 33 -> 32 -> 31 -> **30**. 29 failed: best whitened norm 0.144. Final minimum separation 0.85086 and min weight 1.87809.
- The apparent odd-node intermediate counts have very close pairs; no such intermediate is submitted. The even-node final solutions had central symmetry to roundoff, reconstructed by exact sign copying and equal pair weights. No change to source literature tuples.
- Strict local proofs for the final **central-inversion** rules use 21/24 and 43/45 equations/unknowns respectively; independent even-total-degree equations span all even restrictions on the torus, and odd moments are identically zero by central inversion. Local normalized residual bounds 9.20e-17 and 1.63e-16; distance ≤9.83e-15 and 3.65e-13. CI proofs remain required.
- Existing PI literature q5/24 and q7/48 are reduced by 8 and 18 points respectively (33% and 37.5%); previously present signed NI q5/18 and q7/36 are also larger. No claim of global minimality.

Reproduce with `python code/torus_compact_reduce.py --degree 5 --from-rule rules/literature/2d/torus/asym/noskov_fedotova_2003/CA-Q3-05-24-PI-NF03.json --out nodes.json --seed 42 --seconds 60`, and analogously q7.
