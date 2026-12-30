# Search notes: circular cone

- D4 planar orbit search (`round_volume_search.py`): q5/15 (norm 1.68e-13), q7/33 reduced to32 with direct Zernike–Jacobi basis (1.23e-15); q9/58 (1.79e-15). The first monomial-whitened q9 search plateaued at 8.46e-11/70s; direct collapsed-polynomial basis avoids that numerical cancellation. Stock numerical PI and symmetric Krawczyk checks pass for q5/15, q7/32, q9/58. No external node tables used.
