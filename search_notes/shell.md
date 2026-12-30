# Shell cubature search notes

- q9/50 (#2944) → q8/43 (seed1080) via free single-node deletion and analytic orthogonal moment refits (`round_domain_warm_reduce.py`); 24 further q8/42 attempts missed (best whitened norm0.02690). q9 central-pair deletion to48 missed all25 attempts (0.15483). q8/43 independently checked residual1.45e-15, strictly interior.

- Equal weights q9/78 (#3109), antipodal fit (`round_equal_search.py`, seed20261230); N60–76 failed over five passes (best N76 whitened norm9.05e-4); stock residual1.45e-15, margin0.000312, strict CI passed via #3109.

- Equal weights q11: antipodal random fits (`round_equal_search.py`, seed20261231), N104–122 and fresh N104/106; best whitened norm0.1645 at N122, best stock residual8.631e-3 at120. Stopped the plateau without a candidate; next try structured radial layers or continuation, not another identical random sweep.
