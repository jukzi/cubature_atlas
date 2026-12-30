# Shell cubature search notes

- q9/50 (#2944) → q8/43 (seed1080) via free single-node deletion and analytic orthogonal moment refits (`round_domain_warm_reduce.py`); 24 further q8/42 attempts missed (best whitened norm0.02690). q9 central-pair deletion to48 missed all25 attempts (0.15483). q8/43 independently checked residual1.45e-15, strictly interior.

- Equal weights q9/78 (#3109), antipodal fit (`round_equal_search.py`, seed20261230); N60–76 failed over five passes (best N76 whitened norm9.05e-4); stock residual1.45e-15, margin0.000312, strict CI passed via #3109.

- Equal weights q11: antipodal random fits (`round_equal_search.py`, seed20261231), N104–122 and fresh N104/106; best whitened norm0.1645 at N122, best stock residual8.631e-3 at120. Stopped the plateau without a candidate; next try structured radial layers or continuation, not another identical random sweep.

- Bajnok (2007), Cor. 9(2), [paper](https://arxiv.org/pdf/2406.04023): 26-node axis/edge/body layout cannot fit the uniform shell. Write `x,y,z=1/r_k²` for the three layers; their masses times r⁶ are (10,16,9)/35 times 73/192. Fourth moments give x=3z/10+2286/2555 and y=1143/511−3z/4. The remaining second and zeroth radial moments require both 5483541 z²−14017752 z+7806416=0 and 2802089451 z³+69839944902 z²−192267486432 z+104707508704=0, whose rational polynomial gcd is 1. This only rules out this particular orbit layout, not arbitrary 26-node formulas.

- EQW q11 from two independently rotated q9/78 starts: 156→150→144 via balanced thinning and damped Newton in even orthonormal moments (`shell_equal_warm.py`, seed4211). N142/140 failed, best whitened norm .00436/.0201; 138–124 also failed. Candidate stock residual1.58e-15, positive margin .03125. CI proof pending.

- Boundary collocation from two independent full-symmetry trace supports and radial Lobatto warm starts: q11 200→158 (134/146/150/152 failed, best whitened .400); q13 390→288 (264/282 failed .420/.252). Both positive inner/outer trace checks and stock moments pass (1.70e-15, 5.33e-15); CI proof pending. `shell_boundary_warm.py`.
- Equal weights q13 rotated union q11/144 and antipodal thinning: 288→260 with final undamped correction. 258 failed .002849; min interior margin 9.78e-5, stock residual1.21e-15. `shell_equal_margin.py`.
- Shell O_h q15/204 (344→204) and q17/298 (550→298) from Lebedev-size spherical positive product and radial Gaussian quadrature, analytic moment/orbit elimination (seed172515), final relative moment and undamped corrections. Both below estimates232/328; stock residuals1.21e-15/9.69e-16, margins .00447/.000162, min separations .104/.0733, family PASS. q15 further deletion/demotion 186–198 failed; q17 deletion 274/290/292 failed. `shell_sym_warm.py`.
