# Disk search notes

## Degree 51 with prescribed weights

- Equal weights: an interval EQW degree-25 rule (54 radii after mapping to squared radius) with 52 angles gives 2808 nodes; the 2756-node radial-only refits fail (residual 0.000376). Split the rings into two 26-angle orbits and solve the additional complex angular harmonic; this gave 2678 nodes after true ring deletions. Theoretical weights: start from the symmetric degree-50 interval EQW rule (204 radii, mapped linearly to radius), with 26 angles and fixed weights proportional to radius. Repair close pairs by jitter and refit the unchanged moments; 5304 to 5122 nodes. Further 2652 EQW / 5096 TW attempts stalled at 0.000204 / 0.000308. See `code/disk_ring_fixed_search.py`.
- Exact lower bounds for degree 51: EQW at least **2275** nodes, TW at least **4032**. All earlier TW searches below 4032 were infeasible. See `code/disk_fixed_weight_bounds.py` for the rational arithmetic.

### Derivation of the lower bounds

Normalize the disk measure to mass one and write t = r². Its marginal is uniform on [0,1]. Any degree-51 rule integrates all polynomials in t up to degree 25. Let alpha be the largest zero of the shifted Legendre polynomial L_13(t) = P_13(2t−1). The polynomial (t−alpha)[L_13(t)/(t−alpha)]² has degree 25 and integral zero by orthogonality. If all t_i < alpha, it is strictly negative unless every node lies at another root; the latter contradicts exact integration of the square of the degree-12 quotient. Thus max t_i >= alpha. The exact rational t0 = 9920915/10^7 satisfies L_13(t0) < 0 and L_13(1) > 0, so alpha > t0.

Let K_25(t) be the diagonal reproducing kernel of disk polynomials of total degree at most 25, for the normalized measure. In terms of the real Zernike basis,

K_25(t) = sum over n=0..25 and m=0..n with n−m even of (n+1)(1 if m=0 else 2) t^m [P_((n−m)/2)^(0,m)(2t−1)]².

The square of a reproducing kernel polynomial has degree 50. Evaluating it in the positive quadrature gives p_i K_25(t_i) <= 1 for every normalized node weight p_i. The exact rational program checks that each shifted Jacobi factor has positive Taylor coefficients at t0. Hence K_25 is nondecreasing there, and K_25(t0) > 2274. For equal weights p_i=1/N this implies N >= 2275.

For theoretical disk weights, p_i=r_i/S with S=sum r_i. The outermost node gives S >= sqrt(t0) K_25(t0). Also N/S=sum p_i/r_i. The first 26 terms of the binomial series for t^(-1/2), namely sum j=0..25 of binom(2j,j)(1−t)^j/4^j, are a lower bound for t>0. The polynomial integrates exactly by the t-marginal rule, so N/S >= sum j=0..25 of binom(2j,j)/(4^j(j+1)). Multiplying the bounds gives N > 4031, verified using exact rational squaring. Thus N >= 4032.
- Unrestricted Zernike warm deletion (`code/disk_pi_warm_reduce.py`): proven q19/68 → q18/65; all 65 next q18/64 trials failed, best orthogonal norm 0.00625. Proven q21/84 → q20/79; all 79 next q20/78 trials failed, best 0.03904. Compared with imported applicable PI literature Takaki q21/85 (no same-degree point tables), both are genuine reductions of the previous Atlas upper bounds; numerical checks passed, no minimality claim.

## Prescribed weights and boundary collocation

- `code/fixed_weight_design_search.py` (damped Newton, hemisphere parametrisation, node removal) reaches far fewer nodes than the ring constructions, e.g. degree 51 equal weights 2576. TW collapses nodes near the centre without a uniform-in-radius start and the separation step.
- `code/disk_boundary_collocated_search.py`: D2 orbits plus boundary ring, odd degrees up to 31 found (degree 31: 218 nodes, about 600 s).
