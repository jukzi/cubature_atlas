# Hyperball

- `code/round4_fit.py` with whitened monomials and an analytic Jacobian reached degree 6 at 44 NO, 46 NI and 47 PI nodes, degree 8 at 105 NI nodes and degree 9 at 124 PI nodes. For the last two, use a soft wall at squared radius 0.999.
- Antipodal starts at degree 7 and 48–54 points stalled above 0.01 with 120 evaluations (seeds 13 and 14). Degree 4 at 15 points converged to a rank-deficient boundary formula.

- Bajnok (2007), Cor. 9(3), [paper](https://arxiv.org/pdf/2406.04023): the 48-node two-shell design has two 24-node angular sets, with equal layer sixth-moment masses. A uniform 4-ball requires squared radii t=3/5±sqrt(6)/10 and normalized radial Gaussian weights 1/2∓sqrt(6)/18; their weighted t³ differ by −3sqrt(6)/20. The published layout cannot integrate uniform 4-ball moments through degree seven. Adding a center while preserving the same angular layout makes one radius exterior (inverse squared radius 5/4−sqrt(15)/12<1), so it is not an interior improvement.

- B4 boundary q7/73: 48 dual 24-cell directions, 24 interior directions at squared radius 3/5 and center; exact rational normalized masses. Positive independent S3 trace and stock moments pass, 64/65/72 smaller arrangements fail. q9 with 144 boundary directions and N≤240 across 193 layouts failed best relative moment error .005996. S3 q9/128 came from smaller trace enumeration; 56–120 alternatives failed; exact parameter solves 8t²+24t−9=0.
