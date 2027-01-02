# Prioritized family search plan

Run from the repository root:

```text
python rules/atlas/plan.py
python rules/atlas/plan.py --max-degree 20 --coverage-only --summary
python rules/atlas/plan.py --max-degree 20 --coverage-only --searchable-only
python rules/atlas/plan.py --max-degree 101 --csv > search_plan.csv
python rules/atlas/plan.py --family equal_weights --domain cone --limit 20
```

The plan reads the current canonical rule directories (including local proposed
files, so work is not repeated) and never starts numerical jobs. Phase 1
covers degrees 1–20: genuinely uncovered filter cells first, then possible
node savings and exact-family copies, each ordered by expected nodes. Phase 2
orders everything by expected nodes irrespective of degree. The horizon is
inclusive and configurable (default 51). Use `--exact-family` to see additional
gaps in the canonical Atlas family even when another family already covers
the filter, and `--improvements` to include material savings in existing exact
degrees. `--coverage-only` excludes all cells covered by a higher or equal
degree. All six families have PI quality in this search plan. Interval and Gaussian-line
numerical searches remain disabled; closed surfaces (sphere, hypersphere,
torus) and whole Gaussian spaces have no boundary facets. Gaussian R²/R³/R⁴
support symmetric, interpolatory, embedded and equal-weight searches; the
separate PI and NI free searches visit both even and odd degrees. No exterior,
boundary-collocated or theoretical-weight Gaussian jobs are scheduled. The symmetry and boundary degree parity rules
omit redundant even degrees only when symmetry makes the next odd moments
automatic. In particular simplex, cone and deliberately interpolatory
families retain even degrees.

The count `estimate` is a start estimate, never a proof criterion or
infeasibility limit. The `cover` count refers to the cumulative Home filter
using the known stored properties and declared interpolation or boundary
classification (facet guarantees, not a fresh expensive facet check).
`existing` and `own_cover` refer only to the exact family, for an exact or
higher degree respectively. An equivalent source needs an independent
family check before copying; `copy/check` verifies the original stored proof
digest and checks symmetry, exact interpolation dimension/metric, or the
fixed weights before proposing a candidate. It never imports or refits
anything. The list also distinguishes lack of a dispatcher route
(`needs solver`) from an ordinary numerical search. A `[web hidden]` suffix
notes a geometry restriction currently configured in the website, not a
mathematical impossibility.

## Estimation

* Interpolation in the Atlas family has exactly dim(P_n) nodes, including
  the polynomial quotient dimension on S², S³ and the quartic torus.
* Symmetry counts orbit degrees of freedom using the models in
  [efficiency_reference.md](efficiency_reference.md); shell uses the ball's
  octahedral model without a centre, axial domains use the finite reflection
  groups and the independent even monomials (including the torus quotient).
  Gaussian spaces use the signed-permutation parity count as the initial
  scale (the origin at degree one and the 2d axes at degree three), then
  calibrate from observed family data.
* Boundary starts account for surface nodes, remaining interior bubble
  moment rank, and the loss of free coordinates on each boundary. In boxes
  the union of Lobatto facet grids counts shared edges/corners only once.
  Estimates for non-box facets are approximate and calibrated from prior
  rules rather than asserted to be lower bounds.
* Equal weights use position degrees of freedom, with the projected Gauss
  endpoint-weight/Bernstein illustration in efficiency_reference.py.
  For cone, z has density 3 z² (Gauss–Jacobi); cylinder has semicircular x/y
  marginals. Shell uses the ball marginal only as an empirical proxy. The
  theoretical-weight model uses the same fixed-weight count but only shares
  equal-weight observations on uniform-density domains.
* Use the median ratio of up to five nearby best exact-degree family counts
  to the corresponding structural estimates (favoring like parity and
  excluding trivial grades when enough other data exist). The separate
  proven moment-rank and quality-specific bounds in family_search.py limit
  the estimate from below, not the admissible search space from above.
  The output labels the method and number of calibration grades; cold
  estimates in domains with no samples necessarily have greater uncertainty.

These forecasts are intended to be rerun as the atlas fills, not stored as
fixed empirical constants or used as certified minima. No rounding estimate,
website data or proof tolerance is changed.
