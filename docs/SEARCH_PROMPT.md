# Search prompt for AI agents

Guide for agents (and humans) searching for better cubature rules in the Cubature Atlas. Keep domain-specific lessons and failed attempts in `docs/<domain>.md`, and cross-domain solver lessons in [solver.md](solver.md) (efficiency reference derivations are in [efficiency_reference.md](efficiency_reference.md)).

Numbers cited in notes are snapshots from earlier sessions: always fetch `origin/main` and run `python tools/state_table.py` (`--domain`, `--min-degree`, `--csv`) before picking targets or quoting counts.

## Quick start

1. Read [README.md](../README.md), [CONTRIBUTING.md](../CONTRIBUTING.md), [AGENTS.md](../AGENTS.md), [DEVELOPMENT.md](DEVELOPMENT.md), and [code/README.md](../code/README.md).
2. Check available CPU/RAM (`nproc`, `free -g`), fetch `origin/main`, and run `python tools/state_table.py` to pick a target cell.
3. Read `docs/<domain>.md` (especially *Tried without gain*) and [solver.md](solver.md) if using or editing `code/cubature_generic.py`.
4. Calibrate your solver on an easy known cell from random starts before trusting negative results on harder targets.
5. Run budgeted searches, saving every solution to disk (`--out`) with seed and command.
6. Submit rules-only PRs (JSON only; CI runs L2 minimisation and interval proofs) and separate code/docs PRs per [AGENTS.md](../AGENTS.md).

## Target selection and quality order

Prioritize cells with the largest gap `N - Z`, cells where a PO rule beats the best PI rule, missing degrees, or count-only literature cells (`reference_data/literature_counts.json`).

**Counting value `Z`:** `ceil(M / (dim + 1))` (with central-symmetry adjustment where applicable, computed by `tools/state_table.py`); symmetric rules can beat `Z`.

**What "better" means (strict order):**
1. Fewer nodes `N`
2. Smaller sum of squared weights (after `tools/minimize_l2.py` in CI)
3. Higher symmetry (`full`/chiral/mirror over asymmetric)
4. Larger minimum weight and larger distance to the domain boundary

Never weaken checks, push to `main`, modify `"locked": true` rules, or alter literature rules.

## Proven solver techniques (reuse, do not rediscover)

- **Orthonormal bases + analytic Jacobians:** Use Dubiner/PKD on simplices, Legendre products on boxes, and orthogonal harmonic/Zernike/axial bases on round domains — never raw monomials.
- **Custom Levenberg–Marquardt:** Cholesky on free variables with one basis evaluation per step (plus geodesic acceleration where helpful) outperforms generic `scipy.optimize.least_squares`.
- **Positivity and containment by construction:** Parameterize positive weights smoothly (`softplus`, `exp`, `s^2`) and interior nodes via barycentric squares or sigmoids — never `|s|` or unconstrained weights. See [solver.md](solver.md).
- **Embedded pairs:** For upper degree `p>=3`, first inspect the existing positive rule for an exact degree `p-2` proper subset. If the fixed-node fit fails, optimise both moment systems jointly with two independent positive weight vectors on shared coordinates. Partial embedding permits extra lower-only nodes, but the lower rule must have fewer nodes than the upper rule. Minimise union count before lower support; an approximate moment fit alone does not establish exact shared-node existence. See `code/embedded_search.py`.
- **Symmetry reduction:** Solve in the invariant subspace matching the domain and parity. When `N = Z` in the reduced system, solutions are often isolated and require good starts rather than local repairs.
- **Warm and structured starts:** Deterministic angle-coordinate shells/rings/lattices beat random starts at medium and high degrees; starting from a higher-degree or literature rule and eliminating nodes/orbits along small-step Jacobian null-space directions works quickly until spare degrees of freedom run out.
- **Early stopping:** Abort stagnating starts after a few steps and spend the budget on more starts. If residuals plateau at `1e-2`–`1e-3` across many starts and patterns, record the negative result and move on.
- **PO search and inward pull:** Avoid artificial weight floors (e.g. `w >= 1e-5` hides valid `1e-10` solutions), still require `w > 0`, and check for dummy zero-weight nodes. Null-space inward walks (`pull_*_inward.py`) convert PO to PI when spare unknowns exist.
- **Literature imports:** Expand orbits, map coordinates, scale weights, verify moments, and document any source misprints corrected in the PR.

## Implementation and campaign discipline

- **Code style:** Pure Python (single file per program in `code/`, NumPy/SciPy/Numba, English comments, one statement per line). Measure every algorithmic change on a known benchmark case before and after.
- **Provenance:** Always emit a `reproduce` field (`script`, `seed`, `command`) for found rules (chained with `&&` when derived from an existing rule) and never call a floating-point check a proof or certificate.
- **Runtime hygiene:** Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, run long jobs at low priority (`nice -n 15`), bound each run with a timeout (typically ≤ 1 h), and switch parameters after ~30 min without progress.
- **Notes hygiene:** Record new methods, parameters, and failed attempts (domain, degree/N, method, best residual, budget) in 1–3 lines in `docs/<domain>.md` (or `docs/solver.md`), merging or replacing superseded entries rather than appending duplicates. Keep seeds, timings, and log paths in `reproduce`, `.proof`, and PR descriptions.

## Unrestricted quality reduction

The normal `python rules/atlas/search.py` automatically interleaves ascending missing NI/NO cells with its other family searches. The four local NI/NO family wrappers use this method by default; `--solver legacy` selects their previous specialised route. Use `--reduce-quality` to run only the independent unrestricted reduction sweep. Bounded CI domain requests use the same warm reduction and checkpoint only their requested family. The smallest checked rule is the start, regardless of PI/PO/NI/NO; the symmetric sweep requires full Atlas symmetry and deletes a whole orbit. Fit signed weights and free coordinates, then classify by the unchanged stock quality/family tests. Never constrain a fit to a desired class. Use `--mode asym|sym|both`, `--domain`, `--degree`/`--max-degree`, `--start-degree`, `--seconds`, `--seed`, `--dry-run`; `--out` can redirect the canonical `atlas/{sym,asym}` output tree. Default output is `rules/` (new files only), ready for `submit_found_rules.py`; CI independently proves the candidates. A missed deletion is not an impossibility proof.
