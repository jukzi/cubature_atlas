# Development

Technical reference for adding rules and families, running verification and interval proofs, building the website, and operating searches. See [README.md](../README.md) for the project overview, [CONTRIBUTING.md](../CONTRIBUTING.md) for pull-request rules, [AGENTS.md](../AGENTS.md) for AI agent rules, and [code/README.md](../code/README.md) for search programs.

## Repository layout

| Path | Content |
|---|---|
| `rules/atlas/{sym,asym}/<family>/` | Atlas-generated rule families (`family.json`, `README.md`, `check.py`, optional `search.py`, `<domain>/search.py`, `<domain>/search.jsonl`, `<domain>/<id>.json` + `.proof`) |
| `rules/literature/<dim>/<domain>/<sym\|asym\|interpolation>/<source_year>/` | Published literature rules (read-only copies with original attribution) |
| `tools/rule_paths.py` | Canonical family and domain directory resolution (`domain_directories`, `rule_destination`) |
| `tools/build_atlas.py` | Rule verifier and static website generator |
| `tools/verify_rigorous.py` | Rigorous interval-arithmetic verifier (Krawczyk existence proof) |
| `tools/prepare_pr_rules.py` | PR rule pipeline: numerical check, L2 weight minimisation (`tools/minimize_l2.py`), strict proof, metadata finalisation |
| `tools/check_families.py` | Runs per-family `check.py` membership checks |
| `tools/state_table.py` | Current domain/degree inventory with counting value `Z`, stored counts, and gaps `N - Z` |
| `tools/sort_references.py` | Sorts `content/references.json` by year and assigns new entries the next free number (`--renumber` renumbers all uses) |
| `tools/assemble_pages.py`, `tools/render_pr_rules.py` | Assembles GitHub Pages deployment with PR previews and rule plots (`.github/workflows/publish-pages.yml`) |
| `tools/submit_found_rules.py` | Snapshots newly found local rule JSONs into domain-grouped rules-only PRs |
| `tools/auto_merge_rules.py` | Rebase auto-merger for verified rules-only PRs (`.github/workflows/auto-merge-rules.yml`) |
| `site_template/index.html`, `tools/home_static.py` | Interactive website template and static homepage matrix renderer |
| `i18n/*.json`, `content/*/` | Translations (`en` source, `de`, `ru`, `zh`) and bibliography (`content/references.json`) |
| `reference_data/` | Literature node counts without stored nodes and efficiency calibration factors |
| `code/` | Search solvers, orbit eliminators, and literature importers |
| `docs/` | This guide, [SEARCH_PROMPT.md](SEARCH_PROMPT.md), solver/domain search notes, and [efficiency_reference.md](efficiency_reference.md) |
| `literature.md` | Annotated bibliography of publications used, tried without gain, or not yet used |

## Rule families and quality filters

Each family has a `family.json`, a `README.md`, and a runnable `check.py`. Always resolve physical paths via `tools/rule_paths.py` (a logical literature family can span multiple directories).

- **Roles:** `pi` (`minimal_pointcount_for_degree_n_PI`), `po` (`minimal_pointcount_for_degree_n_PO`), `own` (atlas families such as `minimal_fully_symmetric`, `boundary_collocated`, `boundary_collocated_recursive`, `equal_weights`, `theoretical_weights`, `minimal_pointcount_for_degree_n_NI`, `minimal_pointcount_for_degree_n_NO`, `newton_cotes`), `gauss` (classical interval formula families; multidimensional Gauss products are constructed on demand), and `literature` (published rules for comparison; never modified).
- **Quality codes:** `PI` (positive weights, nodes in closed domain within `INSIDE_TOL = 1e-12`), `PO` (positive weights, at least one node outside), `NI` / `NO` (at least one negative weight, nodes inside / outside). The build recomputes quality from the stored numbers and rejects mismatches.
- **UI filter metadata (`family.json` `filter`):** `geometry` ranks `0` (outside), `1` (inside), `2` (full symmetry; D2 convention on disk), `3` (Embedded, independent predicate), `4` (interpolation), `5` (boundary collocated); `weights` lists guaranteed predicates (`positive`, `equal`, `theoretical`). `tableOrder` controls Table 1 column order for `own` families.
- **Special family rules:**
  - `boundary_collocated` / `boundary_collocated_recursive`, `equal_weights`, and `theoretical_weights` skip unconstrained L2 weight minimisation in `tools/prepare_pr_rules.py` so prescribed boundary nodes or fixed weights are preserved.
  - `polyhedra_symmetric` / `polyhedra_nonsymmetric` sphere literature families require an integer `reference` per rule JSON and check orientation-reversing isometries via `tools/sphere_polyhedra.py` while keeping the standard Atlas `symmetry` key.

### Adding a family

1. Create `family.json` (`id`, `tag`, `role`, optional `quality`/`filter`, `name`/`short`/`description` in at least `en` and `de`, `references`) and `README.md` documenting constraints, provenance, and reproduction/import steps.
2. Add a `check.py` defining `check(rule)` using `checks.require(...)` and `checks.main(__file__, check)` (shared helpers belong in `tools/family_checks.py`).
3. Place rule files in the canonical domain directory returned by `tools/rule_paths.py` and verify with `python tools/check_families.py` and `python tools/build_atlas.py --check`.

## Rule files and metadata

Filename = `<id>.json` with `<id>` matching:

```text
CA-<domain>-<degree (2+ digits)>-<points>-<quality>-<family tag>[-a]
```

Canonical domain codes (`SYM`), dimensions, volumes, and boundary checks are defined in `tools/build_atlas.py`. Published IDs are never reused. The only identity migration shortens the redundant NI/NO tags: MPCNI/MPCNO become MPC and SMPCNI/SMPCNO become SMPC; the quality segment still distinguishes each rule. Readers accept the historic IDs and path aliases, and the migration preserves every exact decimal and proof input. PI, PO and other family tags are unchanged.

```json
{
  "id": "CA-T2-03-4-PI-MPC",
  "family": "minimal_pointcount_for_degree_n_PI",
  "domain": "triangle",
  "dimension": 2,
  "degree": 3,
  "points": 4,
  "quality": "PI",
  "symmetry": "full",
  "origin": "found",
  "method": "...",
  "author": "...",
  "reproduce": {"script": "code/<program>.py", "seed": 12345, "command": "python code/<program>.py ..."},
  "status": "proven",
  "nodes": [[x, y, w], "..."]
}
```

- **`symmetry`:** Computed from the weighted nodes (`SYMMETRY_KEYS` in `tools/atlas_symmetry.py`). Set automatically by `tools/rule_io.dumps_rule` and `tools/set_symmetry.py`; verified by the build.
- **`reproduce`:** Optional for the build, expected on new `origin: "found"` rules as a reproducibility hint (not required to be bit-identical).
- **`numerical_check`:** Optional floating-point diagnostic (never named `"certificate"` and never a substitute for an interval proof).
- **`interpolation`:** Optional `{"degree": int, "condition": float}` computed in an L2-orthonormal basis (`tools/add_interpolation.py`, backfilled by `.github/workflows/interpolation.yml`). Does not alter cubature exactness verification.
- **`embedding`:** Optional metadata for a degree (d) rule, referencing an exact degree (d-2) companion by sorted, zero-based indices of the upper nodes and separate lower weights. Partially embedded pairs may also include packed lower-only nodes in `extra_nodes`; at least one point must be shared, and the lower rule must contain fewer nodes than the upper rule. Pair cost is the number of unique evaluations, upper points plus lower-only points. `status: "found"` requires a smaller lower rule and genuine overlap, its numerical quality, and stock moment checks; `no_reduction` records the unchanged count and is not an optimality claim, `unavailable` records an unmeasured result, `not_applicable` covers (d<3). Only a separate, input-bound shared-node certificate (`tools/verify_embedding.py`) makes a pair eligible for the Embedded filter. The original upper proof is preserved; two separate proofs are insufficient. `python tools/add_embedding.py --report embedding.jsonl` measures missing stock metadata; retry resource-limited measurements via `--retry-unavailable`. Rules with proposed companions are not moved during CI minimisation.
- **"Best known" is never stored:** The build and website compute the smallest rule per domain, degree, and filter.

### Projective identities on the 3-sphere

The optional `projective_sphere_witness` is an exact-data proof input for
centrally symmetric positive S³ cubatures, including singular solutions for
which a free-node Jacobian cannot be inverted. It has type
`projective-sqrt-tower-v1`, a list of `radicands`, and a list of `forms`.
For a tower of `k` radicals, represent a real algebraic value by a vector of
length `2**k` in the basis of radical products (bit i indicates the ith radical).
The ith radicand uses only the preceding i radicals and has length `2**i`.
Rational coefficients **must** be strings tagged with `q:`, such as `"q:0"`
or `"q:-3/4"`. Each radical is its strictly positive square root. A form
has four such vectors in `coordinates` and one in `coefficient`.

The verifier proves the homogeneous polynomial identity
`sum c_i (v_i · x)^q = ||x||^q`, where q is the largest even integer ≤ p,
by exact rational coefficient arithmetic modulo the square-root relations.
It derives two antipodal unit nodes from each nonzero form v_i and normalized
weights `E[x_1^q] c_i ||v_i||^q / 2` at each. Homogenization on the unit
sphere proves the lower even moments; antipodal cancellation proves all odd
moments. It verifies normalization exactly, checks positive coefficients and
real radicals with Arb, and checks a bijective and provably distinct support
against the stored decimal coordinates and weights with Arb enclosures.
Physical weights are still checked by the existing area normalization. No
Krawczyk check is bypassed unless the independent identity proof succeeds.
Malformed witnesses fail closed; the proof hash includes the witness.
The certificate language supports up to six radicals, 512 antipodal pairs
and degree 25; rules without such a witness use the existing verifier unchanged.

## Verification, interval proofs, and site build

```bash
python tools/build_atlas.py --base origin/main --changed --numerical-only  # fast local check
python tools/check_families.py --base origin/main                          # family membership checks
python tools/verify_rigorous.py --strict --save rules/.../<id>.json        # generate <id>.proof
python tools/build_atlas.py --check                                        # verify all rules & proofs
python tools/build_atlas.py --site-only                                    # build site/ from stored proofs
```

### Family checks

Every family directory has a runnable `check.py`; `tools/check_families.py` dispatches them (used by `.github/workflows/verify-atlas.yml`). They check schema, finite numbers, duplicate nodes, moment residuals (`<= 1e-11` per volume), numerical quality, symmetry, facet/boundary rules, fixed-weight constraints, and literature provenance.

### Rigorous interval proofs

Every stored rule must have a matching `<id>.proof` next to it (hash-bound to domain, degree, quality, and exact decimal coordinates/weights; delete `.proof` together with `.json`). `tools/verify_rigorous.py` performs two checks in interval arithmetic:

1. **Stored numbers:** Exact rational check of node positions and weight signs plus rigorous enclosure of all basis-polynomial moment residuals (`<= 1e-11` per volume).
2. **Existence (Krawczyk test):** Proves an exact rule with the stored weight signs exists in a rigorous neighbourhood of the stored numbers, using symmetry-reduced systems where applicable, exact integer residual summation for moderate sizes, and double-word centre refinement (`+dw-centre`) on high-degree simplices. Classical Gauss–Legendre interval rules and validated exact copies use `tools/verify_gauss_rules.py`.

For positive ball rules with exterior nodes, the same exact Cartesian Gegenbauer moment polynomials and outward Jacobian bounds are valid beyond the sphere; the recurrence is polynomial even when its radial arguments are negative. The stored-residual estimate uses an enclosing coordinate cube of radius B >= 1, with monomial and gradient bounds B^n and n B^(n-1). The Krawczyk box must retain positive weights and rigorously enclose at least one node strictly outside the unit ball (or all strictly inside for interior rules). The proof does not move the stored nodes or change any tolerances.

For positive S² rules with proper icosahedral invariance, `tools/sphere_icosahedral_generic_proof.py` is an independent fallback for square orbit systems. The available-RAM guard accounts for the complete dense matrices and orbit charts, with no fixed degree cutoff. Precision grows with degree; ill-conditioned systems may still fail to certify. Exact rotations in Q(sqrt(5)) are inherited from the verified oriented icosahedron; the harmonic character sum gives the full invariant dimension. A numerical row selection merely proposes zonal harmonic moments. Use center-only Arb Legendre recurrences and outward derivative-variation bounds from spherical Bernstein inequalities (gradient ≤ l, Hessian ≤ l²), avoiding interval dependency growth at high degree. The Arb interval contraction certifies both the selected Jacobian rank and existence, hence these rows span the invariant space and all moments through the requested degree follow from exact group invariance. Every orbit image must be matched bijectively to the actual stored decimal data, with disjoint supports and positive weights throughout the certified chart box. A direct displacement bound controls both actual stored monomials and normalized projected spherical harmonics. No family metadata or external certificate flag can substitute for this proof.

Useful environment variables for large proofs: `VR_EXACT_PAIRS` (exact-summation threshold, default `4e6`), `VR_SIMPLEX_DW_PAIRS` (optional exact pair-count work limit; unset by default, 0 disables the stronger retry; available-memory budget still applies), `VR_TETRA_CACHE_MIB` (optional shared Jacobi cache in MiB for large symmetric tetrahedra, default `0`), `VR_MAX_SYSTEM` (system size cap, default `3e8`), and `OPENBLAS_NUM_THREADS=1`.

On same-repo PRs, `.github/workflows/rigorous.yml` runs `tools/prepare_pr_rules.py`: fast numerical check → L2 weight minimisation (`tools/minimize_l2.py --write`, where eligible) → strict interval proof → commits updated JSON and `.proof` back to the PR branch. Fork PRs receive the updates as a workflow artifact.

### Static website build

`tools/build_atlas.py` generates `site/`: per-language single-page apps (`index.html`, `{de,ru,zh}/index.html` with only the active language embedded), shared versioned metadata (`data/atlas-meta.json.gz?v=<hash>`), chunked node payloads (`data/pts-<domain>-*.json.gz`), static per-rule pages, downloadable archives under `downloads/`, and `sitemap.xml`. `.github/workflows/atlas.yml` builds main and PR preview artifacts; `.github/workflows/publish-pages.yml` publishes them to GitHub Pages.

The Pages assembler may reuse a main point chunk for a preview only after matching the complete gzip bytes by SHA-256. It rewrites the four recognized language pages’ versioned internal URLs, preserving the original query key. Changed chunks, legacy layouts and direct static links remain local to the preview. The combined size budget accounts for the bytes actually extracted and rewritten; main always has priority.

## Searching and submitting rules

Install search dependencies with `python -m pip install -r requirements-search.txt`. Always set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before importing NumPy in solver scripts (and run long searches at low priority).

- **Numba acceleration:** Solvers and shared kernels (`code/atlas_kernels.py`) use Numba JIT; set `CUBATURE_NO_NUMBA=1` to run reference Python paths. CI verifies compiled `nopython` signatures and reference paths via `tests/test_*numba*.py`.
- **Family search drivers:** `rules/atlas/search.py` (or `<family>/search.py`) schedules missing degrees across supported domains (interval and literature families are excluded) and validates proposals with `check.py` before writing `<id>.json`. Key flags: `--dry-run`, `--domain`, `--degree`, `--max-degree`, `--tries`, `--seed`, `--timeout`, `--author`.
- **Priority plan:** `python rules/atlas/plan.py --max-degree 51 --coverage-only` lists unfilled filter cells; omit `--coverage-only` for additional useful exact-degree gaps. The default continuous search uses the same predicted-node ordering, prioritises degrees through 20, revisits failed starts after trying fresh targets, and extends the horizon. Unsupported solver targets remain visible in the plan but are not scheduled. Explicit `--degree` still requests a specific family/domain experiment.
- **Long solves:** Set `CUBATURE_CHECKPOINT=<file.npz>` for `code/cubature_generic.py` to checkpoint and resume stages cleanly.
- **Submitting while searches run:** Run `python tools/submit_found_rules.py --dry-run` (then without `--dry-run`) from a searching checkout. It snapshots newly found canonical rule JSONs, keeps only undominated same-degree candidates, groups them by domain (up to 10 rules per PR), and skips rules already on `origin/main` or in open PRs. Stale untracked, unsubmitted proposals are removed from the search directory only when a checked local or proved main rule supersedes them; tracked, locked, edited and submitted files are retained. The removed bytes remain recoverable in the private `atlas-rule-submissions/stale-rules` directory under Git’s common directory. `--dry-run` previews without removal; `--remember-pr <N>` records manual PRs and `--include-modified` includes intentional replacements.
- **Standalone search and benchmark scripts:** `tools/auto_search.py` (cube), `tools/auto_cannonball.py` (tetrahedron) and `code/benchmark_tri_lm.py` (triangle LM benchmark) can be run manually when needed.

## Translations and reference integrals

- **Translations:** English (`i18n/en.json`, `content/en/`) is the source of truth. Non-English files store source hashes (`_source` / header comment). After updating German texts, run `python tools/build_atlas.py --sync-hashes` (or `--sync-hashes ru` / `zh` for optional languages).
- **Example reference integrals:** Precomputed in `site_template/index.html` (`REFERENCE_INTEGRALS`). Only regenerate if example functions or domains change: `python tools/precompute_reference_integrals.py --out reference-table.js --update-template site_template/index.html` (requires `python-flint` and extended-precision `longdouble`).

## Unit and integration test scheduling

The PR **Unit tests** workflow runs the fast unit suite on the reference Python paths.
It keeps the existing conservative website/domain scoping; shared or unknown
changes run all units. End-to-end CLI, real solver generation, published-rule
proof and website/repository integration tests are listed by exact unittest ID
in `tests/integration-tests.txt`. Add new integration tests to that list;
unlisted tests are units. No test cases are deleted. The manifest is verified
against discovery, and invalid or duplicate IDs fail rather than hide tests.

The **Integration tests** workflow runs on every push to `main` (including
merges) and manual dispatch on main. One sequential job runs the complete
suite with Numba enabled and the existing Python-reference parity checks.
A running job finishes; at most one pending run is retained and a newer main
push replaces that pending run. The job tests its own exact main snapshot.
Rules still undergo the independent PR numerical, family and rigorous proof
checks before merge. This is a trade-off: integration regressions are detected
on main instead of blocking every PR.

Local commands:
`python tools/unit_test_scope.py --suite unit`,
`python tools/unit_test_scope.py --suite integration`, or
`python tools/unit_test_scope.py --suite all` (default).

Main builds and full rule verification use the same one-pending-run policy.
PR updates still cancel superseded PR runs. The Pages publisher already uses
this policy. The main family check compares the actual test snapshot with
the last successful main verification, rather than the immediately preceding
push, so skipped pending runs cannot hide family changes. When the prior
revision is unavailable or relevant checker files changed, every family is
checked. Independent full numerical/proof verification remains unchanged.

### Requested CI searches

Every search-capable Atlas family/domain has a `search.py` and a `search.jsonl`. The latter stores exactly the current request per degree, one JSON object per line. Empty files are valid. For example, edit `rules/atlas/sym/equal_weights/disk/search.jsonl` in a data-only PR to `main`:

```jsonl
{"degree":15,"max_points":90,"seconds":300,"seed":42,"status":"searched","result":[],"run_id":1234,"result_seconds":84}
{"degree":17,"max_points":150,"seconds":600,"seed":43,"status":"requested"}
```

`max_points` is inclusive (total distinct evaluations for embedded pairs). `seconds` is the wall-clock search budget and `seed` selects the independent start. Requeue a degree by updating its parameters or simply setting `status` back to `requested` and removing `result`, `run_id` and `result_seconds`. Do not add a second row for the degree. Several rows/files may be requested together, particularly for quick low-degree fits; searches run sequentially within each request. Keep at most three active search-request PRs, and at most one hour of combined search budget per PR. Proof and ordinary CI jobs remain sequential.

The read-only `Requested search signal` workflow runs only for PRs that change `search.jsonl`. Its completion triggers the trusted main-branch `Requested rule search` workflow via `workflow_run`; public-repository policy need not permit `pull_request_target`. The search workflow resolves the exact open PR head from the signal, accepts only same-repository data-only PRs, runs against the tested merge without write credentials, and stages any strict point-count improvements. Its writer commits the outcome on top of the original PR branch without a forced push, using the existing `AUTO_SEARCH_TOKEN` so the subsequent proof workflows run. It records result filenames relative to the ledger directory (or an empty list for a completed numerical miss); the run ID identifies the GitHub Actions run (and distinguishes repeated identical requests). `result_seconds` is the actual elapsed wall-clock time of the individual domain search in seconds, measured with a monotonic clock and rounded to whole seconds; it includes solver startup and completed misses, but not subsequent CI checks or writeback. It is not the requested budget. Older completed rows without it remain valid; no historical duration is invented. Technical failures leave pending requests unchanged. Auto-Merge accepts the search ledgers and their listed new rules/proofs only after every request is completed and all required checks of the latest head pass. No merge to main is performed directly by the search workflow.

To run one bounded domain search locally without modifying the Atlas, use:

```sh
python rules/atlas/sym/equal_weights/disk/search.py --degree 17 --max-points 150 --seconds 600 --seed 43 --out results
```

`python tools/init_search_ledgers.py` creates any missing domain wrappers or empty parameter files without overwriting existing files. Unsupported domain/degree combinations report a technical blocker, not a false absence of rules.

For data-only same-repository PRs, the fast standard-library `tools/pr_stage.py` gate reads the Git comparison before materializing the full checkout or installing numerical dependencies. The always-present Verify atlas rules job (check name `check`) fails immediately for changed ledgers containing any `requested` row, even in a mixed or fork PR. Require this check in the main branch ruleset to prevent manual merges as well. The separate search signal still succeeds and triggers the search. It defers independent build/family checks on clearly unprepared rule snapshots; the interval job checks the initial rule family before preparation. Pending searches need no interval runner, and a completed ledger-only miss needs no numerical or site build because no rules changed. The required proof job still reports success for that terminal no-rule case; Auto-Merge independently rejects any `requested` row or missing rule/proof and waits for the final head's ordinary checks. A completed request with rule files gets the same independent final numerical, family and rigorous proof checks as any other rule PR. Unknown, mixed, and fork changes keep the normal workflows.

An optional `gaussian_sign_orbit_witness` on a Gaussian-weighted rule supplies an exact algebraic rule near its stored decimals. The witness contains only `radicand` (a square-free integer greater than one) and `sign_orbits` (a list of objects with `squared_coordinates`, a list of rational-string pairs `[a,b]` representing `a+b*sqrt(radicand)`, and `normalized_weight`, a rational string representing the per-node weight divided by `pi^(d/2)`). For example, `{"radicand":2,"sign_orbits":[{"squared_coordinates":[["1/2","0"],["1/2","0"]],"normalized_weight":"1/4"}]}` describes the four-node Gaussian product rule of degree 3 in the plane. Every independent sign choice on nonzero coordinates is included. `tools/gaussian_sign_orbit_proof.py` checks exact moment equality in the quadratic field (odd moments vanish by complete sign orbits), rejects duplicate or incomplete support, proves signs, and bounds a bijective matching to all stored coordinates and weights with Arb, with distance below 1e-12. The mandatory independent rigorous check of the stored moment residual remains unchanged. This method applies to any Gaussian rule with a matching witness, without using the family or rule ID; malformed or invalid supplied certificates fail closed. Optional certificate complexity and rational-literal sizes are bounded; ordinary Gaussian rules without a certificate retain their normal verifier. The witness does not change the stored numerical rule; its exact typed content is bound into the proof hash, so changes or removal invalidate the sidecar. Rules without this field retain their original proof hashes.

For exact shared-node embeddings on complete signed-permutation orbits, the joint Krawczyk verifier uses only the invariant even-monomial equations for both upper and lower rule, with independent weights and shared orbit coordinates. This route also applies to nested Gaussian plane/space/hyperspace and hyperball pairs and nested or partially embedded shell pairs; the shell witness stays within its inner and outer radii. For the small degree-five hypersphere pair and degree-eleven sphere partial pair, `embedding_surface_witness.py` reconstructs a common algebraic signed-square orbit set and checks every even moment exactly in the rational/quadratic field, including lower-degree defect. The D4 pyramid joint witness uses horizontal even invariant moments and all vertical powers; the B4 hypersphere witness solves the highest homogeneous even moments in squared coordinates with one exact unit-radius constraint per orbit. Lower moments then follow from the sphere identity. The usual stored residual, weight, support and exact input-binding checks still apply; unverifiable candidates remain unproven.

On the disk, `joint-d2-partial-krawczyk` verifies embedded pairs with independent coordinate-sign reflection orbits. It constructs the exact union support of both rules, checks complete orbit membership and equal weights within each rule, then encloses the common solution of all even monomial equations (the independent sign flips make every other monomial vanish). Upper-only, shared and lower-only orbits retain separate weight supports; zero-weight upper nodes are not inserted. The proof also certifies weight signs, strict interior or exterior geometry, distinct union nodes and the required lower degree defect. The certificate is bound to the exact stored input and does not depend on a family or rule ID. As with other joint enclosures, a rank failure or unsuccessful interval inclusion leaves the pair unproven.

For the cone and cylinder, `joint-axis-signed-permutation-krawczyk` reconstructs complete transverse sign-reflection/swap orbits (also mid-plane reflection on the cylinder) in the exact joint union, including exclusive orbits of either formula. Exact rational stabilizer fixed spaces keep the orbit strata, and independent high/low orbit weights share only the common coordinates. Every omitted moment vanishes by a reflection or equals a retained moment by coordinate exchange; the Arb Krawczyk inclusion proves both complete systems simultaneously. The proof checks strict interior geometry, declared weight signs, lower degree defect, distinct support and the displacement of every stored coordinate/weight. Numerical orbit matching only proposes the exact template, never constitutes a certificate.

The partial square route also uses complete sign/permutation orbits and checks the declared geometry on the exact enclosed coordinates. The B3/B4 joint sphere route similarly handles lower-only orbits with independent weights: squared coordinate variables satisfy an exact radius equation per orbit, so all lower even moments follow from the highest homogeneous invariant moments on the unit sphere; both rules must declare interior/surface quality. Disk sign-orbit matching proposes a bijective layout from close stored decimal values (including roundoff at an axis); its exact sign templates, complete membership, both moment systems, displacement and disjointness are certified, not inferred from that numerical matching.

The same complete signed-permutation union verifier also certifies partial Gaussian pairs in the plane, space and hyperspace. Lower-only orbits get independent lower weights but no upper membership; zero padding is used solely to match orbit shapes. All Gaussian moments, exact stored input binding, lower-degree defect, signs and distinct union support are verified as for nested Gaussian pairs.

For complete C5 pentatope equal-weight orbits, `pentatope_equal_cyclic_proof.py` selects a full invariant basis of averaged homogeneous Jacobi polynomials with zero integral. Exact rational coefficients and interval derivatives certify a nonsingular square coordinate system, with fixed physical weights 1/(24N). This avoids poorly conditioned monomials without relaxing the proof. In particular the unchanged p11/930 rule passes with 272 equations and 744 coordinate unknowns.

The normal global and NI/NO family `search.py` drivers automatically search missing negative-weight degrees by quality-independent reduction. A bounded CI request retains only its requested family; other converged classes can be intermediate starts. For a dedicated sweep, run `python rules/atlas/search.py --reduce-quality --help`. The two degree sweeps use the smallest checked support from any quality, remove individual nodes or symmetry orbits, and accept the fitted class only after numerical and family validation. Unlike a single-family CI request, the result may belong to any of the four PI/PO/NI/NO families. The default destination is the appropriate Atlas directory; no existing rule or proof is overwritten. `--max-jobs` bounds a test run and `--out` redirects the output tree.

**Fixed equal-weight Hopf products.** `tools/sphere3_hopf_proof.py` also recognizes regular Hopf fibers with arbitrary phase and point order, following the complex Hopf theorem in Okuda (2015), [arXiv:1506.08414](https://arxiv.org/abs/1506.08414), and Lindblad (2025), [doi:10.1007/s00454-025-00805-7](https://doi.org/10.1007/s00454-025-00805-7). The `exact-sphere3-equal-hopf-product` certificate uses a separate fixed-weight S² witness: exact rational Reynolds basis reduction modulo the sphere relation and Arb Krawczyk on complete free signed-permutation orbits. All nonconstant invariant moments are certified with equal normalized masses, and every distinct regular fiber point matches the input by interval arithmetic. If the complete base system has more coordinate variables than equations, column-pivoted QR only proposes a complete square submatrix; unused chart coordinates are frozen exactly, and the interval contraction certifies rank and all moment equations. For a trivial group or central inversion, use the complete real mean-normalized solid-harmonic basis (only even degrees in the latter case) and analytic chart derivatives instead of poorly conditioned monomials. The available-memory guard and free-orbit matching remain; unsupported or rank-deficient bases use the existing PI proof, without an exact equal-weight claim.
