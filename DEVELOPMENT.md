# Development

Everything needed to add rules, run the checks and the proofs, and work on the website. The overview for readers is in [README.md](README.md); the workflow for pull requests is in [CONTRIBUTING.md](CONTRIBUTING.md); the search programs are described in [code/README.md](code/README.md).

## What is in here

| Path | Content |
|---|---|
| `rules/<family>/family.json` | Name and description of a rule family, in English and German |
| `rules/<family>/README.md` | Family documentation: goal, role, quality and symmetry constraints, origin, and generation/import instructions |
| `<family-directory>/<domain>/<id>.json` | One rule per file: metadata, nodes, weights |
| `literature.md` | Literature on the topic: used in the atlas, tried but not worthwhile, not used yet (with links and abstracts) |
| `SEARCH_PROMPT.md`, `search_notes/` | Prompt for search agents, and per domain what worked and what was tried without gain |
| `reference_data/literature_counts.json` | Node counts from the literature without stored points (Xiao–Gimbutas, symmetric rules, Pinkse) |
| `i18n/en.json`, `i18n/de.json`, `i18n/ru.json`, `i18n/zh.json` | Texts of the website in English (the source), German, Russian and Chinese (simplified script) |
| `content/en/`, `content/de/`, `content/ru/`, `content/zh/` | Documentation section of the website |
| `content/references.json` | Bibliography, sorted by year (undated last); `n` is the stable citation number `[n]` (unique, need not ascend); after adding an entry run `tools/sort_references.py` |
| `tools/sort_references.py` | Sorts the bibliography by year and gives new entries the next free number (`--renumber`: renumber by position and every use of the numbers) |
| `tools/state_table.py` | Prints the complete domain/degree matrix (degrees 1–30 plus higher degrees up to the highest stored degree per domain), including missing cells, with counting value Z, stored PI/PO node counts and gaps N - Z (options `--domain`, `--min-degree`, `--csv`) |
| `site_template/index.html` | The interactive page; the build inserts the data |
| `code/` | Search programs that produced the rules, with numerical checks (not proofs) |
| `tools/build_atlas.py` | Verifier and site generator (Python 3.9+, numpy) |
| `tools/verify_rigorous.py`, `.github/workflows/rigorous.yml` | Rigorous check with interval arithmetic: stored numbers and existence of an exact rule (Krawczyk test) |
| `tools/prepare_pr_rules.py` | Pull-request rule pipeline: fast numerical check, L2 weight minimisation (`tools/minimize_l2.py`), interval proof (`tools/verify_rigorous.py --strict`), and metadata finalisation so committers only need to propose the rule file |
| `<family-directory>/<domain>/<id>.proof` | Result of the rigorous check of one rule, next to the rule file (same name, extension `.proof`) |
| `tools/make_readme_gif.py`, `tools/make_readme_figures.py`, `assets/` | Figures of the README: figure A of the built page as an animated GIF (Playwright, Pillow), and illustrations of fixed rule examples (matplotlib) |
| `tools/render_pr_rules.py`, `tools/assemble_pages.py` | Renders new or changed PR rules in angle coordinates on the regular domain (light and dark PNGs) and posts/replaces the rule pictures in a PR comment alongside the live preview |
| `tools/auto_search.py`, `.github/workflows/auto_search.yml` | Scheduled automatic search for smaller cube rules; opens a pull request when it finds one |
| `tools/auto_cannonball.py`, `.github/workflows/auto_cannonball.yml` | Automatic search for smaller tetrahedron rules from a cannonball start, started by hand; opens a pull request when it finds one |
| `tools/auto_merge_rules.py`, `.github/workflows/auto-merge-rules.yml` | Merges a pull request by rebase once the checks build, check and proofs passed, if it only adds new rule files or improves existing ones (fewer nodes, or the same number of nodes and a smaller sum of the squared weights than on `main`), each with its `.proof` file (deleting superseded rule files in the same pull request is allowed), comes from a branch of this repository and from an author in `AUTO_MERGE_AUTHORS`; the label `no-auto-merge` keeps it open |

## Rule-quality filters

The interactive page reads the optional `filter` object in `family.json` for family-level guarantees. `geometry` is a rank from 0 (outside allowed), 1 (closed-domain nodes), 2 (full symmetry, even dihedral for disk) to 3 (boundary collocated). `weights` lists the guaranteed predicates `positive`, `equal` and/or `theoretical`; the latter two are independent refinements of positive weights. Optional `geometryByDomain` and `weightsByDomain` override guarantees for particular domains, and `productGeometry` describes on-demand Gauss products. The publisher additionally emits per-rule capabilities from the proven quality and symmetry, cached facet test and unchanged weight predicates, so mixed literature families can be filtered rule by rule. Count-only historical references are shown at the unrestricted setting, because their point/weight quality is not known. These UI attributes do not alter any mathematical verification or stored rule.

## Rule families

A family has one metadata/checker directory, located via `tools/rule_paths.py`. Atlas-generated families live under `rules/atlas/{sym,asym}/`; published rules use `rules/literature/<intrinsic dimension>/<domain>/<sym|asym>/<source_year>/`. The finite Atlas full-symmetry convention (D2 for the disk) separates mixed publications; explicitly symmetric/asymmetric publications retain their classification. One logical family can span multiple publication leaves, so use `domain_directories` for reads and `rule_destination` for imports. The family name, including its translation, is stored in the directory's `family.json`, and a `rules/<family>/README.md` documents the family's goal, role, quality and symmetry constraints, origin (citation or search methodology), and how to generate, reproduce, or import its rules. The optional nonnegative integer `tableOrder` in Atlas family metadata controls Table 1's family-column order in multidimensional domains. The localized `short` label is used for the header, and the difference column uses the first visible Atlas family's count minus the active filter estimate. Literature and the Gauss product remain the two final comparison columns.

| Directory | Role | Content |
|---|---|---|
| `newton_cotes` | `own` | Closed equidistant interval rules with a fixed rational grid and signed weights |
| `boundary_collocated` | `own` | Fully symmetric positive-interior rules with prescribed boundary-collocated facet quadrature nodes (Gauss–Lobatto and diagonal-E SBP rules across all five domains, made by `code/sbp_collocated.py`) |
| `boundary_collocated_recursive` | `own` | Like `boundary_collocated`, but every facet is itself a rule of the family (recursively down to Gauss–Lobatto) |
| `theoretical_weights` | `own` | Rules whose weights are exactly the theoretical weights of their nodes, w_i = W·ρ(x_i)/Σρ(x_j) (only the nodes are unknowns; `TW`, made by `code/theoretical_weights.py`) |
| `equal_weights` | `own` | Rules whose nodes all have exactly the same weight (volume / N; interval and triangle, made by `code/equal_weights_search.py`) |
| `minimal_pointcount_for_degree_n_PI` | `pi` | Best PI: smallest eligible rules from the atlas search or literature, positive weights, nodes in the closed domain |
| `minimal_pointcount_for_degree_n_PO` | `po` | Best PO: smallest eligible rules from the atlas search or literature, positive weights, at least one node genuinely outside the domain and fewer nodes than the best PI rule |
| `minimal_pointcount_for_degree_n_NI` | `own` | Smallest rules of the atlas's own search with at least one strictly negative weight and all nodes in the closed domain (`MPCNI`, made by `code/neg_weight_search.py`) |
| `minimal_pointcount_for_degree_n_NO` | `own` | Smallest rules of the atlas's own search with at least one strictly negative weight and at least one node genuinely outside the domain (`MPCNO`, made by `code/neg_weight_search.py`) |
| `albrecht_collatz_1958` | `literature` | Positive fully symmetric degree-3 triangle rule (6 nodes), reproduced from Albrecht–Collatz (1958) |
| `witherden_vincent_2015` | `literature` | Fully symmetric triangle rules (reproduced for comparison) |
| `jaskowiec_sukumar_2020` | `literature` | Fully symmetric tetrahedron rules (reproduced for comparison) |
| `jaskowiec_sukumar_2020_nonsym` | `literature` | Non-symmetric tetrahedron rules (reproduced for comparison) |
| `jaskowiec_sukumar_2021` | `literature` | Fully symmetric cube rules of odd degrees 5 to 21 from the 2021 addendum (degree 3 with 6 boundary nodes excluded; made by `code/import_jaskowiec_2021_cube.py`) |
| `jaskowiec_sukumar_2021_nonsym` | `literature` | Non-symmetric cube rules of degrees 1 to 4, 6, 8 and 10 to 20 from the 2021 addendum (degrees 5, 7 and 9 excluded; made by `code/import_jaskowiec_2021_cube.py`) |
| `chuluunbaatar_2022` | `literature` | Fully symmetric triangle and tetrahedron rules up to degree 20 (reproduced for comparison) |
| `diallo_worku_2026` | `literature` | Fully symmetric square rules up to degree 77 and cube rules up to degree 45 (reproduced for comparison; square degrees 53 to 77 made by `code/import_burkardt_rules.py`) |
| `pinkse_2026` | `literature` | Cube rules of the degrees 11, 13, 15, 17, 21, 23, 25, 27 and 29 to 45 (odd) and square rules of the odd degrees 31 to 77 (reproduced for comparison; square degrees 53 to 77 made by `code/import_burkardt_rules.py`) |
| `festa_sommariva_2012` | `literature` | Square rules of the degrees 16, 20, 22, 27, 29 and 31 to 50 (reproduced for comparison; degrees 16 to 29 made by `code/import_burkardt_rules.py`) |
| `worku_hicken_zingg_2024` | `literature` | Fully symmetric triangle rules of the degrees 31 to 82 and 84 (without 80) and tetrahedron rules of the degrees 21 to 40 (reproduced for comparison; triangle degrees 51 to 84 made by `code/import_burkardt_rules.py`) |
| `omelyan_solovyan_2006` | `literature` | Rotationally symmetric square rules of the degrees 15, 17, 19, 21 (44, 56, 68, 81 nodes) printed in the paper, made by `code/import_burkardt_rules.py` |
| `wandzura_xiao_2003` | `literature` | The six fully symmetric triangle rules printed in the paper (degrees 5, 10, 15, 20, 25, 30), made by `code/import_xiao_wandzura.py` |
| `xiao_gimbutas_2010` | `literature` | The asymmetric triangle rules of degrees 3–9 from `triaarbq_table.txt` (4, 6, 7, 11, 12, 16 and 19 nodes), the four rules with printed nodes (triangle degrees 10, 30, 50 and the cube rule of degree 5, made by `code/import_xiao_wandzura.py`) and the rules of the authors' data tables (fully symmetric triangle degrees 32 to 49, rotationally symmetric triangle degrees 23, 28, 29, square degrees 16, 20, 22, tetrahedron degrees 11 to 15, cube degrees 9, 11, 12, 13, 15), made by `code/import_burkardt_rules.py`; further rules of the newer data tables of the authors with fewer nodes than the count of the paper (sources `xgt_<table>`) |
| `patterson_1968` | `literature` | Nested positive interior interval rules of Patterson (1968) with 1, 3, 7, 15, 31, 63, 127, 255 and 511 nodes (degrees 1 to 767), recomputed with ball arithmetic by `code/patterson_rules.py` |
| `gauss_kronrod` | `literature` | Positive interior Gauss–Kronrod extensions $K_{2m+1}$ of the $m$-point Gauss–Legendre rule on $[-1, 1]$ (Kronrod 1964/1965; $m = 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50$, 3 to 101 nodes, exact degrees 5 to 151), computed with ball arithmetic by `code/gauss_kronrod_rules.py` |
| `gauss_legendre` | `gauss` | Fixed Gauss–Legendre / Gauss–Jacobi product rules: only interval files are stored; every multidimensional product is computed on demand, made by `code/gauss_rules.py`; proof by `tools/gauss_proof.py` through `tools/verify_gauss_rules.py` (the workflow `rigorous.yml` runs it next to `verify_rigorous.py`, which skips this family); read-only like literature rules |
| `gauss_lobatto` | `gauss` | Fixed Gauss–Lobatto rules on the interval with 2 to 102 nodes (degrees up to 201), made by `code/lobatto_clenshaw_curtis.py`; ordinary proof by `tools/verify_rigorous.py`; read-only like literature rules |
| `clenshaw_curtis` | `gauss` | Fixed Clenshaw–Curtis rules on the interval with 2 and every odd number of nodes up to 201 (degrees up to 201), made by `code/lobatto_clenshaw_curtis.py`; ordinary proof by `tools/verify_rigorous.py`; read-only like literature rules |
| `taylor_2008` | `literature` | Five asymmetric PI rules on the triangle (degrees 10, 11, 12 with 24, 27, 32 nodes) and square (degrees 10, 12 with 22, 31 nodes) from Appendix A of Taylor (2008), made by `code/import_taylor_papanicolopulos.py` |
| `papanicolopulos_2015` | `literature` | Eight fully symmetric PI triangle rules (degrees 7, 10, 11, 12, 13) from Papanicolopulos (2015), made by `code/import_taylor_papanicolopulos.py` |
| `papanicolopulos_2016` | `literature` | Thirteen symmetric PI triangle rules (four fully symmetric of degrees 21–24 and nine rotationally symmetric of degrees 17–25) from Papanicolopulos (2016), made by `code/import_taylor_papanicolopulos.py` |

Quality codes, as used by Cools' encyclopaedia: **PI** = positive weights, all nodes inside (the boundary counts as inside); **PO** = positive weights, some node outside; **NI** / **NO** = some negative weight, nodes inside / outside. The atlas families for rules with negative weights are `minimal_pointcount_for_degree_n_NI` (`MPCNI`) and `minimal_pointcount_for_degree_n_NO` (`MPCNO`), both verified with strict `NI`/`NO` interval quality proofs in `tools/verify_rigorous.py`.

The build computes the quality from the numbers and rejects a file whose stored quality is wrong. Example: the PO search had returned a degree-30 square rule with 166 nodes whose nodes all lie inside. That makes it a PI rule, so it now lives in the PI family, one node below the 167-node rule. Both are proven with interval arithmetic.

The single `minimal_fully_symmetric` (MSYM, Best symmetric) family accepts multidimensional PI rules invariant under the full domain group, including reflections (the documented D2 convention applies to the disk). The build checks this from the weighted nodes. It can hold eligible direct searches, full-symmetry orbit reductions (`code/minimal_sym_elim.py`) and suitable published rules with their original source retained. The redundant old `fully_symmetric` (SYM) family was consolidated into it; historical inputs and their exact replay commands remain available in [the pre-consolidation commit](https://github.com/jukzi/cubature_atlas/tree/9866147f5494dcb832a2e3290818e6aca39c4ee9/rules/fully_symmetric). Use a checkout of that revision to reproduce old chains referring to SYM filenames. The required symmetry and proof checks are unchanged.

The `boundary_collocated` (SBP) family accepts fully symmetric PI rules across all five domains whose boundary nodes coincide with a prescribed facet quadrature rule (such as Gauss–Lobatto on intervals and boxes, or diagonal-E SBP facet rules on triangles and tetrahedra, constructed by `code/sbp_collocated.py`). The build enforces both `full` symmetry and at least one node on the domain boundary (`margin <= INSIDE_TOL`), and `tools/prepare_pr_rules.py` skips unconstrained L2 weight minimisation so fixed boundary nodes are preserved.

### Adding a family

1. Create `rules/<family_id>/family.json` (letters, digits and `_` only):

   ```json
   {
     "id": "my_new_family",
     "tag": "MNF",
     "role": "own",
     "quality": "PI",
     "name":        {"en": "My new family", "de": "Meine neue Familie"},
     "short":       {"en": "My family",     "de": "Meine Familie"},
     "description": {"en": "What the rules are and where they come from.", "de": "Was die Regeln sind und woher sie kommen."},
     "references": []
   }
   ```

2. Create `rules/<family_id>/README.md` describing the family's goal, role, tag, quality and symmetry constraints, origin (full citation and URL/DOI for literature families, or search methodology for atlas families), and how to generate, reproduce, or import its rules.
3. Put the rules into `rules/<family_id>/<domain>/` (domains: `interval`, `triangle`, `square`, `tetra`, `cube`, `pyramid`, `disk`).
4. Run `python tools/build_atlas.py`. A family with role `own` automatically shows up on the website as a new selectable type: a button in the viewer, a column in the table, a series in both charts, and an entry in the documentation. A family with role `literature` joins the "Literature" column instead.

Roles: `pi` and `po` exist once each (the atlas's own best rules), `literature` for published rules, `own` for everything else. `quality` is optional; if it is set, every rule in the family must have it.

## Rule files

File name = id + `.json`. The id has the form

```
CA-<domain>-<degree, 2 digits>-<points>-<quality>-<family tag>[-a]
CA-T2-13-35-PI-MPC
```

with the domain symbols `C1` interval [−1,1], `T2` triangle (0,0),(1,0),(0,1), `C2` square [−1,1]², `T3` tetrahedron (0,0,0),(1,0,0),(0,1,0),(0,0,1), `C3` cube [−1,1]³, `B2` unit disk x² + y² ≤ 1 (area π, nodes of a rule may lie outside it; the interval proof is `tools/verify_disk.py`: Zernike functions in exact integer arithmetic, rules with rotation or reflection symmetry are proven in the symmetry-reduced system), `P3` square pyramid with base [−1,1]² at z=0 and apex (0,0,1). Its volume is 4/3 and its eight symmetries (C4v) fix z. Published ids are never reused or renamed; a better rule gets a new id.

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
 "numerical_check": {"N": 4, "M": 10, "p": 12, "res": 1e-16, "sigma": 0.3, "h": 1e-14, "rad": 1e-16, "cert": true, "inside": true},
 "nodes": [
  [x, y, w],
  ...
 ]
}
```

`symmetry` is the symmetry group of the rule (all maps of the domain that carry every node onto a node with the same weight), computed from the nodes and weights and stored as a short English key: `full` (the whole group of the domain), `none`, and per domain `chiral` (square C4, triangle C3, tetrahedron T, cube S6), `demi` (square D2 of the diagonal mirrors, cube Td), `central` (point reflection: square C2, cube Ci), `mirror` (one mirror: square diagonal, cube x = y, triangle, tetrahedron), `axes` and `axis_mirror` (mirrors at the coordinate axes or planes); other groups as their Schoenflies symbol in lower case (`d3d`, `c3v`, `c3`, `s4`, `d2`, `c2v`, `d2d`, `c2`). The table is `SYMMETRY_KEYS` in `tools/atlas_symmetry.py`. `tools/rule_io.dumps_rule` sets the field when it writes a rule, `python tools/set_symmetry.py <rule files>` sets it in existing files, and the build rejects a file whose key differs from the computed one. The website shows a description per domain, the order of the group (the number of images of a general node) and the Schoenflies symbol, for example "fully symmetric · 48 images (Oh)". The proof files do not contain the symmetry. `reference_data/literature_counts.json` uses the same keys.

`reproduce` is optional and not checked by the build; give it to every new rule with `origin` `"found"`: `script` is a file of the repository, `seed` an integer or a list of integers, `command` the call that was used; it only hints at how the rule was found and need not reproduce it exactly.

"Best known" is not stored. The build and the page compute it: for each domain and degree, the rule with the fewest nodes among all rules of at least that degree.

## Verification and build

The website is the current overview. The Cubature Atlas GitHub Actions workflow rebuilds its comparisons from the rule files and literature counts. Run `python tools/state_table.py` for the current search inventory from your checkout. Keep README examples tied to specific rules and link to the generated website for live comparisons.

```bash
pip install numpy
python tools/build_atlas.py --check               # verify all rules
python tools/build_atlas.py                       # verify and build site/
python tools/build_atlas.py --base origin/main --changed   # before a commit: check only the rules this change adds or modifies
```

Every rule must have an interval proof in the file `<id>.proof` next to it, for exactly its numbers (see below); the build fails otherwise. Every rule is also checked for: exact integration of all monomials up to its degree (maximum error per volume ≤ 1e-11), the quality code computed from the data (weights and position of the nodes), and agreement of the id with domain, degree, point count and family tag. Ids must be unique.

### Rigorous check with interval arithmetic

`tools/build_atlas.py` works in floating point, and so does the numerical Newton–Kantorovich check stored in the rule files as `numerical_check`. Neither is a proof. The proof is `tools/verify_rigorous.py` (Python, numpy), in which every rounding error is accounted for:

1. **Stored numbers.** The decimal numbers of the file are taken exactly. Node positions and weight signs are checked in exact rational arithmetic, and the moment residual of the stored rule is enclosed rigorously for every basis polynomial up to the degree (it must be ≤ 1e-11 per volume).
2. **Existence of an exact rule.** A Krawczyk test (interval Newton method) proves that the moment equations have an exact solution within a small distance of the stored numbers, and that every rule in that neighbourhood has the stored weight signs (positive, or some negative). Where the nodes lie is not proven: whether a node is inside or outside the domain is checked numerically on the stored nodes (exact rational margin, tolerance `INSIDE_TOL` = 1e-12, the same as in `tools/build_atlas.py`), so a node on the boundary or a few ulp outside never makes a proof fail. Rules with symmetries are proven in the symmetry-reduced equations (signed permutations on square and cube, permutations of the barycentric coordinates on triangle and tetrahedron); nodes lying exactly on a boundary face are kept exactly on it. On all domains the residual at the centre of the Krawczyk box is summed exactly in integer arithmetic (the stored floats are dyadic rationals; on interval, square and cube with the recurrence of k! P_k, on triangle and tetrahedron with the integer recurrences of the homogeneous Jacobi factors of the PKD basis, whose denominator is the same at every node), so rounding errors of the basis values do not widen the box, and the same exact residual is used to move the centre to the nearest floats of the exact rule before the test (needed for ill-conditioned rules, and on the simplex for high degrees: the bounds of the Taylor remainder over the box grow fast with the box radius); for very large rules (more than `VR_EXACT_PAIRS` pairs of basis function and node, default 4 million) it is enclosed with interval arithmetic. If the test then fails for a symmetric rule on interval, square or cube, it is repeated with exact summation for up to 50 million pairs. If it fails on the triangle or tetrahedron, it is repeated around a double-word centre u0 + u_lo (`refine_low`: chord-Newton steps on the low part with the exact residual, which is still exact for the dyadic rational u0 + u_lo): the stored floats leave an exact residual of about 1e-16, and for rules with nodes close to an edge the Newton step this forces on the box is too large for the contraction (large second derivatives); at the double-word centre the residual is about 1e-30. The centre is then renormalised (u0 = fl(u0 + u_lo), the remainder exactly by two_sum), so that |u_lo| stays below one unit in the last place. The Jacobian is enclosed over the box u0 + u_lo +- r itself: the second-order Taylor forms of the PKD basis are taken at the exact (dyadic) node coordinates of u0 + u_lo, with the same integer recurrences as the residual, and only the third derivatives of the remainder are enclosed over u0 +- (|u_lo| + r). An enclosure in floats over u0 +- (|u_lo| + r) would have the width |C| |J''| |u_lo| no matter how small r is; at degree 115 that alone is about 500 (|u_lo| about 5e-17, |C| |J''| about 1e19), with the exact centre the width term is 3e-6 of r. The proven exact rule lies within |u_lo| + r of the new u0, plus the move of u0 (mode `+dw-centre` in the report). The double-word pass also runs above `VR_EXACT_PAIRS` (up to `VR_SIMPLEX_DW_PAIRS`, default 150 million pairs; lower this work budget for resource-constrained runs); there the first pass with the interval residual cannot succeed at high degree (Newton step about 3e-9 at triangle 115/2271) and the exact residual is needed anyway. Two shortcuts keep failing passes cheap without changing a verdict: the box sizes of a pass stop as soon as the width term |C| rad(J) rz alone reaches r in some row (it does not shrink for larger boxes, because the radius of the Jacobian enclosure grows with the box), and on the triangle and tetrahedron the repetition of a failed pass with the Jacobian at the float centre as preconditioner comes only after the double-word pass, and only if that fails too (triangle 74/951: 60 s instead of 211 s).

Basis: Legendre products on boxes, the orthogonal Dubiner (PKD) basis on triangle and tetrahedron. Basis values at the centres of the interval boxes are computed exactly with fractions; matrix products are enclosed with rigorous error bounds that hold for any BLAS.

```bash
python tools/verify_rigorous.py                                   # all rules
python tools/verify_rigorous.py --changed origin/main             # only added or changed rule files
python tools/verify_rigorous.py --strict --save rules/.../<id>.json   # prove new rules and write rules/.../<id>.proof
python tools/verify_rigorous.py rules/atlas/asym/PI/triangle/CA-T2-20-78-PI-MPC.json
```

The result of each rule is in its `.proof` file next to the rule file (so pull requests that prove different rules never touch the same file; per rule: residual bound, exact quality of the stored numbers, proof mode, distance within which the exact rule lies, proven quality). The build requires a proof file for every rule, and refuses a `.proof` file without a rule file (delete the proof together with the rule) and shows it on the website (table "Proofs", column "interval proof") and on every rule page. The proof file stores a hash of what the proof depends on (domain, degree, quality and the exact decimal strings of nodes and weights), so a proof stays valid when only metadata change. On pull requests, `.github/workflows/rigorous.yml` runs `tools/prepare_pr_rules.py` for the changed rule files (or `tools/verify_rigorous.py` for all rules if the proof program itself changed): it first runs a fast numerical check (`tools/build_atlas.py --changed --numerical-only`); if valid, it minimises newly proposed/unproven atlas rules (`tools/minimize_l2.py --write`), computes the interval proofs (`tools/verify_rigorous.py --strict`), sets `symmetry` and `status: "proven"`, and commits the updated rule(s) and `.proof` file(s) on top of the pull request branch (same-repo PRs; fork PRs receive the updates as an artifact). When started by hand (`workflow_dispatch`), it checks all rules and opens or updates a pull request from `auto/interval-report` if any `.proof` file changes. A pull request fails if a changed rule does not pass; there are no exceptions, every rule needs a proof.

For large symmetric tetrahedra, the verifier can retain correctly rounded Jacobi factors across the refinement, residual and box Jacobian calculations. Set `VR_TETRA_CACHE_MIB=768` to allow up to 768 MiB per proof, shared by all workers. The default is zero (disabled). A smaller positive budget caches only the point blocks that fit. Reuse saves the most time when refinement leaves the coordinates unchanged. If the centre moves, the verifier recomputes the factors and the extra derivative work on the first pass can make that proof slower. Every box still gets its own Taylor bounds.

For every rule the stored numbers pass, and an exact rule with the stored quality is proven to exist within about 10<sup>-10</sup> of the stored numbers (the per-rule distance is in the report). Some PI rules store a node about 10<sup>-15</sup> outside a face (accepted by the build's tolerance of 10<sup>-12</sup>); the proof treats it like any other node, and the proof file says `PI` because of the numerical check of the stored node. The exact rule near the stored numbers may then lie a few ulp outside; that is no failure. The basis enclosure is computed in blocks of points (`VR_POINT_BLOCK`, default 128) and the matrix products of the Krawczyk test in blocks of rows (`VR_ROW_BLOCK`, default 512); the two QR factorisations of the heuristic parts keep their Householder reflectors instead of forming Q. The proof of the largest rule (cube, degree 45, 4308 nodes, a system of about 8400 equations) was measured at 2.5 GB of memory. Systems with more than `VR_MAX_SYSTEM` entries (equations times unknowns, default 3e8) are not attempted. The linear algebra runs on several cores through the BLAS library of numpy (`OPENBLAS_NUM_THREADS` limits it); the proof does not depend on the number of threads.

The page computes the formula rules (Gauss–Legendre and its products, Gauss–Lobatto, Clenshaw–Curtis, Newton–Cotes) in the browser. The page shows one of these interval rules only if it is stored in `rules/` (`stored_formula_degrees` in `tools/build_atlas.py`). The Gauss products of all domains are built in the browser from the stored Gauss–Legendre rules of the interval (`stored_legendre`) and, on triangle, tetrahedron and pyramid, from Gauss–Jacobi rules that the browser computes. To show higher degrees, add the interval rule files.

The build writes `site/`: the English page, the German, Russian and Chinese pages under `de/`, `ru/` and `zh/`, one static page per rule (both languages, for search engines), the point data in chunks (`data/pts-<domain>-low.json.gz` for degrees up to 30 of all families, `data/pts-<domain>-<family>.json.gz` above; the page fetches only the chunks of the shown rules, using a version query parameter and checking the version in the gzip JSON envelope before attaching nodes to the page metadata. If the deployed data version differs, the page retries once bypassing its cache, then offers an explicit retry/reload rather than mixing versions. Pages still open from before this change have the former hashed paths and need a one-time reload), `data/atlas-<family>.json.gz` and `data/atlas-degree-up-to-30.json.gz`, one ZIP per family and one for degrees up to 30 in `downloads/`, and `sitemap.xml`. GitHub Actions run the check on every pull request and publish a live preview of the pull request under `pr-preview/pr-<number>/`. On every push to `main` they deploy `site/` to the `gh-pages` branch, which GitHub Pages serves (`.github/workflows/atlas.yml`).

## Single-CPU simplex solves

`SymmetricBasis` evaluates large simplex tables in sequential batches of points. Each point has independent Jacobi recurrences. The sparse symmetry projection adds the terms of each column in the same order as in a full table. Dense projections keep their original matrix shapes to preserve rounding. The batch size targets at most `POINT_CHUNK_ENTRIES` (2^21) entries per unprojected table, with a minimum of eight points.

The commands `code/cubature_generic.py`, `code/tetra_shell_start.py` and `code/triangle_ring_start.py` set BLAS and OpenMP to one thread before importing NumPy. When embedding the solver in another program, set its BLAS thread count to one before importing NumPy.

For the degree-57 tetrahedron A4 basis on 760 sample points, the median time for values with gradients fell from 6.28 to 5.27 seconds and the peak process memory from 3775 to 436 MiB. The measurement used three runs per version on one CPU with the projection already built. Values, gradients and both directional derivatives were byte-identical.

Cache blocking (one CPU, 2026-12-13): the products that form the basis functions from the recurrence tables (about 40 passes over tables of all basis functions, 16 MB each at degree 55) were bound by memory bandwidth; values with gradients cost 13 times as much as values alone. `SymmetricBasis._block_plan` therefore groups the basis functions by total degree (at least `BLOCK_GROUP_ROWS` = 512 rows per group) and the points into batches of about `BLOCK_TABLE_ENTRIES` = 2^16 table entries per group, forms the products of one group and batch in cache, and projects them at once with the rows of the sparse projection that belong to the group (the same entries in the same order, so each output entry is the same sum, bit for bit; a test compares it with the full tables). Stage V builds its Jacobian only for accepted trial steps (rejected trials need only the cost). Measured on one CPU, the rule files byte-identical to main: `tetra_shell_start.py --degree 40 --spacing 0.93 --extra 185` 220 -> 157 s; `--degree 48 --extra 156 --spacing 0.93` 1086 -> 775 s (stage V 154 -> 69 s, A 758 -> 579 s, P2 145 -> 101 s). The sparse projection itself (scipy `csr_matvecs`) is now the largest part.

## Tetrahedron starting weights and orbit reduction

Use Z = ceil(binomial(n+3, 3) / 4) as a comparison count. The number of
free parameters depends on the orbit types. For example, the degree-31
S4 rule has N = Z − 2. At degree 34 the 1982-node A4 rule has N = Z + 39
but only six more parameters than invariant equations. Removing a generic
12-node orbit costs four parameters. At degree 56 the 8494-node A4 rule has
115 spare parameters. Demoting a 12-node orbit to a 6-node orbit and then
to the centroid saves eleven nodes for three parameters.

The degree-29 and degree-31 S4 rules suggest a starting weight proportional
to the square root of the product of all four barycentric coordinates.
Regressing log(weight) on log(product) for individual nodes with minimum
coordinate above 1e-10 gives slopes 0.492 and 0.483. The corresponding
slope for the 8494-node degree-56 rule is 0.479. This scaling also follows
from the surface area element for evenly spaced points in square-root
barycentric coordinates.

In `code/tetra_bcc_s4.py` and `code/tetra_orbit_chain.py`, use
`--shell-weights` to blend the initial weights toward this distribution
at fixed total mass. The blend minimizes the invariant moment residual
along the segment up to 99% of the way to the new weights. With seed
34091 and linear ranking, the first degree-34 deletion reduced its initial
residual norm from 0.05617 to 0.05580 using this option. Both starts
converged to 1970 nodes. At degree 32 the L=14 BCC initial norm fell from
0.27688 to 0.25847, but the blended solve failed to converge in 90 iterations.

For a saved orbit chain with nodes on faces, rerun the chain on its NPY
with `--max-steps 0 --pull-inside 2e-6 --l2 --l2-iter 1` and the same group.
The margin applies to Duffy coordinates. Check the actual barycentric
minimum after L2 descent and run the interval verifier on the exported rule.

For large parameter surpluses use `--order linear --batch 12` to try
removing up to twelve orbits together. The solver combines the individual
nullspace directions to cancel their weights simultaneously. If the solve
fails it halves the batch size, then falls back to single moves within
the `--tries` budget. Check for additional orbits whose weights nearly
vanish. For example, adding `--prune-start 1e-10` to the saved-chain
refinement above removed 24 more nodes at degree 62. The cutoff is an
absolute per-node weight on the reference tetrahedron of volume 1/6.
Always solve and verify again after pruning.

## Automatic search

Once a day, `.github/workflows/auto_search.yml` runs three parallel slots of about 150 minutes each (`workflow_dispatch` allows other values).

Each slot (`tools/auto_search.py`):
- picks a cube degree at random, weighted towards high degrees;
- picks the symmetry group Td or Oh;
- picks the mode: a warm-start large-neighbourhood search from the best atlas rules, or a fresh search;
- runs `code/cubature_search.py`.

If a rule has fewer nodes than every rule of the atlas and of the open automatic pull requests of at least that degree, the slot:
- moves its checkout to the latest `origin/main` (the search runs for hours and main may change its rule format or checks meanwhile) and compares again with the atlas there;
- writes the rule file with `tools/rule_io.py` of that main (it sets the field `symmetry`), minimises the L2 norm of the weights with `tools/minimize_l2.py --write`;
- checks it numerically with `code/cube_cert.py`;
- proves it with `tools/verify_rigorous.py --strict --save` and runs `tools/build_atlas.py --base origin/main`;
- opens a pull request from `ai/auto-cube-nXX-mYYY` if the check prints `OK`.

Settings:
- **Settings → Actions → General → "Allow GitHub Actions to create and approve pull requests"** must be enabled.
- Pull requests opened with the default `GITHUB_TOKEN` do not start the pull-request checks and the preview. With a repository secret `AUTO_SEARCH_TOKEN` (a fine-grained token with *Contents* and *Pull requests* write access to this repository) they do.

The tetrahedron has its own workflow, `.github/workflows/auto_cannonball.yml`, started by hand (`workflow_dispatch`: degree, extra points, number of seeds, minutes, maxfev). Each job (`tools/auto_cannonball.py`):
- runs `code/cannonball_start.py` for one seed: a cannonball packing of ceil(Z(n)) + extra balls, Z(n) = (n+1)(n+2)(n+3)/24, as start, degree continuation with bounded least squares, then node elimination until the budget is used up (a snapshot after every elimination round);
- keeps all results as a workflow artifact;
- takes the smallest exact PI result and, if it has fewer nodes than every tetrahedron rule of the atlas and of the open pull requests `ai/auto-tet-*` of at least that degree, checks it numerically with `code/cubature_atlas.py`, moves its checkout to the latest `origin/main` and compares again, writes the rule file, proves it with `tools/verify_rigorous.py`, runs `tools/build_atlas.py --base origin/main` and opens a pull request from `ai/auto-tet-nXX-mYYY` if the check prints `OK`.

The same settings as above apply.

### Long solves: stage checkpoints

A single solve of `code/cubature_generic.py` (also called by the start programs such as `code/tetra_shell_start.py`) can take longer than a session or job may run; the tetrahedron at degree 63 with 12584 nodes needs more than 2 h and about 7 GB. With the environment variable `CUBATURE_CHECKPOINT=<file.npz>` the solver stores its parameters after stage V, after the first solve of stage A and after each weight of the pull inside (P2). Each stored stage is keyed by a hash of its start parameters, so stages from other starts in the same file are not mixed up. A second run with the same command and the same file skips the stored stages and gives a bit-identical result. Without the variable nothing changes.

## Translations

English is the source. `i18n/de.json` stores, for each key, a hash of the English text it was translated from (`_source`), and `content/de/documentation.html` does the same in its first line. If an English text changes, the build warns that the German one is stale (`--strict` turns this into an error), and the German page shows a notice. After updating the German text, run `python tools/build_atlas.py --sync-hashes`. Russian (`ru`) and Chinese (`zh`) work the same way, but are lenient: missing or outdated texts only warn, the page shows the English text (family names and descriptions exist only in English and German and also show the English text), and `--sync-hashes ru` or `--sync-hashes zh` marks them as current. The pages use the system fonts for Cyrillic and Chinese characters.

The `equal_weights` family (`"equal_weights": true` in its `family.json`) holds rules whose weights are all exactly the volume divided by the number of nodes (Chebyshev-type rules). The build rejects a rule of the family whose weights differ and `tools/prepare_pr_rules.py` skips the L2 weight minimisation (the weights are fixed). The interval proof is the normal one for every rule (weights free); the equality of the weights is checked numerically by the build, like the theoretical weights.

## Checking family membership

Every directory containing `rules/<family>/family.json` also contains a runnable
`check.py`. Run it from any directory. With no arguments it checks all stored
JSON rules of that family. Pass one or more files to check individual candidates,
including files outside the repository. Keep the final atlas filename so the
checker can verify its tag, domain, degree, quality and point count.

```sh
python rules/atlas/asym/equal_weights/check.py
python rules/atlas/asym/equal_weights/check.py rules/literature/1d/interval/sym/equal_weights_1874/CA-C1-03-2-PI-EQW.json
python tools/check_families.py --base origin/main
python tools/check_families.py
```

The third command includes tracked additions and modifications relative to
the base, with renames treated as new files. Pass untracked candidates directly
to their family program. The last command checks the whole collection.
Failures include the file and reason and return a nonzero exit code.
The read-only **Verify atlas rules** job runs the same programs on pull requests
before the pending-proof shortcut and on pushes to main. Manual runs check
all families. The separate interval proof workflow still certifies existence.

### What the checks establish

- The shared atlas loader checks the file format, dimension, membership,
  point count, finite numbers, moment residuals and numerical quality. P means
  all weights are positive. I means all points are in the closed domain within
  the atlas tolerance. N and O denote the respective failures. Duplicate
  coordinates are an error in every family, even if the moments are exact.
- Symmetric families use computed symmetries of weighted nodes. Boundary
  families require a positive quadrature on every facet. Recursive families
  also require the vertices and, in three dimensions, the edge rules.
- Equal weights must agree within the atlas relative tolerance. The moment of
  the constant fixes their sum. Theoretical weights use the normalized density
  of the specified domain. Unsupported densities are rejected.
- The classical interval families check their defining degree, nodes, nesting
  or embedded rules as applicable. Newton–Cotes uses decimal arithmetic and
  Gauss products use the atlas product verification.
- Literature checks require a source, literature origin and an applicable
  domain, with additional tests for published symmetry, size or degree where
  specified. Comparing the data with the publication remains a review task.
- Point-count families check the numerical quality class. The PO checker
  compares against same-degree PI files. The interval PI checker uses the
  Gauss count. These checks cannot establish global minimality in general.

### Adding a family

Define a documented `check(rule)` in its `check.py` and call
`checks.main(__file__, check)` for the CLI. The CI dispatcher calls that same
function after the common numerical checks. Use `checks.require` for failures
so Python optimization flags cannot disable a test. Keep numerical loops in
`tools/family_checks.py` when multiple families can share them.

NumPy is required. Installing Numba enables lazy compilation of the sorted
duplicate scan from 1,024 points and the interval Legendre recurrence from
10,000 point-degree products. Smaller inputs skip compilation. The same Python
functions run when Numba is absent or `NUMBA_DISABLE_JIT=1` is set. No fast
math is used. Dense moment products and least-squares solves use NumPy's
BLAS and LAPACK routines.

### Numba acceleration for searches

Install Numba in the Python environment used to launch the solvers. The full
CI unit suite and scheduled/dispatch search workflows install it before running
search code; the unit suite asserts that compiled nopython signatures are used.
A separate kernel test pass exercises the reference implementations.

```sh
python -m pip install -r requirements-search.txt
python -m unittest discover -s tests -p "test_*numba*.py"
```

The first call compiles each input signature. Later processes reuse the
on-disk cache. Set `CUBATURE_NO_NUMBA=1` before starting Python to use the
reference implementations. Compare timings after warming up each signature.
For small one-off calculations the compilation cost can exceed the saving.

`code/atlas_kernels.py` shares degree-first Legendre tables and derivative
recurrences across solvers. Other kernels evaluate directional derivatives,
simplex and box bases, spherical image forces, orbit sums, point distances
and triangular facet moments. The same tests cover collapsed vertices,
coordinate planes and complex perturbations. Matrix products and decompositions
stay in BLAS and LAPACK. Gauss, Lobatto and Clenshaw–Curtis constructors use
native Arb/LAPACK routines; Newton–Cotes uses exact rational/decimal arithmetic.
Polyquad is native C++ (Eigen). These do not benefit from wrapping native calls
or replacing exact arithmetic with floating-point JIT. Interval enclosures
retain their directed rounding.
Search entry points share these accelerated evaluation paths:

| Search family | Compiled numerical work |
| --- | --- |
| PI / fully symmetric / best symmetric | Legendre and Dubiner tables, gradients and directional jets, symmetry-orbit moment products, point matching and elimination; specialized prism, pyramid, disk, sphere and ball kernels |
| NI / NO / PO | Moment powers, values and derivatives, boundary penalty and Jacobian, pair distances, shared orthogonal bases |
| Boundary collocated / recursive | Triangle/tetrahedron PKD and tensor bases, orbit maps, residual-only and Jacobian assembly (including chunked high-degree evaluation) |
| Equal / theoretical weights | Tensor and simplex fixed-weight moments, complex-step facet bases, spherical and disk moments, orbit-weight derivatives |
| Gauss–Legendre (square/triangle) | Native construction and compiled shared binary64 family checks |
| Interval formulas | Excluded from all search entry points; standalone native/exact constructors retained |
| Polyquad WV | Retired search backend; historical native C++ replay and ordinary validation retained |

CI's required-Numba tests assert nonempty `nopython_signatures` after real
solver/checker calls, so a silent Python fallback cannot pass those tests.
The reference-path tests use the same numerical tolerances with JIT disabled.

Floating-point reductions can differ in the last bits, so iterative solves
can take different paths. All published candidates still need independent checks.

### Examples reference integrals

The exact/reference values for Figures D and E are precomputed in
`site_template/index.html` (`REFERENCE_INTEGRALS`), not evaluated when the page
loads or the function changes. If an example function or domain changes, regenerate
the table offline and review the changed values:

```sh
python tools/precompute_reference_integrals.py --out reference-table.js --update-template site_template/index.html
```

The optional generator needs NumPy with extended-precision `longdouble` (for
example Linux x86-64) and mpmath. It uses 60-digit analytic formulas where
available, cross-checks them by product quadrature, and otherwise increases
extended-precision Gaussian product orders until the values converge. For the
sphere it uses surface measure (4π), and for the ball the radial volume measure
(4π/3). Independent Fourier formulas check round-domain cosine, sine and sinc
references; separated formulas check prism and pyramid cosine and sine. The browser only reads the rounded constants, including the analytic
(`A`) or numerical-reference (`R`) source flag. This one-time generator is
not required in a normal site build.

### Polyhedral sphere literature families

The two polyhedral sphere literature families require an individual integer
`reference` (one of the family's reference IDs) in each rule JSON, in addition
to the existing literature `source` and `origin` metadata. This identifies the
actual publication in Table 1 even when a family has several references. The
ordinary rule schema and interval-proof content hash are unchanged.

`polyhedra_symmetric` admits a weighted orientation-reversing orthogonal
symmetry (inversion, reflection or rotoreflection), in arbitrary orientation.
`polyhedra_nonsymmetric` has no such symmetry; chiral compound rules may still
have proper rotations. The numerical checker `tools/sphere_polyhedra.py`
enumerates orientation-reversing isometries from two reference nodes and
requires a bijection of the entire weighted set. This does not replace the
Atlas symmetry field, whose sphere group is the 48 signed coordinate
permutations, nor relax any moment or interval proof. For example, an
icosahedral rule may have an Atlas symmetry key other than `full` even though
its actual geometric symmetry group is Ih. Describe a published geometric
group in the rule's method or source text; keep the computed Atlas key.

Both families retain only the smallest verified published candidate at each
original exact degree, preferring positive weights for equal counts. Do not
change any published nodes or weights, infer higher degrees from approximate
point sets, or replace existing literature entries in other families.

## Searching for missing rules

The interval is excluded from all `search.py` entry points, including
explicit domain requests. All literature-family search wrappers are disabled.
Standalone formula constructors remain available to reproduce stored rules.
Polyquad WV is retired; its historical rules and replay code remain in the
pre-retirement Git revision, and neither a global nor family search invokes it.

Run `rules/atlas/search.py` to interleave enabled Atlas families by degree.
The Best PI and fully symmetric searches also accept `tesseract` and
`pentatope`. The current native 4D solvers cover degrees through 15 and 16,
respectively; other families do not schedule unsupported 4D searches.
Literature families are not searched; their rules may be used as read-only
starting points.
Only compatible domains and degrees are scheduled. A failed search leaves
the remaining jobs in the queue and gives the command a nonzero exit status.
No numerical search can guarantee a solution for every target: a signed or
exterior family may have no admissible count under the point-saving limit.
The family check is mandatory before publication.

The family entry points use the same domain restrictions. Disabled families
return without scheduling work. Install the numerical search dependencies with
`python -m pip install -r requirements-search.txt`. Existing literature rules
remain independently checked; the search drivers do not generate new ones.

```sh
python rules/atlas/search.py --dry-run
python rules/atlas/search.py --domain tetra --max-degree 11
python code/gauss_rules.py --domain square --orders 11 --out /tmp/gauss-product  # optional export only
python rules/atlas/asym/equal_weights/search.py --dry-run
python rules/atlas/sym/PI/search.py --domain triangle --max-degree 21
python rules/atlas/asym/theoretical_weights/search.py --degree 13
python rules/atlas/asym/PI/search.py --domain ball --degree 12 --tries 6
python rules/atlas/sym/recursive_collocated/search.py
```

- With no filters, visit every supported domain in order of increasing odd
  degree. Fill holes through the current highest degree plus the next odd
  degree, at least through 11 for short or empty series. The list is fixed
  at startup so a successful run can finish. Repeat to extend it.
- `--domain` (also `--gebiet`) restricts the domain. Use `tetra` or
  `tetrahedron`. `--degree` (also `--grad`) selects one exact degree
  including even degrees for free searches. Fixed families store canonical
  odd degrees. `--max-degree` sets an inclusive end for an odd sweep.
  A file of exactly the requested degree is always skipped.
- `--dry-run` lists the plan. `--tries` adjusts the search budget,
  `--seed` sets the random seed and `--timeout` limits each external solver
  in seconds. Internal numerical iterations use their own step limits.
  Use `--author` to record the contributor. Start long runs with low
  priority and one BLAS thread as described in AGENTS.md.
- The initial count scales the median of nearby family counts by the
  dimension of the moment space for this domain. On the sphere that
  dimension is (n+1)².
  Only files in the selected family supply starting nodes and count
  estimates. Empty series use a parameter count. To seed a search, add
  a valid rule to that family. Symmetric sphere searches can extend a
  lower-degree rule by adding an orbit when no higher-degree start exists.
  Prism products need a triangle rule of sufficient degree in the same family. Symmetric solvers select feasible orbits, and fixed grids use
  their exact orders. Signed and exterior searches conservatively require
  savings over the available positive rules.
- From degree 9, equal-weight prism and pyramid searches extrapolate
  recent same-parity counts when possible. The collapsed-angle solver
  increases the count by 10% after a failed fit, up to `--tries` attempts.
  After a success it merges nearby nodes and refits with progressively
  smaller batches down to a single pair. Equal-weight ball searches try
  nearby counts before random restarts. A converged fit with coincident
  nodes gets a small perturbation and a fresh fit with the same checks.
- For odd degrees 9 through 21 the PI ball search first projects
  repelling points from the unit 3-sphere into the ball. Antipodal
  pairs cancel odd moments. After a successful fit the search removes
  low-weight pairs and refits until no tested removal succeeds.
- Small free fits start from neighboring files and seeded starts. The
  final search merges close pairs, tries low-mass and crowded nodes,
  refits and tests a second deletion if necessary. Structured solvers
  remove entire orbits or retry smaller counts. Boundary searches keep
  the prescribed facet nodes. Formula grids stop at their smallest
  admissible order. These searches do not prove global minimality.
- The driver runs the family's `check.py` checks on the serialized proposal
  before publishing it at `<family-directory>/<domain>/<id>.json`. A failed
  search publishes nothing for that degree and returns a nonzero exit
  status after the other jobs. Existing files are preserved. No command
  stages, commits or pushes changes. Review the JSON and submit it in a
  rules-only PR. CI still has to generate the interval proofs.

### Submitting rules while searches are running

Run the following from the searching checkout. Install Git and the GitHub CLI
(`gh`) and authenticate once with `gh auth login`.

```sh
python tools/submit_found_rules.py --dry-run
python tools/submit_found_rules.py
```

The script takes a stable snapshot of all new canonical rule JSONs currently
on disk, excluding literature, proofs, unfinished writes, unrelated files,
files already on remote `main`, files already present in an open PR, and
retired Gauss–Lobatto tensor-product fallbacks (left on disk), and candidates
strictly dominated by a proven compatible rule on remote main (fewer points
for at least the degree, or the same count at higher degree). Best PI and
Best symmetric also compare compatible rules in other families; equal-count
same-degree own improvements remain eligible.
The snapshot is grouped by domain and split into batches of at most ten
rules. Each batch becomes one rules-only commit and PR, named by its newest
eligible rule (by modification time) as `search-<rule-id>` (with a suffix if
necessary). The `--by-domain` option is retained for compatibility; the
same-domain grouping and size limit now apply without it. Newly written rules
after the snapshot belong to the next run. The normal CI is responsible for
validation and proofs. An interrupted submission saved by an older version
is resumed unchanged once, even if it exceeds the new batch limit, to avoid
duplicating a branch or PR that may already have been pushed.

The commit is built on freshly fetched `origin/main` with a separate temporary
Git index. There is no checkout, stash, reset, change to your staged files or
modification of the searching directory. You stay on the same local branch.
The found rules remain uncommitted on disk so other search processes see them.
A local receipt under Git's common directory (`atlas-rule-submissions/receipts.json`)
records submitted paths and PR URLs, and retries an interrupted push/PR
creation on the same branch. It also remembers matching copies already in open
PRs or merged onto remote main. The files are deliberately not put in
`.gitignore`. A path already recorded as submitted is not submitted again,
even if the PR is closed or the local copy changes. A corrected rule should
use a new eligible rule filename rather than resubmitting the old snapshot
accidentally. Only the local submission script is locked, not the searches.

For a previous manual PR, including a closed or superseded one, use
`--remember-pr NUMBER` (repeat for multiple PRs). This records its rule paths
locally before selecting new ones.

By default, existing tracked rules are excluded. Explicitly use
`--include-modified` for intentional replacements of existing rules when their
remote-main version still matches the local HEAD. The script never force-pushes
or merges. The dry run fetches and inspects PRs but creates no commit or PR.

### Interpolation metadata

Optional per-rule metadata: `"interpolation": {"degree": 4, "condition": 12.5}`. Degree is a nonnegative integer, and condition is the finite 2-norm condition number of the interpolation Vandermonde matrix in the declared basis (state the basis in method/provenance). Store both together; omit the object when unknown. This metadata does not alter cubature exactness verification. Interpolation-specific publications can live in `rules/literature/<dim>/<domain>/interpolation/<source_year>/`; their family metadata can declare `filter.geometry: 3`. Recording interpolation metrics on another rule does not assign interpolation purpose. Geometry levels 0/1/2/3/4 represent outside, inside, symmetric, interpolation, boundary-collocated. The UI ordering is cumulative, so interpolating rules may be asymmetric and boundary-collocated rules need not be interpolatory. Round-domain limits hide boundary collocation only.

`tools/add_interpolation.py` computes full-rank degree and condition together with an L2-orthonormal basis. The PR preparation calculates affordable metrics after the final strict proof, invalidating a retained measurement if its nodes move. The independent **Backfill interpolation metrics** workflow applies cached measurements only when the current proved core and node hash match, and measures remaining rules in separate bounded jobs. It creates metadata-only pull requests; unchanged exact base rules retain their matching strict proof. Unavailable high-degree or memory-limited cases remain unmeasured, listed in the workflow report rather than assigned estimated condition numbers.
