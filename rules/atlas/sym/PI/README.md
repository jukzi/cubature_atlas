# Best Fully Symmetric Rules (`minimal_fully_symmetric`)

| Property | Value |
|---|---|
| **Family ID** | `minimal_fully_symmetric` |
| **Tag** | `MSYM` |
| **Role** | `own` (atlas family shown as its own selectable type on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` required and enforced by `tools/build_atlas.py` |
| **Domains** | `triangle/`, `square/`, `tetra/`, `cube/`, `pyramid/`, `prism/`, `sphere/`, `ball/` (`interval` is disallowed; use Gauss–Legendre) |

## Goal

This family stores the smallest eligible positive-interior (`PI`) cubature rules with full domain symmetry (including reflections), whether found by direct numerical search, by removing full-symmetry orbits from compatible warm starts, or taken from the literature with the original author and source retained. These rules still have to preserve polynomial exactness, `PI` quality, and the full symmetry group used by the atlas for the domain.

`tools/build_atlas.py` verifies `"full"` symmetry directly from the weighted nodes and rejects `interval/` rules.

On the square pyramid, a full orbit contains one node on the central axis, four on the horizontal coordinate axes or diagonals away from the centre, or eight in general position. All nodes in an orbit have the same height and weight.

## Origin

Eligible literature rules retain their original author and source. For rules found by the atlas search, one method uses compatible full-symmetry starting rules (and full-symmetry solves of `code/cubature_generic.py` and `code/moment_ladder.py`) with full-symmetry orbit elimination in `code/minimal_sym_elim.py`:

1. Decomposes the starting rule into full-symmetry orbits via `code/cubature_generic.py`.
2. Ranks removable orbits using the scaled moment-Jacobian nullspace (scaling each weight-square-root column by `0.5 * v_i` so `-1` cancels the orbit weight to first order).
3. Performs simultaneous batch orbit removals when the parameter surplus is large, falling back to single-orbit removal and weight-continuation homotopy when direct drops stall.
4. Pulls nodes strictly inside the domain, polishes with minimum-norm Gauss–Newton, and checks full symmetry and all monomial residuals.

## Generating and Reproducing Rules

Each rule found by the atlas stores its replay command and seed in the JSON `reproduce` field (chaining the starting rule's command when derived from an existing rule). Primary command in `code/minimal_sym_elim.py` (see [code/README.md](../../../../code/README.md)):

```bash
OPENBLAS_NUM_THREADS=1 python code/minimal_sym_elim.py <start_rule.json> --degree <D> --out <DIR> [--order efficiency|linear|size] [--seed 0] [--tries 12] [--batch 16] [--homotopy 6]
```

where `<start_rule.json>` is a stored compatible rule, for example `rules/atlas/sym/PI/<domain>/`. Pyramid rules come from `code/pyramid_elim.py --group C4v --moves axis` instead; their start rules are from the archived Polyquad WV pyramid rules (see Atlas README) and `rules/literature/3d/diallo_worku_2026/pyramid/`. Some rules in this family are also produced directly by `code/cubature_generic.py` (with `--symmetry full`) or `code/moment_ladder.py`.

### File Layout and Verification

Place each rule in its domain subdirectory as:

```text
rules/atlas/sym/PI/<domain>/CA-<domain_code>-<degree:02d>-<points>-PI-MSYM[-a].json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) with `family: "minimal_fully_symmetric"`, `quality: "PI"`, and `symmetry: "full"`. Propose only the rule JSON in a pull request; CI performs the numerical check, L2 weight minimization, and interval proof (`tools/verify_rigorous.py --strict`). To check locally:

```bash
python tools/build_atlas.py --base origin/main --changed --numerical-only
```

For the prism, start with a fully symmetric triangle rule times a
Gauss–Legendre rule and reduce under the twelve symmetries of the prism
using `code/prism_full_reduce.py`. For the sphere and ball use the
48 signed coordinate permutations and `code/low_degree_orbits.py`.
An unchanged starting rule is retained if no orbit can be reduced.

The retired `fully_symmetric` family (SYM) is no longer searched, published or counted separately. Its historical exact rules, proofs and replay inputs are preserved in [the pre-consolidation revision](https://github.com/jukzi/cubature_atlas/tree/9866147f5494dcb832a2e3290818e6aca39c4ee9/rules/fully_symmetric). Use that revision for old replay commands that name removed SYM files; new commands use MSYM.
