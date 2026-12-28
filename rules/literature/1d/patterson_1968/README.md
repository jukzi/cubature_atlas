# Patterson (`patterson_1968`)

| Property | Value |
|---|---|
| **Family ID** | `patterson_1968` |
| **Tag** | `PA` |
| **Role** | `literature` (joins the Literature comparison column on the website) |
| **Quality** | `PI` (positive weights, all nodes in the closed domain) |
| **Symmetry** | `full` (reflection symmetry `x <-> -x` on `[-1, 1]`) |
| **Domains** | `interval/` |

## Goal

Reproduces Patterson's nested positive-interior (`PI`) quadrature sequence on the interval `[-1, 1]`, where each rule contains all nodes of every preceding rule in the sequence. Literature rules must be cited with their original publication; they are not covered by the atlas's CC BY 4.0 license (original terms apply).

## Origin

- **Citation** (Atlas reference `[34]`): T. N. L. Patterson: *The optimum addition of points to quadrature formulae*. Math. Comp. 22 (1968), 847–856. DOI: <https://doi.org/10.1090/S0025-5718-68-99866-9>
- **Construction**: Starting from the 1-point midpoint rule (`x = 0`, `m = 1`), each step extends an `m`-node rule (zeros of polynomial `p`) by `m + 1` new nodes that are the zeros of the Stieltjes polynomial `q` of degree `m + 1` satisfying:

  ```text
  integral_{-1}^{1} p(x) q(x) x^k dx = 0,   k = 0, ..., m.
  ```

  The union has `2m + 1` nodes and integrates polynomials up to degree `3m + 2` exactly.
- **Coverage**: `interval/` rules with 1, 3, 7, 15, 31, 63, 127, 255, and 511 nodes (degrees 1, 5, 11, 23, 47, 95, 191, 383, and 767; 9 rules). The 1-point (midpoint) and 3-point (Gauss–Legendre) rules begin the sequence; Patterson (1968) tabulates the 7- to 127-node rules (degrees 11–191), and the 255- and 511-node rules continue the same construction.

## Generating and Reproducing Rules

All 9 rules are recomputed from the defining orthogonality conditions in 1500-bit ball arithmetic (`python-flint`) and rounded to double precision (nothing is tuned) using `code/patterson_rules.py`:

```bash
python code/patterson_rules.py --out rules/literature/1d/patterson_1968/interval --max-nodes 511
```

Rules are stored as:

```text
rules/literature/1d/patterson_1968/interval/CA-C1-<degree:02d>-<points>-PI-PA.json
```

Rule files follow the JSON schema in [DEVELOPMENT.md](../../../../DEVELOPMENT.md#rule-files) (`origin: "literature"`, `quality: "PI"`, `symmetry: "full"`, with `reproduce` pointing to `code/patterson_rules.py`). To verify and prove:

```bash
python tools/build_atlas.py --check
python tools/verify_rigorous.py --strict --save rules/literature/1d/patterson_1968/interval/*.json
```
