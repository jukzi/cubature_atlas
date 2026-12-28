# Gauss–Lobatto rules (`gauss_lobatto`)

| Property | Value |
|---|---|
| **Family ID** | `gauss_lobatto` |
| **Tag** | `LOB` |
| **Role** | `gauss` (fixed reference rules that CI never minimises, rewrites or auto-merges; not part of the Literature column) |
| **Quality** | `PI` (positive weights, nodes in the closed interval) |
| **Domains** | `interval/` (N = 2 … 102, degrees 1 … 201) |

The N-point Gauss–Lobatto rule contains both end points; the inner nodes are the zeros of the derivative of the Legendre polynomial of degree N − 1. It is exact for the degree 2N − 3. Every degree up to 200 is covered.

```text
python code/lobatto_clenshaw_curtis.py --family gauss_lobatto         # needs python-flint
python tools/verify_rigorous.py --strict --save rules/literature/1d/gauss_lobatto_1852/interval/*.json
```
