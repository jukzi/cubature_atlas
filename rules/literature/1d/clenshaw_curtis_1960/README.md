# Clenshaw–Curtis rules (`clenshaw_curtis`)

| Property | Value |
|---|---|
| **Family ID** | `clenshaw_curtis` |
| **Tag** | `CC` |
| **Role** | `gauss` (fixed reference rules that CI never minimises, rewrites or auto-merges; not part of the Literature column) |
| **Quality** | `PI` (positive weights, nodes in the closed interval) |
| **Domains** | `interval/` (N = 2 and odd N = 3 … 201, degrees 1 … 201) |

The N nodes are cos(πk / (N − 1)), k = 0 … N − 1; the weights integrate the interpolation polynomial. By symmetry a rule with odd N is exact for the degree N. Every degree up to 200 is covered.

```text
python code/lobatto_clenshaw_curtis.py --family clenshaw_curtis         # needs python-flint
python tools/verify_rigorous.py --strict --save rules/literature/1d/clenshaw_curtis_1960/interval/*.json
```
