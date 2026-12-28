# Gauss–Legendre and Gauss–Jacobi product rules (`gauss_legendre`)

| Property | Value |
|---|---|
| **Family ID** | `gauss_legendre` |
| **Tag** | `GL` |
| **Role** | `gauss` (like `literature`: fixed reference rules that CI never minimises, rewrites or auto-merges; not part of the Literature column) |
| **Quality** | `PI` (positive weights, all nodes strictly inside) |
| **Domains** | `interval/` (m = 1 … 101, degrees 1 … 201), `square/` and `triangle/` (m = 1 … 76, degrees 1 … 151) |

## Goal

The Gauss rules are computed once and stored, as the reference for the atlas. The m-point Gauss–Legendre rule has the exact degree 2m − 1. The product forms use m points per direction: the tensor product on the square and the cube, and collapsed (Duffy) coordinates with Gauss–Jacobi rules for the weights (1 − t), (1 − t)² on the triangle, the tetrahedron and the pyramid.

## Storage

Rule files `rules/literature/2d/gauss_legendre_1814/{interval,square,triangle}/`, one per m, each with its interval proof (`tools/gauss_proof.py` through `tools/verify_gauss_rules.py`; the general `tools/verify_rigorous.py` is not used for this family, the workflow runs both). The page builds the Gauss products of all domains in the browser from the interval rules stored here; the Gauss–Jacobi rules are computed there (`gaussJacobi` in `site_template/index.html`; a test compares the results with the stored rules). Cube, tetrahedron and pyramid are not stored (up to 132651 nodes per rule); `tools/gauss_proof.py` (`product_rule`) builds and proves them if needed.

## Proof

The exact rule is a theorem; the proof shows that the stored doubles are within about 1e-15 of it: sign changes of the Jacobi polynomial in exact rational arithmetic bracket every node, the weights are enclosed from `2^(a+1) / ((1 − t²) P'(t)²)` with Szegő's bound for the derivative of P', and products and coordinate maps are enclosed with outward rounded float intervals.

## Reproduce

```text
python code/gauss_rules.py --all         # needs python-flint
python tools/verify_gauss_rules.py --save
```
