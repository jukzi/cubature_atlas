# Gauss–Legendre and Gauss–Jacobi product rules (`gauss_legendre`)

| Property | Value |
|---|---|
| **Family ID** | `gauss_legendre` |
| **Tag** | `GL` |
| **Role** | `gauss` (like `literature`: fixed reference rules that CI never minimises, rewrites or auto-merges; not part of the Literature column) |
| **Quality** | `PI` (positive weights, all nodes strictly inside) |
| **Domains** | `interval/` only |

## Goal

The one-dimensional Gauss rules are computed once and stored as the reference for the atlas. The m-point Gauss–Legendre rule has the exact degree 2m − 1. The product forms use m points per direction: the tensor product on the square and the cube, and collapsed (Duffy) coordinates with Gauss–Jacobi rules for the weights (1 − t), (1 − t)² on the triangle, the tetrahedron and the pyramid.

## Storage

Only rule files in rules/literature/1d/gauss_legendre_1814/interval/ are stored, each with its existing interval proof. The page constructs the Gauss products from these interval rules and computes the required Gauss–Jacobi rules on demand. No multidimensional product files are saved in the Atlas; tools/gauss_proof.py (product_rule) remains available for independent numerical construction and proofs.

## Proof

The exact rule is a theorem; the proof shows that the stored doubles are within about 1e-15 of it: sign changes of the Jacobi polynomial in exact rational arithmetic bracket every node, the weights are enclosed from `2^(a+1) / ((1 − t²) P'(t)²)` with Szegő's bound for the derivative of P', and products and coordinate maps are enclosed with outward rounded float intervals.

## Reproduce

```text
python code/gauss_rules.py --all         # needs python-flint
python tools/verify_gauss_rules.py --save
```
