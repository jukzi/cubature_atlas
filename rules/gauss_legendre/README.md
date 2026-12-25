# Gauss–Legendre and Gauss–Jacobi product rules (`gauss_legendre`)

| Property | Value |
|---|---|
| **Family ID** | `gauss_legendre` |
| **Tag** | `GL` |
| **Role** | `gauss` (like `literature`: fixed reference rules that CI never minimises, rewrites or auto-merges; not part of the Literature column) |
| **Quality** | `PI` (positive weights, all nodes strictly inside) |
| **Domains** | `interval/` (m = 1 … 101, degrees 1 … 201), `square/` and `triangle/` (m = 1 … 76, degrees 1 … 151) |

## Goal

The Gauss rules are computed once and stored, so that nothing in the atlas (build, page, tests) ever computes them again. The m-point Gauss–Legendre rule has the exact degree 2m − 1. The product forms use m points per direction: the tensor product on the square and the cube, and collapsed (Duffy) coordinates with Gauss–Jacobi rules for the weights (1 − t), (1 − t)² on the triangle, the tetrahedron and the pyramid.

## Storage

- `rules/gauss_legendre/{interval,square,triangle}/` – one rule file per m with its interval proof (`tools/gauss_proof.py` through `tools/verify_gauss_rules.py`; the general `tools/verify_rigorous.py` is not used for this family, the workflow runs both).
- `reference_data/gauss_tables.json` – the one-dimensional tables (weights (1 − t)^a, a = 0, 1, 2; m = 1 … 101), with `reference_data/gauss_tables.proof` (`tools/verify_gauss_tables.py`).
- Cube, tetrahedron and pyramid up to degree 101 (up to 132651 nodes, about 150 MB per domain) are not stored as files. `tools/gauss_tables.py` (`product_rule(domain, m)`) multiplies the stored tables; the product is exact degree 2m − 1 and can be checked with `tools/gauss_proof.py`.

## Proof

The exact rule is a theorem; the proof shows that the stored doubles are within about 1e-15 of it: sign changes of the Jacobi polynomial in exact rational arithmetic bracket every node, the weights are enclosed from `2^(a+1) / ((1 − t²) P'(t)²)` with Szegő's bound for the derivative of P', and products and coordinate maps are enclosed with outward rounded float intervals.

## Reproduce

```text
python code/gauss_rules.py --tables      # once, needs python-flint
python code/gauss_rules.py --all
python tools/verify_gauss_tables.py --save
python tools/verify_gauss_rules.py --save
```
