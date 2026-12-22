# Polyquad candidate generator

Run from the repository root with a Python environment supported by
[polyquad](https://github.com/LMSD-KULeuven/polyquad):

```sh
python -m pip install "polyquad==1.2.6" "numpy==1.26.0" "scipy==1.16.3" "numba==0.68.1"
python code/generate_polyquad.py triangle 2 --out /tmp/polyquad-triangle.json
python code/generate_polyquad.py cube 2 --out /tmp/polyquad-cube.json
```

The generator calls the upstream `get_quadrature_2d` or
`get_quadrature_3d` API on the atlas's reference triangle, square,
tetrahedron (`tetra`), cube or square pyramid. It checks every monomial of total degree up to the
requested degree (positive integer) against analytic reference-domain moments.
The reference geometries use ordered integer arrays for 3D faces; the
pyramid base is split into two coplanar triangles. The maximum
absolute moment error, divided by domain volume, must not exceed
`--tolerance` (default `1e-11`). Failure aborts without writing a rule.

Coordinates and weights are exported as combined rows via
`tools/rule_io.py`. The output is marked `proposed`, with per-rule
PI/PO/NI/NO classification; no clipping or positivity adjustment is
performed. Rows with absolute weight at most 1e-14 times the domain
volume are numerical zeros and are dropped before rechecking every
moment and classifying the rule. The exporter computes the Atlas symmetry key but does **not** assert minimal node
count, high-precision accuracy, or a rigorous interval proof.

For rule submissions, run the generator, inspect the candidate and
submit **only** the generated JSON in a separate rule-only PR. The
atlas CI will independently validate and attempt a rigorous proof.
A floating-point residual is not a certificate. See
`rules/polyquad/README.md` and `AGENTS.md`.

Method: C. Langlois, T. van Putten, H. Bériot and E. Deckers,
*Frugal numerical integration scheme for polytopal domains*,
Engineering with Computers 41 (2025), 1211–1224 (online 2024),
https://doi.org/10.1007/s00366-024-02080-1.

## Higher-degree weight refinement

The upstream moment solve in monomials can have small monomial residuals
but much larger residuals in the basis used by the rigorous checker.
For such candidates, use `--polish-legendre`:

```sh
python code/generate_polyquad.py triangle 20 --polish-legendre
```

This retains the Cartesian grid points and QR-selected nodes from Polyquad
and re-solves only the weights using products of Legendre polynomials
mapped to the bounding box. Analytic targets come from exact integrals
(of shifted Legendre polynomials for simplex coordinates and pyramid z).
The method and reproduction command in the JSON record the refinement.
No verifier tolerance is changed. Higher-degree runs are constrained by
the dense upstream Vandermonde matrix: M = binomial(n+d,d) rows and
(n+1)^d columns; a single float64 array takes 8 M (n+1)^d bytes.

For degrees where the upstream monomial QR no longer selects a stable
node set, `--legendre-qr` implements the same bounding-box grid and
column-pivoted QR approach with an orthonormal Legendre-product
Vandermonde. This is a **variant**, not the output of the unmodified
upstream library; its different selection of nodes is recorded in the
method field. It computes the weight moments in the Legendre basis.
The `--max-matrix-mib` limit (default 3072) rejects a dense input
Vandermonde larger than that many MiB before allocation. The other
matrices and the rigorous verifier require additional memory.
