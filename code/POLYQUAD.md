# Polyquad candidate generator

Run from the repository root with a Python environment supported by
[polyquad](https://github.com/LMSD-KULeuven/polyquad):

```sh
python -m pip install numpy polyquad
python code/generate_polyquad.py triangle 2 --out /tmp/polyquad-triangle.json
python code/generate_polyquad.py cube 2 --out /tmp/polyquad-cube.json
```

The generator calls the upstream `get_quadrature_2d` or
`get_quadrature_3d` API on the atlas's reference triangle, square,
tetrahedron or cube. It checks every monomial of total degree up to the
requested degree against analytic reference-domain moments. The maximum
absolute moment error, divided by domain volume, must not exceed
`--tolerance` (default `1e-11`). Failure aborts without writing a rule.

Coordinates and weights are exported as combined rows via
`tools/rule_io.py`. The output is marked `proposed`, with per-rule
PI/PO/NI/NO classification; no clipping or positivity adjustment is
performed. The generator does **not** assert symmetry, minimal node
count, high-precision accuracy, or a rigorous interval proof.

For rule submissions, run the generator, inspect the candidate and
submit **only** the generated JSON in a separate rule-only PR. The
atlas CI will independently validate and attempt a rigorous proof.
A floating-point residual is not a certificate. See
`rules/polyquad/README.md` and `AGENTS.md`.

Method: C. Langlois, T. van Putten, H. Bériot and E. Deckers,
*Frugal numerical integration scheme for polytopal domains*,
Engineering with Computers (2024),
https://doi.org/10.1007/s00366-024-02080-1.
