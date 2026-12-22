# Polyquad rule family

This family is intended for cubature rules generated with [LMSD-KULeuven/polyquad](https://github.com/LMSD-KULeuven/polyquad), based on:

C. Langlois, T. van Putten, H. Bériot and E. Deckers, *Frugal numerical integration scheme for polytopal domains*, Engineering with Computers (2024), [DOI: 10.1007/s00366-024-02080-1](https://doi.org/10.1007/s00366-024-02080-1).

## Scope

- Family id: `polyquad`; tag: `PQ`; role: `own`.
- Quality is **not fixed** at family level. Polyquad evaluates polytopal integrals using points in a bounding box; nodes can lie outside the polytope. Each exported rule must be classified as PI, PO, NI or NO from its actual nodes and weights.
- No symmetry constraint is imposed.
- Polyquad is a **generator**, not a static published table of rules. This directory registers the family; it does not assert that any generated rules have already been validated or proven.

## Generating rules

Install the upstream package in a compatible Python environment (see its README):

```sh
pip install polyquad
```

For each supported atlas domain and polynomial degree, construct the exact reference geometry and invoke `polyquad.get_quadrature_2d(degree, verts, face, mapping=True)` or `polyquad.get_quadrature_3d(degree, verts, faces, mapping=True)` as appropriate. Confirm the returned points are in the atlas reference coordinates; do **not** clip exterior nodes, alter weights to force positivity, or assume a fixed quality.

Export every candidate as `rules/polyquad/<domain>/CA-<domain-code>-<degree>-<node-count>-<quality>-PQ.json` with at least 15 significant digits, source and method attribution, and enough generation details to reproduce it. Check weight sums against the domain volume and all monomial moments up to the claimed degree (atlas numerical tolerance: 1e-11 per volume). Use `python tools/build_atlas.py --base origin/main --changed --numerical-only` for debugging.

Every rule must also pass the atlas's rigorous interval proof before it can be published as proven. Follow `AGENTS.md` and `CONTRIBUTING.md`: submit solver/generator code separately first, and submit rule JSON in a later rule-only PR so CI can generate proofs. In particular, floating-point agreement is **not** a proof.

## Licensing and attribution

The upstream polyquad repository has its own LICENSE. Review it before copying upstream implementation code. This family metadata describes the method and does not vendor upstream source code or claim ownership of the method.
