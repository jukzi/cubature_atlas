# Cubature Atlas

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24037245.svg)](https://doi.org/10.5281/zenodo.24037245)

**How few points do you need to integrate a polynomial exactly?** The Cubature Atlas collects compact, rigorously verified quadrature and cubature rules for bounded domains and Gaussian-weighted Euclidean spaces in 1D–4D.

**→ Start here: <https://jukzi.github.io/cubature_atlas/>** — explore, compare and download rules.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme_gallery_dark.png">
  <img src="assets/readme_gallery_light.png" alt="Cubature nodes on a triangle, square, tetrahedron and cube. Marker area is proportional to the weight.">
</picture>

## The idea

A cubature rule approximates an integral by a weighted sum:

∫ f(x) dx ≈ w₁ f(x₁) + w₂ f(x₂) + … + w_N f(x_N)

A rule of **degree n** integrates every polynomial up to degree n exactly. Fewer nodes mean less work, particularly in finite-element methods and numerical simulations.

<p align="center">
  <img src="assets/figure_a_interval_gauss_n2.gif" width="560" alt="The 2-point Gauss–Legendre rule integrates every cubic exactly.">
</p>

- Compare published and newly found rules by node count, degree, symmetry and weight quality.
- Every stored rule has a matching rigorous interval-arithmetic proof.
- Explore embedded rules, interpolation, boundary collocation, equal weights and theoretical weights.

## Use a rule

Each JSON rule contains a list of nodes, with the weight as the last coordinate. For example:

```python
import json, math

rule = json.load(open("rules/atlas/asym/PI/triangle/CA-T2-20-78-PI-MPC.json"))
f = lambda x, y: math.exp(x) * math.cos(y)
approx = sum(w * f(x, y) for x, y, w in rule["nodes"])
print(approx)
```

The website explains the integration domains, filters and rule construction. For development, see [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Citing

Cite Jörg Kubitz, *Cubature Atlas: verified quadrature and cubature rules for 1D–4D domains*, Zenodo, and the rule ID. For an exact snapshot, use the version DOI from [CITATION.cff](CITATION.cff). Cite imported rules with their original publications.

**AI-assisted:** developed using Anthropic Claude and OpenAI, commissioned and directed by Dr. rer. nat. Jörg Kubitz (Dipl.-Math.).

## License

CC BY 4.0. Published literature rules and their exact copies retain their original terms and attribution.
