# Cubature Atlas

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25865396.svg)](https://doi.org/10.5281/zenodo.25865396)

**How few points do you need to integrate a polynomial exactly?** The Cubature Atlas collects compact, rigorously verified quadrature and cubature rules for bounded domains and Gaussian-weighted Euclidean spaces in 1D–4D.

**→ Start here: <https://jukzi.github.io/cubature_atlas/>** — explore, compare and download rules.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme_gallery_dark.png">
  <img src="assets/readme_gallery_light.png" alt="Cubature nodes on a triangle, square, tetrahedron and cube. Marker area is proportional to the weight.">
</picture>

## The idea

A cubature rule approximates an integral by a weighted sum:

∫ f(x) dx ≈ w₁ f(x₁) + w₂ f(x₂) + … + w_N f(x_N)

A rule of **degree p** integrates every polynomial up to degree p exactly. Fewer nodes mean less work, particularly in finite-element methods and numerical simulations.

<p align="center">
  <img src="assets/figure_a_interval_gauss_n2.gif" width="560" alt="The 2-point Gauss–Legendre rule integrates every cubic exactly.">
</p>

- Compare published and newly found rules by node count, degree, symmetry and weight quality.
- Every stored rule has a matching rigorous interval-arithmetic proof.
- Explore embedded rules, interpolation, boundary collocation, equal weights and theoretical weights.

## Citing

Cite Jörg Kubitz, *Cubature Atlas: verified quadrature and cubature rules for 1D–4D domains*, Zenodo, and the rule ID. For an exact snapshot, use the version DOI from [CITATION.cff](CITATION.cff). Cite imported rules with their original publications.

**AI-assisted:** 

Directed by Dr. rer. nat. Jörg Kubitz (Dipl.-Math.).

## License

CC BY 4.0. Published literature rules and their exact copies retain their original terms and attribution.
