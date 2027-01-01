# Cubature Atlas

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25865396.svg)](https://doi.org/10.5281/zenodo.25865396)

**How few points do you need to integrate a polynomial exactly?** The Cubature Atlas collects compact, rigorously verified quadrature and cubature rules for bounded domains and Gaussian-weighted Euclidean spaces in 1D–4D.

**This repository builds the website: <https://jukzi.github.io/cubature_atlas/>** 
- Find and compare published and newly found rules by node count, degree, symmetry and weight quality.
- Every stored rule was rigorous proofen with interval-arithmetic.
- Explore embedded rules, interpolation, boundary collocation, equal weights and theoretical weights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme_gallery_dark.png">
  <img src="assets/readme_gallery_light.png" alt="Cubature nodes on a triangle, square, tetrahedron and cube. Marker area is proportional to the weight.">
</picture>

## The idea

A cubature rule approximates an integral by a weighted sum of function evaluations at special nodes x_i with weights w_i for i=1 to N:

∫ f(x) dx ≈ w₁ f(x₁) + w₂ f(x₂) + … + w_N f(x_N)

A rule of **degree p** integrates every polynomial up to degree p exactly - with only N evaluations. Fewer nodes mean less work, particularly usefull in finite-element methods and numerical simulations.

<p align="center">
  <img src="assets/figure_a_interval_gauss_n2.gif" width="560" alt="The 2-point Gauss–Legendre rule integrates every cubic exactly.">
</p>

## Citing

Cite Jörg Kubitz, *Cubature Atlas*. For an exact snapshot, use the version DOI from [CITATION.cff](CITATION.cff). Cite literature rules with their original publications.

## AI-assisted

Directed by Dr. rer. nat. Jörg Kubitz (Dipl.-Math.).

## License

CC BY 4.0. *Published literature rules and their exact copies retain their original terms and attribution*.
