# Cubature Atlas

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24037245.svg)](https://doi.org/10.5281/zenodo.24037245)

**How few points do you need to integrate a polynomial exactly?** The Cubature Atlas collects compact quadrature and cubature rules across standard 1D to 4D domains — from the interval, triangle, square, disk, sphere and torus to the tetrahedron, cube, pyramid, prism, cone, cylinder, spherical shell, ball, hypersphere, tesseract, pentatope and hyperball — alongside published literature rules and computer-assisted proofs.

**→ Start here: <https://jukzi.github.io/cubature_atlas/>** (illustrated introduction, filterable table of the best available rules across all domains, interactive viewer, charts and downloads)

Browse the [quadrature and cubature bibliography](https://jukzi.github.io/cubature_literatur/) for publications and source links.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme_gallery_dark.png">
  <img src="assets/readme_gallery_light.png" alt="Four rules of the atlas: triangle degree 20 with 78 nodes, square degree 20 with 77 nodes, tetrahedron degree 12 with 116 nodes, cube degree 12 with 114 nodes. Marker area proportional to the weight.">
</picture>

## The idea in one picture

A cubature rule replaces an integral by a weighted sum over a few points:

∫ f(x) dx ≈ w₁ f(x₁) + w₂ f(x₂) + … + w_N f(x_N)

A rule of **degree n** gets this exactly right for every polynomial up to degree n. Fewer points means less work every time the rule is used, which is why finite-element codes, simulations and numerical libraries care about rules that are as small as possible.

<p align="center">
  <a href="https://jukzi.github.io/cubature_atlas/"><img src="assets/figure_a_interval_gauss_n2.gif" width="560" alt="The 2-point Gauss–Legendre rule integrates every cubic exactly: a randomly changing cubic is shown with its area, and two bars (width = weight, height = value at the node) always have the same total area."></a>
  <br>
  <sub>Two points are enough for every cubic on an interval: the bars (width = weight, height = value at the node) always enclose the same area as the curve.</sub>
</p>

In one dimension the answer has been known since Gauss. In higher dimensions it is a hard, mostly open search problem, and the published tables stop at moderate degrees.

## What makes this atlas different

**Proven, not just computed.** Floating-point searches can be wrong in the last digits, or worse. Here every stored rule is checked with interval arithmetic: the proof shows that an *exact* rule with the declared quality (such as positive or signed weights and interior or exterior nodes) and its nodes where the file says they are exists within a rigorous error bound of the stored numbers (`tools/verify_rigorous.py`). A rule without such a proof is not accepted.

**Compare with published rules and proven bounds.** The [Atlas website](https://jukzi.github.io/cubature_atlas/) shows the current rules by domain, degree and quality filters (interior/exterior, symmetry, embedded cubature, interpolation, boundary collocation, positive/equal/theoretical/signed weights) alongside literature results, proven lower bounds and the counting value Z. GitHub Actions rebuilds the tables and charts from the repository data.

The **counting value Z** estimates the number of nodes from the number of moment equations and unknowns. On domains with symmetry or fixed-weight constraints, the filter-adjusted reference estimates account for the corresponding degrees of freedom.

### Sometimes the best rule steps outside

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme_outside_dark.png">
  <img align="right" width="230" src="assets/readme_outside_light.png" alt="The degree-8 square rule with 15 nodes; one node lies just outside the square.">
</picture>

Allowing nodes **outside** the domain (quality *PO*) can save nodes. The degree-8 square rule on the right uses 15 nodes, one outside the square. With all nodes in the closed square, 16 nodes are necessary and sufficient. The [exact lower-bound computation](code/check_square8_boxes.py) uses the degree-9 moment equations to exclude every 15-node candidate supported in the square. Rules with exterior nodes require an integrand defined at those nodes.

<br clear="right">

## Use a rule

Every rule is a JSON file; each row of `nodes` contains the coordinates followed by its weight (`[x, w]`, `[x, y, w]`, `[x, y, z, w]` or `[x₁, x₂, x₃, x₄, w]`). The website offers each rule as a direct download as well as domain/family archives. If you clone this repository directly, a shallow or blobless clone (`git clone --depth=1` or `--filter=blob:none`) is recommended because the repository contains a large collection of rule files.

```python
import json, math

rule = json.load(open("rules/atlas/asym/PI/triangle/CA-T2-20-78-PI-MPC.json"))
f = lambda x, y: math.exp(x) * math.cos(y)
approx = sum(w * f(x, y) for x, y, w in rule["nodes"])
print(approx)   # 0.668254268891508..., error about 4e-15 with 78 points
```

**Domains:**
- **1D:** interval [−1, 1]; line ℝ with the weight e<sup>−x<sup>2</sup></sup> in the integral
- **2D:** triangle (0,0),(1,0),(0,1); square [−1, 1]<sup>2</sup>; unit disk x<sup>2</sup> + y<sup>2</sup> ≤ 1; unit sphere surface x<sup>2</sup> + y<sup>2</sup> + z<sup>2</sup> = 1; torus surface (√(x<sup>2</sup> + y<sup>2</sup>) − 2)<sup>2</sup> + z<sup>2</sup> = 1; plane ℝ<sup>2</sup> with the weight e<sup>−r<sup>2</sup></sup>
- **3D:** tetrahedron (0,0,0),(1,0,0),(0,1,0),(0,0,1); cube [−1, 1]<sup>3</sup>; square pyramid 0 ≤ z ≤ 1, |x|, |y| ≤ 1 − z; triangular prism (triangle × [−1, 1]); unit ball x<sup>2</sup> + y<sup>2</sup> + z<sup>2</sup> ≤ 1; spherical shell 1/2 ≤ √(x<sup>2</sup> + y<sup>2</sup> + z<sup>2</sup>) ≤ 1; unit cylinder x<sup>2</sup> + y<sup>2</sup> ≤ 1, |z| ≤ 1; unit cone √(x<sup>2</sup> + y<sup>2</sup>) ≤ z ≤ 1; unit hypersphere surface x<sub>1</sub><sup>2</sup> + x<sub>2</sub><sup>2</sup> + x<sub>3</sub><sup>2</sup> + x<sub>4</sub><sup>2</sup> = 1; space ℝ<sup>3</sup> with the weight e<sup>−r<sup>2</sup></sup>
- **4D:** tesseract [−1, 1]<sup>4</sup>; pentatope (4-simplex x<sub>i</sub> ≥ 0, ∑ x<sub>i</sub> ≤ 1); unit hyperball x<sub>1</sub><sup>2</sup> + x<sub>2</sub><sup>2</sup> + x<sub>3</sub><sup>2</sup> + x<sub>4</sub><sup>2</sup> ≤ 1; hyperspace ℝ<sup>4</sup> with the weight e<sup>−r<sup>2</sup></sup>

The weights sum to the domain's volume (or surface area on the sphere, torus and hypersphere). On the four unbounded domains ℝ, ℝ<sup>2</sup>, ℝ<sup>3</sup>, ℝ<sup>4</sup> the weight e<sup>−r<sup>2</sup></sup> belongs to the integral, so the weights sum to π<sup>d/2</sup>; they have no boundary, so every node counts as inside. Folders: `line_gauss`, `plane_gauss`, `space_gauss`, `hyperspace_gauss`, IDs `E1` to `E4`; see `docs/gauss_weight_domains.md`.

## Open questions

The [atlas tables](https://jukzi.github.io/cubature_atlas/) highlight selected open questions and show how the stored rules compare with the proven bounds. Ideas, better rules and proofs are welcome.

## How it was made

> **AI-generated.** The search, the computations, the proofs, the code and the texts were developed using AI assistants (Anthropic Claude and OpenAI), commissioned and directed by Dr. rer. nat. Jörg Kubitz (Dipl.-Math.).

The rules come from numerical searches (symmetric orbit searches, node elimination from larger rules, cannonball-packing starts and combinations of these; see [code/README.md](code/README.md)) or from eligible literature rules with the original source retained. Every stored rule is accepted only after the interval proof. The website and the per-rule pages are generated from the rule files on every change.

## Contributing

Pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) describes the workflow; [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) describes the rule files, the families, the checks and proofs, the automatic searches and the translations; [literature.md](literature.md) lists the literature used and tried. [docs/SEARCH_PROMPT.md](docs/SEARCH_PROMPT.md) is a prompt for AI agents that search for better rules, with domain and solver notes in [docs/](docs/).

## Citing

Please cite the atlas with its DOI and the rule by its id, e.g.

> Jörg Kubitz: *Cubature Atlas: verified quadrature and cubature rules for 1D–4D domains*. Zenodo. https://doi.org/10.5281/zenodo.24037245, rule CA-T2-13-35-PI-MPC.

The DOI 10.5281/zenodo.24037245 always resolves to the latest version. To cite one exact version, use its version DOI from Zenodo (v1.0.0: [10.5281/zenodo.24037246](https://doi.org/10.5281/zenodo.24037246); v1.1.0: [10.5281/zenodo.24039414](https://doi.org/10.5281/zenodo.24039414)). See `CITATION.cff`. Rules taken from the literature must be cited with their original publication (given in the rule file and in `family.json`).

## License

Copyright © 2026 Jörg Kubitz. The Cubature Atlas (rules, data, texts, website and code) is licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), see `LICENSE`. You may use, share and adapt it for any purpose, including commercially, as long as you give appropriate credit (see *Citing*) and indicate if changes were made.

Exception: the rules in the literature families (every directory under `rules/` whose `family.json` has `"role": "literature"`) are reproduced from the cited publications for comparison and are not covered by this license; their original terms apply. Exact copies of these published rules in other families retain the same source attribution and original terms.

