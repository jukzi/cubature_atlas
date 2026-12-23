# Cubature Atlas

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24037245.svg)](https://doi.org/10.5281/zenodo.24037245)

**How few points do you need to integrate a polynomial exactly?** The Cubature Atlas collects the answers for triangle, square, tetrahedron, cube and square pyramid for many degrees. Every rule comes with a computer-assisted proof.

**→ Explore it on the website: <https://jukzi.github.io/cubature_atlas/>** (interactive viewer, tables, charts, downloads)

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

In one dimension the answer has been known since Gauss. On triangles, squares, tetrahedra and cubes it is a hard, mostly open search problem, and the published tables stop at moderate degrees.

## What makes this atlas different

**Proven, not just computed.** Floating-point searches can be wrong in the last digits, or worse. Here every rule is checked with interval arithmetic: the proof shows that an *exact* rule, with positive weights and with its nodes where the file says they are, exists within about 10<sup>-10</sup> of the stored numbers (`tools/verify_rigorous.py`). A rule without such a proof is not accepted.

**Compare with published rules and proven bounds.** The [Atlas website](https://jukzi.github.io/cubature_atlas/) shows the current rules by domain and degree alongside literature results, proven lower bounds and the counting value Z. GitHub Actions rebuilds the tables and charts from the repository data.

The **counting value Z** estimates the number of nodes from the number of moment equations and unknowns. On the square and cube it also accounts for the reduction available from central symmetry.

### Sometimes the best rule steps outside

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme_outside_dark.png">
  <img align="right" width="230" src="assets/readme_outside_light.png" alt="The degree-8 square rule with 15 nodes; one node lies just outside the square.">
</picture>

Allowing nodes **outside** the domain (quality *PO*) can save nodes. The degree-8 square rule on the right uses 15 nodes, one outside the square. With all nodes in the closed square, 16 nodes are necessary and sufficient. The [exact lower-bound computation](code/check_square8_boxes.py) uses the degree-9 moment equations to exclude every 15-node candidate supported in the square. Rules with exterior nodes require an integrand defined at those nodes.

<br clear="right">

## Use a rule

Every rule is a small JSON file; each row of `nodes` contains the coordinates followed by its weight (`[x, w]`, `[x, y, w]` or `[x, y, z, w]`). The website offers each one as a download (and all of them as a ZIP).

```python
import json, math

rule = json.load(open("rules/minimal_pointcount_for_degree_n_PI/triangle/CA-T2-20-78-PI-MPC.json"))
f = lambda x, y: math.exp(x) * math.cos(y)
approx = sum(w * f(x, y) for x, y, w in rule["nodes"])
print(approx)   # 0.668254268891508..., error about 4e-15 with 78 points
```

Domains: interval [−1,1], triangle (0,0),(1,0),(0,1), square [−1,1]<sup>2</sup>, tetrahedron (0,0,0),(1,0,0),(0,1,0),(0,0,1), cube [−1,1]<sup>3</sup>, square pyramid (0 ≤ z ≤ 1 and |x|, |y| ≤ 1−z). The weights sum to the volume.

## Open questions

The [atlas tables](https://jukzi.github.io/cubature_atlas/) highlight selected open questions and show how the stored rules compare with the proven bounds. Ideas, better rules and proofs are welcome.

## How it was made

> **AI-generated.** The search, the computations, the proofs, the code and the texts were produced by an AI (Claude, Anthropic), commissioned and directed by Dr. rer. nat. Jörg Kubitz (Dipl.-Math.).

The rules come from numerical searches: symmetric orbit searches, node elimination from larger rules, cannonball-packing starts, and combinations of these (see [code/README.md](code/README.md)). Their results are accepted only after the interval proof. The website and the per-rule pages are generated from the rule files on every change.

## Contributing

Pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) describes the workflow; [DEVELOPMENT.md](DEVELOPMENT.md) describes the rule files, the families, the checks and proofs, the automatic searches and the translations; [literature.md](literature.md) lists the literature used and tried. [SEARCH_PROMPT.md](SEARCH_PROMPT.md) is a prompt for AI agents that search for better rules.

## Citing

Please cite the atlas with its DOI and the rule by its id, e.g.

> Jörg Kubitz: *Cubature Atlas: best known quadrature and cubature rules with positive weights*. Zenodo. https://doi.org/10.5281/zenodo.24037245, rule CA-T2-13-35-PI-MPC.

The DOI 10.5281/zenodo.24037245 always resolves to the latest version. To cite one exact version, use its version DOI from Zenodo (v1.0.0: [10.5281/zenodo.24037246](https://doi.org/10.5281/zenodo.24037246)). See `CITATION.cff`. Rules taken from the literature must be cited with their original publication (given in the rule file and in `family.json`).

## License

Copyright © 2026 Jörg Kubitz. The Cubature Atlas (rules, data, texts, website and code) is licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), see `LICENSE`. You may use, share and adapt it for any purpose, including commercially, as long as you give appropriate credit (see *Citing*) and indicate if changes were made.

Exception: the rules in the literature families (every directory under `rules/` whose `family.json` has `"role": "literature"`, including `witherden_vincent_2015`, `jaskowiec_sukumar_2020`, `jaskowiec_sukumar_2020_nonsym`, `chuluunbaatar_2022`, `diallo_worku_2026`, `pinkse_2026`, `festa_sommariva_2012`, `omelyan_solovyan_2006`, `worku_hicken_zingg_2024`, `wandzura_xiao_2003`, `xiao_gimbutas_2010`, `albrecht_collatz_1958`) are reproduced from the cited publications for comparison and are not covered by this license; their original terms apply.

Exception: the standalone unrestricted Witherden–Vincent Python solver (`code/polyquad_wv_free.py`) and its explicitly GPL-marked tests are licensed separately under GPL-3.0-or-later as an adaptation of PyFR/Polyquad. See [the full GPL license](code/polyquad_wv_free.COPYING) and [documentation](code/POLYQUAD_WV_FREE.md). The independently operating Atlas JSON adapter and other Atlas material retain their existing license.

The optional C++ Polyquad cache builder (`code/build_polyquad_wv_cache.py`), its embedded patch and generated C++ adapter are licensed under [GPL-3.0-or-later](https://www.gnu.org/licenses/gpl-3.0.html), not CC BY 4.0. See [the build instructions](code/POLYQUAD_WV_CACHE.md).
