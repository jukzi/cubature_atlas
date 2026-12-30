# Domains with the weight e^(−r²): line_gauss, plane_gauss, space_gauss, hyperspace_gauss

The whole space ℝ, ℝ², ℝ³ and ℝ⁴ with the weight function e^(−r²) = e^(−(x₁²+…+x_d²)) **in the integral**: a rule approximates
∫ f(x) e^(−|x|²) dx. The weight belongs to the integral, not to the rule; the weights of a rule add up to π^(d/2).
Do not confuse the domains with Gauss rules: Gauss–Hermite rules are only the optimal rules of the 1D case.

| Folder | ID | Dimension | Volume |
|---|---|---|---|
| `line_gauss` | `E1` | 1 | √π |
| `plane_gauss` | `E2` | 2 | π |
| `space_gauss` | `E3` | 3 | π^(3/2) |
| `hyperspace_gauss` | `E4` | 4 | π² |

## Conventions

- Moments: ∫ x^a e^(−|x|²) dx = ∏ Γ((aᵢ+1)/2) for all-even exponents, otherwise 0. The residual of the build is measured relative to this
  value, so that the large high-degree moments do not hide errors.
- There is no boundary: every node is inside (`I`), quality is `PI` or `NI`. Boundary-collocated families do not exist.
- Symmetry: the full group is the group of signed permutations, as for interval, ball and hyperball. For the plane the groups are
  those of the disk (`c<k>`, `d<k>`; even dihedral groups count as best symmetric); `tools/atlas_symmetry.py` (`LIKE`).
- Proof: `tools/gauss_weight_proof.py` proves by an orbit-reduced Krawczyk test (python-flint) that a solution of the moment equations
  lies within the stated distance of the stored rule. It uses the orthonormal Hermite basis, because the monomials are far too
  ill-conditioned for Gauss–Hermite rules with more than 30 points. The dispatch is in `tools/verify_rigorous.py`.
- Website: the figures show the nodes divided by their largest coordinate (frame ±1), always in Cartesian coordinates;
  size by weight is switched off. Products of Gauss–Hermite rules are the reference rules of the plane, space and hyperspace
  (computed in the browser, not stored).
- Examples tab: five test functions with exact reference integrals (`tools/precompute_reference_integrals.py`,
  `gauss_weight_references`).

## Literature families

- `gauss_hermite_1952` (`GH`, `line_gauss`): Gauss–Hermite rules with 1 to 100 points (degree 2m−1), 60 digits,
  `code/import_gauss_hermite.py`. Zeros tabulated by Salzer, Zucker and Capuano (1952).
- `vanzandt_gaussian_2019` (`VZG`, planes 2 to 4): rules of the problem E_n^{r²} of Van Zandt (ETNA 51, 2019), 32 digits,
  `code/import_vanzandt_gaussian.py quad.txt` (`quad.txt` is the ancillary file of arXiv:1712.07309).
