# Theoretical-weight rules (`theoretical_weights`)

| Property | Value |
|---|---|
| **Family ID** | `theoretical_weights` |
| **Tag** | `TW` |
| **Role** | `own` (CI never minimises the weights of this family: they are fixed by the nodes) |
| **Quality** | `PI` (positive weights, all nodes inside) |
| **Domains** | `interval`, `square`, `triangle`, `cube`, `tetra` and `pyramid` |

## Definition of the weight

The weights are not unknowns. For the nodes x_1 … x_N of the rule the weight is

    w_i = W · ρ(x_i) / Σ_j ρ(x_j),    W = volume of the domain (sum of the weights),

with the density ρ of nodes spread evenly in angle coordinates (the same as `theoWeight` in the node pop-up of the page):

| Domain | ρ(x) |
|---|---|
| interval, square, cube | Π_k √(1 − x_k²)   (x_k = cos θ_k) |
| triangle, tetrahedron | √(Π_i λ_i)   (λ_i = u_i², u on the unit sphere) |
| pyramid (0 ≤ z ≤ 1, \|x\|, \|y\| ≤ 1−z) | √(z (1−z) ((1−z)² − x²) ((1−z)² − y²)) |

The pyramid density is the volume of the cell of evenly spread angles in the collapsed coordinates x = (1−z)cos a, y = (1−z)cos b, z = (1−cos c)/2, namely (1−z)² sin a sin b sin c (Jörg chose this "sphere sector" definition for the pyramid; the factor (1−z)² of the Duffy map cancels against the square roots).

The sum in the denominator runs over the nodes of the rule itself, which removes the boundary offset of the continuous mean (Gauss–Legendre: spacing π/(N+½), not π/N). Only the nodes are unknown, so the moment equations have fewer unknowns than the free-weight rules of the atlas: the rules need more nodes (interval: N = degree for even and degree − 1 for odd degrees against ⌈(degree+1)/2⌉ for Gauss; triangle: about 1.4 Z). Only degrees that no higher degree with at most as many nodes covers are stored.

## Checks

`tools/build_atlas.py` requires |w_i − W ρ(x_i)/Σρ| ≤ 1e-13 · max w for every rule of the family (`theoretical_weight_deviation`). `tools/prepare_pr_rules.py` does not run `tools/minimize_l2.py` on this family.

## What the interval proof says

`tools/verify_rigorous.py` proves the existence of an exact rule of the stored degree (free nodes and weights, the usual symmetry-reduced Krawczyk test) within a distance of about 1e-15 of the stored numbers. It does **not** prove that the weights of that exact rule follow the formula: that is checked numerically on the stored numbers (above), and the exact rule differs from them by at most the proven distance. A proof that fixes the weights by the formula would need its own system with only the nodes as unknowns.

## Reproduce

```text
python code/theoretical_weights.py --domain interval --degrees 1-31 --out rules/theoretical_weights/interval
python code/theoretical_weights.py --domain triangle --degrees 2-14 --out rules/theoretical_weights/triangle
```

Interval: symmetric nodes ±cos θ_j in the angles θ_j, Levenberg–Marquardt from equal angles (deterministic). Triangle: C3 symmetric orbits in sphere angles from the ring start of `code/triangle_ring_start.py` scaled to N nodes, N increased from Z until a solve converges.
