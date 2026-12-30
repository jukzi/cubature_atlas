# Compact cubature on the spherical shell

Domain as in the Atlas: inner radius 1/2, outer 1, unit volume density.

## Literature audited

- D. Mustard, *Numerical integration over the n-dimensional spherical shell*, Math. Comp. 18 (1964), 578–589; existing q=3/8 and q=7/64 are already transcribed in the Atlas under `mustard_1964`. No duplicate import.
- W. H. Peirce, [Numerical Integration Over the Spherical Shell](https://www.jstor.org/stable/i308519), MTAC 11 (1957), original spherical-product scheme, exact through 4m+3. This is a regular product formula and not an additional compact record; product families should be calculated on demand. See the [subsequent author's discussion](https://assets-eu.researchsquare.com/files/rs-7318924/v1_covered_027f22eb-a3b1-4a97-a895-22b9e3107e69.pdf#page=10) for the radial moments and up to 8(m+1)^3 evaluations.
- [Ismatullaev (2025)](https://doi.org/10.29229/uzmj.2025-3-9): the title and keywords mention shells, but §1–3 constructs 2D coordinate-axis symmetric formulas, including derivative-valued formulas at the origin. These are not verified node/weight rules for the 3D shell with a hole.
- Stroud's compilation and the [Burkardt code index](https://people.math.sc.edu/Burkardt/c_src/stroud/stroud.html) list the spherical shell; the explicit Mustard source is already represented.

## Atlas improvements, not claimed as published formulas

The product limitation can be removed for exact signed-permutation orbits on coordinate axes, edge diagonals and body diagonals. Invariant polynomial equations are written in the squared coordinate and one weight per orbit; rational normalized shell moments differ from unit-ball moments by (1 - R^(degree+3))/(1 - R^3). A Krawczyk test on these independent equations certifies a nearby fully symmetric rule with positive weights and strictly interior radii. All exact decimal sign/permutation images and orbit weights must match. Existing product verification remains available.

| Degree | Literature | New | Structure |
|---:|---:|---:|---|
| 3 | 8 | 6 | axis |
| 5 | — | 14 | axis + body diagonal |
| 7 | 64 | 32 | two axis radii + edge diagonal + body diagonal |

Degree 3 uses the octahedron at the RMS radius. Degree 5 and 7 use the bounded invariant solver and direct Newton polishing (seed 42+degree). Degree 5 tried 8 and 12 nodes; degree 7 tried 20,26 and 28 from these structures without success. A separate 30-node trial (axis + a 24-point (a,a,b) orbit, 32 starts) had best scaled residual 5.45e-2. No claim of global minimality.

Local strict tests: normalized residual bounds 8.50e-17, 1.83e-16 and 1.07e-16; distances 1.53e-15, 3.03e-14 and 2.82e-13. CI proofs for the submitted rules remain required.
