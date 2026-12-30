# Boundary-collocated rules

Volume quadrature includes nodes that also carry an exact quadrature on each boundary facet. Volume and facet weights at a shared node can differ.

**Requirements:** Exact for every polynomial of total degree at most the stated degree. All weights are positive, nodes lie in the closed region, and the weighted volume rule has full symmetry. On each facet its nodes admit strictly positive quadrature weights, exact to degree n for squares, cubes and tesseracts and $2\lfloor(n+1)/2\rfloor$ for triangles, tetrahedra and pentatopes. On the hyperball, the boundary nodes carry a positive rule of degree n on the unit 3-sphere. On the cylinder (both end disks and the side surface) and the cone (base disk and lateral surface) the facet degree is n, and full symmetry means D2 about the axis, on the cylinder together with the mirror z to -z.

**Useful for:** Diagonal-E summation-by-parts operators and nodal spectral-element or discontinuous Galerkin methods: boundary traces can be evaluated directly at volume nodes, without volume-to-face interpolation.
