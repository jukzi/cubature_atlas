# Recursively boundary-collocated rules

The boundary-collocation requirement continues down through the faces and edges, all the way to vertices.

**Requirements:** Exact for every polynomial of total degree at most the stated degree. The volume rule is fully symmetric with positive weights and nodes in the closed region. Each facet admits a positive exact rule at the boundary-collocated facet degree (n on boxes, $2\lfloor(n+1)/2\rfloor$ on simplices). All vertices are nodes; in three dimensions the edges of every face admit positive rules of degree $2\lfloor(d+1)/2\rfloor-1$, where d is the facet degree. In four dimensions the cubic or tetrahedral facets must themselves satisfy recursive boundary collocation.

**Useful for:** High-order finite element and summation-by-parts discretizations where face, edge and vertex values must be shared directly. The extra conditions can require more nodes.
