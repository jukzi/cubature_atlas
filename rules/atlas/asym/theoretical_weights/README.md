# Theoretical-weight rules

The node positions determine their weights through a prescribed density. This expresses the expected local contribution of a node without independent adjustable weights.

**Requirements:** Exact for every polynomial of total degree at most the stated degree. All nodes lie in the closed region and all weights are positive. For region measure V, $w_i=V\rho(x_i)/\sum_j\rho(x_j)$. No particular symmetry is required.

| Geometry | Density $\rho$ |
|---|---|
| Interval, square, cube, tesseract | $\prod_k\sqrt{1-x_k^2}$ |
| Triangle, tetrahedron, pentatope | $\sqrt{\prod_i\lambda_i}$ (barycentric coordinates) |
| Prism | Triangle density times $\sqrt{1-z^2}$ |
| Pyramid | $\sqrt{z((1-z)^2-x^2)((1-z)^2-y^2)}$ |
| Disk, ball, hyperball | $\sqrt{1-r^2}$ |
| Shell | $\sqrt{(1-r)(r-1/2)}$ |
| Cylinder | $\sqrt{(1-r^2)(1-z^2)}$ (radial $r^2=x^2+y^2$) |
| Cone | $\sqrt{(z^2-r^2)(1-z)}$ (radial $r^2=x^2+y^2$) |
| Sphere, hypersphere and torus | $1$ |

**Useful for:** Quadrature with geometrically prescribed weights, comparison of node distributions, and understanding the cost of fixing weights rather than choosing them freely.
