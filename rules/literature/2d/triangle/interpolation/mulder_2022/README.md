# Mulder mass-lumped interpolation (2022)

Positive, symmetric quadrature at the nodes of enriched triangular Lagrange finite elements. Useful for efficient mass lumping in explicit time-stepping methods for wave equations. The interpolation space includes bubble functions, allowing positive weights without losing spatial accuracy; the Atlas interpolation degree and condition describe the largest complete polynomial space supported by the nodes.

**Reference:** W. A. Mulder: *More Continuous Mass-Lumped Triangular Finite Elements*, Journal of Scientific Computing 92 (2022), 38. [DOI](https://doi.org/10.1007/s10915-022-01890-z). [Numerical table (FIAT)](https://github.com/firedrakeproject/fiat/blob/20a8dd320058843c57290cc5f35f3af6985681b6/FIAT/quadrature_schemes.py).
