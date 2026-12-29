# libMesh nodal quadratures (2025)

Positive finite-element nodal formulas for interpolation-based diagonal mass matrices. The nodes are finite-element interpolation points, with positive weights and full geometric symmetry. Their complete polynomial quadrature degree can be lower than the reconstruction degree.

The pyramid reference-element formula includes the apex and is not suitable for mapped integrands whose inverse Jacobian is undefined there.

Source: [libMesh v1.8.4 release](https://github.com/libMesh/libmesh/releases/tag/v1.8.4), published 6 October 2025; [nodal quadrature definitions](https://github.com/libMesh/libmesh/blob/v1.8.4/src/quadrature/quadrature_nodal_3D.C) and [trapezoidal pyramid rule](https://github.com/libMesh/libmesh/blob/v1.8.4/src/quadrature/quadrature_trap_3D.C).
