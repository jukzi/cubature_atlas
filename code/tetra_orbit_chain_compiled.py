#!/usr/bin/env python3
"""Run tetrahedral orbit elimination with the shared compiled simplex basis.

The generic simplex basis and the tetrahedron orbit solver use the same
homogeneous Dubiner polynomials in opposite barycentric orders. Reverse the
coordinates and multi-indices, undo the probability-measure normalization,
and apply the Cartesian derivative chain rule. The original solver's
invariant projection, orbit maps, LM and candidate tests stay unchanged.
Requires Numba for acceleration; the shared Python reference path still works.
"""
import numpy as np
from cubature_generic import SimplexBasis
import tetra_orbit_chain as tc


class CompiledTetraBasis(tc.AnalyticTetraBasis):
    def __init__(self, degree):
        super().__init__(degree)
        self.generic = SimplexBasis(3, degree)
        index = {t: i for i, t in enumerate(self.generic.multi_indices)}
        self.order = np.array([index[tuple(reversed(t))] for t in self.idx])
        self.scale = 1.0 / self.generic.normalization_factors[self.order]

    @staticmethod
    def map_points(points):
        # The generic basis runs from barycentric u0 toward u3. The older
        # tetrahedral basis runs z, y, x, b0, so reverse that coordinate order.
        return np.c_[points[:, 1], points[:, 0], 1 - points.sum(1)]

    def raw_values(self, points):
        vals = self.generic.evaluate_values(self.map_points(points))
        return vals[self.order].T * self.scale

    def raw_basis(self, points):
        vals, grad = self.generic.evaluate_values_and_gradients(self.map_points(points))
        values = vals[self.order].T * self.scale
        d0 = grad[0, self.order].T * self.scale
        d1 = grad[1, self.order].T * self.scale
        d2 = grad[2, self.order].T * self.scale
        # New Cartesian (a,b,c)=(y,x,1-x-y-z); chain rule in original x,y,z.
        return values, [d1 - d2, d0 - d2, -d2]


def main():
    original = tc.AnalyticTetraBasis
    try:
        tc.AnalyticTetraBasis = CompiledTetraBasis
        tc.main()
    finally:
        tc.AnalyticTetraBasis = original


if __name__ == "__main__":
    main()
