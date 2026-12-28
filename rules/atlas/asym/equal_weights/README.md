# Equal-weight rules

Every node of a rule carries the same weight, the volume of the domain divided by the number of nodes.
Only the node positions are unknown in the search. Such rules are used for averages and for sampling.

Equal weights are expensive. On the interval real nodes exist with N close to the degree only up to degree 9; for higher degrees N grows roughly with the square of the degree. On the triangle the rules found here need roughly two to four times as many nodes as the best rules with free weights.

`code/equal_weights_search.py` finds the rules:
- interval: symmetric nodes, Levenberg-Marquardt on the even Legendre moments, random starts with a fixed seed;
- triangle: D3 or C3 orbits, start from the lattice of the centroids of the m^2 sub-triangles, whole orbits are removed one at a time while the system stays solvable.

The interval proof (`tools/verify_rigorous.py`) is the normal one with free weights; the build checks numerically that the stored weights are equal.
