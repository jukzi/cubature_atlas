# Prism search notes

- Equal weights, degree 21: angular farthest-orbit densification, 2280 nodes (0.0181 residual), 3240 and 4200 timed out; scaled row-space fits at 6120 and 8040 stalled at 0.253 and 0.169. Allocate integer full D3h orbit copies proportional to the source rule mass instead, then jitter and refit with ordered barycentric gaps (`code/prism_equal_mass_search.py`); 6513 distinct interior nodes, nearest-orbit removal yielded 6495.
