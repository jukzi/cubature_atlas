# Spherical shell and torus: orbit search (30 December 2026)

- `code/orbit_domain_search.py` tries all symmetry groups and orbit compositions by increasing node count; proofs in `tools/orbit_domain_proof.py` (any finite group of signed permutations for the shell, any dihedral/flip group of the torus).
- Equal weights: the constant equation holds by construction and is left out of the proof.
- Theoretical weights: the build treats both domains as constant density (same as equal weights); no separate family searched.
- Torus PI degree 8: a 48-node candidate (group of order 6) is too ill-conditioned for the stored-residual tolerance (9e-11).
