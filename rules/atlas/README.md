# Atlas-generated cubature rules

Rule families keep their stable logical identifiers and tags in the JSON
metadata. Physical storage separates unrestricted searches from full-symmetry
searches. A rule in an unrestricted family can still happen to be symmetric;
symmetry is not a requirement there.

| Directory relative to this folder | Logical family |
|---|---|
| sym/boundary_collocated | boundary_collocated |
| sym/recursive_collocated | boundary_collocated_recursive |
| sym/PI | minimal_fully_symmetric |
| asym/equal_weights | equal_weights |
| asym/theoretical_weights | theoretical_weights |
| asym/PI | minimal_pointcount_for_degree_n_PI |
| asym/PO | minimal_pointcount_for_degree_n_PO |
| asym/NI | minimal_pointcount_for_degree_n_NI |
| asym/NO | minimal_pointcount_for_degree_n_NO |

The stored 1D rules remain in rules/literature/1d. Use tools/rule_paths.py
to resolve family directories, domain directories and historical path aliases;
never infer a logical family ID from a directory basename such as PI.

## Retired Polyquad WV family

The [pre-retirement checkout](https://github.com/jukzi/cubature_atlas/tree/2aa215a019117ab6c2579337ce67e684f214953f/rules/polyquad_wv)
contains all 255 original rules and their exact proof files, along with the
historical generator. The audit retained 28 genuinely beneficial source
rules in 37 destination-rule/proof pairs (9 Best PI, 28 Best symmetric).
227 source rules were redundant. All 37 retained numeric cores and proof
verdicts are unchanged; provenance names the original source and revision.
Polyquad WV is no longer an active family or search backend.

The full per-source comparison, including the dominating rule for omitted
variants, is in [polyquad-retirement.csv](polyquad-retirement.csv). The CSV
uses the historical logical-family paths for the pinned baseline.
