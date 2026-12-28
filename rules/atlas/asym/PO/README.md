# Best positive-exterior rules (PO)

Allowing evaluation points outside the integration region can reduce the number of nodes while retaining positive weights.

**Requirements:** Exact for every polynomial of total degree at most the stated degree. All weights are strictly positive; at least one node lies strictly outside the closed region. A rule must use fewer nodes than the corresponding best PI rule. Symmetry is optional.

**Useful for:** Integrands defined smoothly beyond the region, when fewer evaluations matter. Not suitable when the function is undefined or has singularities at exterior nodes.
