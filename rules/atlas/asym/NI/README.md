# Best negative-weight interior rules (NI)

Signed weights can permit more compact formulas than those restricted to positive weights.

**Requirements:** Exact for every polynomial of total degree at most the stated degree. At least one weight is strictly negative, and all nodes lie in the closed integration region. Symmetry is optional. The goal is to reduce the point count relative to positive-weight rules.

**Useful for:** Expensive integrands that cannot be evaluated outside the region, and for investigating lower bounds on node counts. Cancellation can amplify evaluation errors and does not preserve non-negativity.
