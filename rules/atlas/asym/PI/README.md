# Best positive-interior rules (PI)

These rules aim to integrate polynomials using as few function evaluations as possible, without leaving the integration region.

**Requirements:** Exact for every polynomial of total degree at most the stated degree. Every weight is strictly positive and every node lies in the closed region, including its boundary. No particular symmetry is required. The smallest known eligible point count is preferred; it need not be a proven minimum.

**Useful for:** Finite element integration, numerical integration of expensive functions, and problems where the function is defined only inside the region. Positive weights avoid cancellation and preserve non-negativity.
