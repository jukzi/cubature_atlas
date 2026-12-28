# Clenshaw–Curtis rules

Quadrature on the interval at equally spaced angles, giving cosine-spaced nodes.

**Requirements:** The N nodes are $\cos(\pi k/(N-1))$, for k = 0,…,N−1, including both endpoints. Interpolatory weights are positive; the degree is N for odd N and N−1 for even N.

**Useful for:** Smooth functions, Chebyshev interpolation and adaptive integration with reusable nodes when N−1 is doubled.

## References

- C. W. Clenshaw, A. R. Curtis. A method for numerical integration on an automatic computer. Numerische Mathematik 2 (1960), 197–205. [Publication](https://doi.org/10.1007/BF01386223).
