# Closed Newton–Cotes rules

The interval family uses the trapezoidal rule and the symmetric odd node counts
from 3 to 201 on [-1, 1], plus samples with 251, 383, 501, 751, 767 and 769 nodes. The degree is 1 for the trapezoidal rule and N for
odd N. Weights can be negative starting at N = 9 (quality NI).

Run `python tools/newton_cotes.py` with mpmath installed to generate one
`interval/<id>.json` per rule. The generator integrates the Lagrange basis
using fractions and records weights with at least 110 significant digits. The higher orders use extra digits to allow for cancellation of alternating weights. Each file stores the decimal coordinates
and weights as JSON numbers in increasing coordinate order.

Run `python tools/verify_rigorous.py --strict rules/literature/1d/newton_cotes_1722/interval/*.json`
to verify the rules without writing files. The proofer checks each monomial
moment of the rational witness by clearing denominators. For a stored pair
(x, w) and witness (a, v), the error in the degree k Legendre term is at most
|w − v| + |v| k² |x − a| by Markov's inequality on [-1, 1]. The sum of
these rational radii divided by two bounds the normalized residual.
The proof also checks the weight signs, endpoints and distance to the witness.
The browser evaluates examples directly from the nodes and weights.
