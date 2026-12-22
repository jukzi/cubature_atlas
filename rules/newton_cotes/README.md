# Closed Newton–Cotes rules

View and Examples use the trapezoidal rule and the symmetric odd node counts
from 3 to 201 on [-1, 1]. The degree is 1 for the trapezoidal rule and N for
odd N. Weights can be negative starting at N = 9.

Run `python tools/newton_cotes.py` with mpmath installed to regenerate
`interval/rules.jsonl`. Each line contains one rule. The pairs in `nodes`
are decimal strings in increasing coordinate order. The generator integrates
the Lagrange basis using fractions and evaluates the example sums with 110
decimal digits before rounding the final sums to binary64.

These examples are separate from the interval-proven atlas catalogue.
The build checks the decimal weights against polynomial moments on the
exact grid and packs the symmetric half for the viewer.
