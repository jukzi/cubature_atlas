# Gauss–Kronrod quadrature rules (`gauss_kronrod`)

## Goal

The `gauss_kronrod` family provides A. S. Kronrod's optimal $(2m+1)$-point extensions $K_{2m+1}$ of the $m$-point Gauss–Legendre rule $G_m$ on the interval $[-1, 1]$.

In adaptive one-dimensional numerical integration, an ordinary $m$-point Gauss–Legendre rule $G_m$ (exact to polynomial degree $2m - 1$) offers no built-in error estimate because doubling $m$ reuses almost none of the previous function evaluations. Kronrod's construction keeps all $m$ Gauss–Legendre nodes $x_1 < \dots < x_m$ (the roots of the Legendre polynomial $P_m$) and inserts $m + 1$ new nodes $y_1 < \dots < y_{m+1}$ chosen as the zeros of the Stieltjes polynomial $E_{m+1}$ of degree $m + 1$, defined by the orthogonality conditions

$$\int_{-1}^{1} P_m(x) \, E_{m+1}(x) \, x^k \, dx = 0, \qquad k = 0, 1, \dots, m.$$

For the uniform (Legendre) weight on $[-1, 1]$:

- All $m + 1$ new nodes are real, simple, strictly interior to $(-1, 1)$, and strictly interlace the $m$ Gauss–Legendre nodes:
  $$-1 < y_1 < x_1 < y_2 < x_2 < \dots < y_m < x_m < y_{m+1} < 1.$$
- All $2m + 1$ weights are strictly positive (quality `PI`, full reflection symmetry about $0$, with $0$ always a node).
- The resulting $(2m+1)$-point rule $K_{2m+1}$ has exact polynomial degree $3m + 1$ for even $m$ and, by reflection symmetry, $3m + 2$ for odd $m$ (compactly $3m + 1 + (m \bmod 2)$).
- Evaluating the integrand once at the $2m + 1$ Kronrod nodes immediately yields both $K_{2m+1}(f)$ and the embedded lower-order estimate $G_m(f)$, giving an a posteriori error indicator $|K_{2m+1}(f) - G_m(f)|$ at no extra function evaluations.

Note the relationship to `patterson_1968`: Patterson's sequence starts from $G_1$ (midpoint) and repeatedly applies Kronrod's Stieltjes extension, so $K_3$ ($m = 1$, degree 5, coinciding with $G_3$) and $K_7$ ($m = 3$, degree 11) match the 3- and 7-point Patterson rules, whereas from 15 points onward Patterson extends $K_7$ while Gauss–Kronrod $K_{15}$ extends $G_7$.

## Origin

- A. S. Kronrod: *Integration with control of accuracy*. Dokl. Akad. Nauk SSSR 154(2) (1964), 283–286. (<https://www.mathnet.ru/eng/dan29027>)
- A. S. Kronrod: *Nodes and weights of quadrature formulas. Sixteen-place tables*. Consultants Bureau, New York (1965) (authorized translation from the Russian edition, Nauka, Moscow, 1964).
- D. P. Laurie: *Calculation of Gauss-Kronrod quadrature rules*. Math. Comp. 66(219) (1997), 1133–1145. (<https://doi.org/10.1090/S0025-5718-97-00861-2>)

## Stored rules

The family includes 16 rules on `interval` covering $m \in \{1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50\}$ ($3$ to $101$ nodes, exact degrees $5$ to $151$), including all six classic QUADPACK pairs ($G_7/K_{15}$, $G_{10}/K_{21}$, $G_{15}/K_{31}$, $G_{20}/K_{41}$, $G_{25}/K_{51}$, $G_{30}/K_{61}$):

| Base $G_m$ | Rule $K_{2m+1}$ | Exact degree | Rule ID |
|---:|---:|---:|---|
| 1 | 3 | 5 | `CA-C1-05-3-PI-GK` |
| 2 | 5 | 7 | `CA-C1-07-5-PI-GK` |
| 3 | 7 | 11 | `CA-C1-11-7-PI-GK` |
| 4 | 9 | 13 | `CA-C1-13-9-PI-GK` |
| 5 | 11 | 17 | `CA-C1-17-11-PI-GK` |
| 6 | 13 | 19 | `CA-C1-19-13-PI-GK` |
| 7 | 15 | 23 | `CA-C1-23-15-PI-GK` |
| 8 | 17 | 25 | `CA-C1-25-17-PI-GK` |
| 10 | 21 | 31 | `CA-C1-31-21-PI-GK` |
| 12 | 25 | 37 | `CA-C1-37-25-PI-GK` |
| 15 | 31 | 47 | `CA-C1-47-31-PI-GK` |
| 20 | 41 | 61 | `CA-C1-61-41-PI-GK` |
| 25 | 51 | 77 | `CA-C1-77-51-PI-GK` |
| 30 | 61 | 91 | `CA-C1-91-61-PI-GK` |
| 40 | 81 | 121 | `CA-C1-121-81-PI-GK` |
| 50 | 101 | 151 | `CA-C1-151-101-PI-GK` |

## Reproduction

All rules are generated deterministically from the defining orthogonality conditions in 1000-bit ball arithmetic (`python-flint`) and rounded to IEEE 754 double precision:

```bash
python code/gauss_kronrod_rules.py --out rules/literature/1d/gauss_kronrod_1964/interval
```

Custom base orders $m$ can be generated with `--orders`, e.g. `--orders 7,10,15,20,25,30`. The unit tests in `tests/test_gauss_kronrod.py` independently cross-check every rule against Laurie's (1997) Jacobi–Kronrod recurrence and verify embedded Gauss–Legendre nodes, interlacing, exact degree $d$, and non-exactness at degree $d + 1$.
