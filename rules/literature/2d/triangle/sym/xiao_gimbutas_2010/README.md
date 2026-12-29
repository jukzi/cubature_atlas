# Xiao–Gimbutas rules

Efficient positive-interior cubature formulas with small node counts in several dimensions.

**Requirements:** Positive weights, nodes in the closed integration region, and polynomial exactness through the stated degree. The symmetry varies by formula. Alternative node sets of the same degree and node count have a letter suffix, not a separate literature family.

**Useful for:** High-order numerical integration and finite element assembly when function evaluations are expensive.

## References

- H. Xiao, Z. Gimbutas: A numerical algorithm for the construction of efficient quadrature rules in two and higher dimensions. Computers & Mathematics with Applications 59(2) (2010), 663–676. [Publication](https://doi.org/10.1016/j.camwa.2009.10.027).
- [Author tables, release 1.8 (2017-11-27)](https://github.com/zgimbutas/triasymq/tree/7cc61227a347dd334bf328c667b2dd1681f04386/tables). The same expanded tables are used in release 1.11: `triaarbq` arbitrary symmetry, `triarotq` rotational symmetry (C₃), `triasymq` full D₃ symmetry, and `triaintq` symmetric interpolation nodes with associated quadrature exactness.
