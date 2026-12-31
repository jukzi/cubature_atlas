# Literature

Literature on cubature rules with few nodes and positive weights, and on the numerical methods used to find and prove them.
Every entry was looked up in the source (DOI, arXiv or publisher metadata) when it was added; do not add a reference that has not been checked. The note of an entry says only how the work is used in the atlas (documentation, code, a family of rules, the column N_Lit) or, for tried ideas, what was tested and what came out. It contains no comparison of the numbers of the work with rules of the atlas (those change) and no remark on where a file or text was obtained or how much of it was read.

The three sections are:

1. [**Used in the atlas**](#1-used-in-the-atlas): the work is cited in the documentation or the code, or its rules or algorithm are part of the atlas.
2. [**Tried, not worthwhile**](#2-tried-not-worthwhile): the idea was tested and did not pay off. The note says what was tested and what came out.
3. [**Not used yet**](#3-not-used-yet): relevant, but not (or not yet fully) tried.

Each section is sorted by date of appearance, oldest first. An entry has the usual citation with the link to the source, a short note on how it is used in the atlas, and the abstract. Abstracts are copied word for word from arXiv, from the metadata the publisher deposited at Crossref, or from an open-access article. Where only a publisher's page has the abstract and it can be read, the entry gives a short summary in our own words instead; where the page cannot be read at all, the entry says so. The link leads to the source in every case.

## How to extend this file

Every pull request that uses, tests or finds literature adds it here, in the right section and at the right place by date. If an entry moves from section 3 to section 1 or 2, move it. Give the exact outcome in the note for tried ideas (what was tried, what the numbers were); for used work say only how it is used. Never compare the numbers of a work with atlas rules in a note, and never say where a file was obtained or how much of the text was read. Check the reference against its DOI or arXiv page before adding it. Never invent a citation.

## 1. Used in the atlas

### R. Cotes: Harmonia mensurarum. Cambridge (1722). <https://catalogues.royalsociety.org/CalmView/Record.aspx?id=CLP%2F22ii%2F5&src=CalmView.Catalog>

Historical reference for the closed equally spaced Newton–Cotes interval family.

> No abstract available

### C. F. Gauss: Methodus nova integralium valores per approximationem inveniendi (presented 1814). <https://www.si.edu/object/siris_sil_414197>

Historical reference for the Gauss–Legendre interval method; the named year is the presentation year.

> No abstract available

### R. Lobatto: Lessen over de differentiaal- en integraalrekening. 1–2, 's Gravenhage (1851–1852). <https://encyclopediaofmath.org/wiki/Lobatto_quadrature_formula>

Historical bibliographic reference for the endpoint-constrained Gauss–Lobatto interval family.

> No abstract available

### P. L. Chebyshev: Sur les quadratures. Journal de mathématiques pures et appliquées, 2e série, 19 (1874) 19–24. <https://www.numdam.org/item/JMPA_1874_2_19__19_0/>

Historical reference for the equal-weight quadrature principle; the Atlas instances are computed numerically.

> No abstract available

### H. E. Salzer, R. Zucker, R. Capuano: Table of the zeros and weight factors of the first twenty Hermite polynomials. J. Res. Natl. Bur. Stand. 48 (1952) 111–116. <https://nvlpubs.nist.gov/nistpubs/jres/048/jresv48n2p111_A1b.pdf>

Source of the family `gauss_hermite_1952` (domain line_gauss, the real line with the weight e^(−x²)): the Gauss–Hermite rules with m points have the exact degree 2m−1 and are optimal; the atlas computes them with 60 digits (`code/import_gauss_hermite.py`). Products for the plane, the space and the hyperspace are the reference rules of the domains plane_gauss, space_gauss and hyperspace_gauss and are not stored.

Summary in our own words: tables of the zeros and weight factors of the Hermite polynomials up to degree 20, for integrals over the whole real line with the weight e^(−x²), with the formulas used to compute them.

> No abstract available

### V. Tchakaloff: Formules de cubature mécanique à coefficients non négatifs. Bull. Sci. Math. (2) 81 (1957) 123–134. <https://arxiv.org/abs/math/0502473>

Tchakaloff's theorem: a positive rule with at most as many nodes as dim P_k exists; the idea behind the non-negative least squares start in `code/simplex_cubature.py`.

> No abstract available

### J. Albrecht, L. Collatz: Zur numerischen Auswertung mehrdimensionaler Integrale. ZAMM 38 (1958) 1–15. <https://doi.org/10.1002/zamm.19580380102>

The fully symmetric positive-interior degree-3 triangle rule with six nodes is included in the family `albrecht_collatz_1958`.

> No abstract available

### C. W. Clenshaw, A. R. Curtis: A method for numerical integration on an automatic computer. Numerische Mathematik 2 (1960) 197–205. <https://doi.org/10.1007/BF01386223>

Historical reference for the Clenshaw–Curtis interval family. The Chebyshev grid is integrated using its interpolatory weights.

> The method expands a sufficiently smooth integrand in Chebyshev polynomials and integrates the expansion term by term.

### S. L. Sobolev: The formulas of mechanical cubature on the surface of a sphere. Sibirsk. Mat. Zh. 3 (1962) 769–796. <https://mathnet.ru/eng/smj4866>

Cited in `code/cubature_search.py` for the fact that a rule invariant under a finite group is exact as soon as it is exact for the invariant polynomials.

> No abstract available

### A. D. McLaren: Optimal numerical integration on a sphere. Math. Comp. 17(84) (1963) 361–383. <https://doi.org/10.1090/S0025-5718-1963-0159418-2>

Cited by the polyhedral sphere literature families for constructions from finite rotation groups and regular-solid point sets. Published formulas are imported separately after verification.

> No abstract available

### A. S. Kronrod: Integration with control of accuracy. Dokl. Akad. Nauk SSSR 154(2) (1964) 283–286. <https://www.mathnet.ru/eng/dan29027>

Optimal $(2m+1)$-point extensions $K_{2m+1}$ of the $m$-point Gauss–Legendre rule on $[-1, 1]$ (with sixteen-place tables in A. S. Kronrod: *Nodes and weights of quadrature formulas*, Consultants Bureau, New York, 1965, authorized translation from the Russian edition, Nauka, Moscow, 1964). Basis of the interval family `gauss_kronrod`, recomputed by `code/gauss_kronrod_rules.py`. For odd target degree $d$, the smallest covering base order is $m=\max(1,\lfloor d/3\rfloor)$, since the exact degree is $3m+1+(m\bmod 2)$.

> No abstract available

### A. H. Stroud: Approximate Integration Formulas of Degree 3 for Simplexes (1964). <https://doi.org/10.1090/S0025-5718-1964-0169378-7>

The symmetric degree-three simplex rules are included in the Stroud 1964 family.

> No abstract available

### D. Mustard: Numerical integration over the n-dimensional spherical shell. Math. Comp. 18 (1964), 578–589. <https://doi.org/10.1090/S0025-5718-1964-0170474-9>

The spherical shell family uses the radial rule and angular products of Mustard’s construction, including the six-node octahedral formula explicitly collected by Stroud (1971), §8.5.

> The paper develops integration rules for spherical shells in arbitrary dimension by separating radial and angular polynomial integration.

### A. H. Stroud: Some fifth degree integration formulas for symmetric regions II. Numerische Mathematik 9 (1967), 460–468. <https://doi.org/10.1007/BF02162160>

The published hyperball cubature formulas are included in a literature family.

> No abstract available

### A. H. Stroud: Some seventh degree integration formulas for symmetric regions. SIAM J. Numer. Anal. (1967). <https://doi.org/10.1137/0704004>

The published hyperball cubature formulas are included in a literature family.

> No abstract available

### T. N. L. Patterson: The optimum addition of points to quadrature formulae. Math. Comp. 22 (1968) 847–856. <https://doi.org/10.1090/S0025-5718-68-99866-9>

Nested positive interior rules on the interval with 1, 3, 7, 15, 31, 63, 127, 255 and 511 nodes (degrees 1, 5, 11, 23, 47, 95, 191, 383, 767), family `patterson_1968`, recomputed by `code/patterson_rules.py`. The paper tabulates the rules with 7 to 127 nodes; the rules with 255 and 511 nodes continue the same construction.

> Methods are developed for the addition of points in an optimum manner to the Gauss, Lobatto and general quadrature formulae. A new set of n-point formulae are derived of degree (3n - 1)/2.

### A. H. Stroud: Approximate Calculation of Multiple Integrals. Prentice-Hall, Englewood Cliffs (1971). <https://archive.org/details/approximatecalcu0000stro_b8j7/>

Conical product rule used as the reference quadrature in `code/simplex_cubature.py`; its rules for the low degrees of the square and the cube are credited in the column N_Lit. Its formulas for the disk are in the family `stroud_lether_1971` (made by `code/import_disk_literature.py`). Selected hyperball formulas are included in the Stroud literature family. The same family includes the compact positive Gaussian-weighted full-space formulas of degrees three, five and seven in dimensions three and four.

_No abstract: it is a book, and the Internet Archive record has no description._

### F. G. Lether: A generalized product rule for the circle. SIAM J. Numer. Anal. 8 (1971) 249–253. <https://doi.org/10.1137/0708025>

The product-type rules for the disk of this paper are in the family `stroud_lether_1971` (made by `code/import_disk_literature.py`).

_No abstract available._

### P. Rabinowitz, N. Richter: Perfectly symmetric two-dimensional integration formulas with minimal numbers of points. Math. Comp. 23 (1969) 765–779. <https://doi.org/10.1090/S0025-5718-1969-0258281-4>

Fully symmetric rules for the square (degree 9 to 15, 20 to 48 points) and the disk (degree 9 to 15, 20 to 44 points), stored in the family `rabinowitz_richter_1969`, made by `code/import_rabinowitz_richter_1969.py`.

Summary in our own words: the paper constructs fully symmetric rules with as few points as possible for several planar regions and weight functions and tabulates generators and weights.

### R. Franke: Obtaining cubatures for rectangles and other planar regions by using orthogonal polynomials. Math. Comp. 25 (1971) 803–813. <https://doi.org/10.1090/S0025-5718-1971-0300440-5>

Square rules of degree 7 (14 points) and 9 (20 to 24 points), stored in the family `franke_1971`, made by `code/import_franke_1971.py`.

Summary in our own words: the paper gives sufficient conditions for cubature rules of degree 2m-1 with fewer than m^2 points built from common zeros of orthogonal polynomials, and tabulates examples for the square (and a triangle and a half-infinite strip).

### F. Stenger: Tabulation of Certain Fully Symmetric Numerical Integration Formulas of Degree 7, 9 and 11. Math. Comput. 25 (1971), 935, supplement S58–S125 (review). <https://doi.org/10.1090/S0025-5718-71-99709-2>

The published hyperball cubature formulas are included in a literature family.

> No abstract available

### G. H. Golub, V. Pereyra: The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. SIAM J. Numer. Anal. 10 (1973) 413–432. <https://doi.org/10.1137/0710036>

Variable projection: the weights are eliminated by a linear least squares solve. Used in code: stage V of `code/cubature_generic.py --weights varpro` (Levenberg–Marquardt on the nodes only, weights by least squares at every step), run before the joint stage; with the single deterministic start it lowers the node counts on square, cube and triangle. Tried before on random starts (2026-11-12, against plain Levenberg–Marquardt with the same batch and iteration cap, GPU and CPU): clearly worse in converged rules per second there. The family stroud_1971 holds its rules for the unit ball (SN:5-4, SN:5-6, a degree 7 and a degree 15 product rule), computed from the closed formulas by `code/import_ball_stroud.py`; its spherical product form is also the pattern of the start rules of `code/ball_symmetric_search.py`.

> For given data $(t_i ,y_i ),i = 1, \cdots ,m$, we consider the least squares fit of nonlinear models of the form \[ \eta ({\bf a},{\boldsymbol \alpha} ;t) = \sum _{j = 1}^n {a_j \varphi _j ({\boldsymbol \alpha} ;t),\qquad {\bf a} \in \mathcal{R}^n ,\qquad {\boldsymbol \alpha} \in \mathcal{R}^k .} \] For this purpose we study the minimization of the nonlinear functional \[ r({\bf a},{\boldsymbol \alpha} ) = \sum\limits_{i = 1}^m {\left( {y_i - \eta \left( {{\bf a},{\boldsymbol \alpha} ,t_i } \right)} \right)^2 } . \] It is shown that by defining the matrix $\{ {\bf \Phi} ({\boldsymbol \alpha} )\} _{i,j} = \varphi _j ({\boldsymbol \alpha} ;t_i )$, and the modified functional $r_2 ({\boldsymbol \alpha} ) = \| {\bf y} - {\bf \Phi} ({\boldsymbol \alpha} ){\bf \Phi} ^ + ({\boldsymbol \alpha} ){\bf y} \|_2^2 $, it is possible to optimize first with respect to the parameters ${\boldsymbol \alpha} $, and then to obtain, a posteriors, the optimal parameters $\bf {\hat a}$. The matrix ${\bf \Phi} ^ + ({\boldsymbol{\alpha}} )$ is the Moore–Penrose generalized inverse of ${\bf \Phi} ({\boldsymbol{\alpha}} )$. We develop formulas for the Frechet derivative of orthogonal projectors associated with ${\bf \Phi} ({\boldsymbol{\alpha}} )$ and also for ${\bf \Phi} ^ + ({\boldsymbol{\alpha}} )$, under the hypothesis that ${\bf \Phi} ({\boldsymbol{\alpha}} )$ is of constant (though not necessarily full) rank. Detailed algorithms are presented which make extensive use of well-known reliable linear least squares techniques, and numerical results and comparisons are given. These results are generalizations of those of H. D. Scolnik [20] and Guttman, Pereyra and Scolnik [9].

### P. W. Hemker: [A sequence of nested cubature rules](https://ir.cwi.nl/pub/9067). Stichting Mathematisch Centrum, report NW 3/73 (1973).

Fully symmetric rational nested triangular cubature with associated error estimates, in the `hemker_1973` family. Tables 1–2 and the author's degree-five algorithm specify the original formulas.

> Summary: the report develops symmetric nested integration rules on triangles and an adaptive algorithm that reuses existing function evaluations when increasing degree or subdividing the triangle.

### L. Kaufman: A variable projection method for solving separable nonlinear least squares problems. BIT 15 (1975) 49–57. <https://doi.org/10.1007/BF01932995>

Used in code: stage V of `code/cubature_generic.py --weights varpro` takes Kaufman's approximation of the Jacobian of the projected residual. In the random-start benchmark of 2026-11-12 it gave no gain.

Summary in our own words, the publisher's abstract is not reproduced: the paper treats separable nonlinear least squares problems, in which a linear and a nonlinear set of parameters appear. Golub and Pereyra reduced the problem to one nonlinear problem in the nonlinear parameters only. The paper proposes a new way of determining these parameters that proved computationally more efficient than the Golub-Pereyra scheme.

### R. Piessens, A. Haegemans: Cubature formulas of degree nine for symmetric planar regions. Math. Comp. 29 (1975) 810–815. <https://doi.org/10.1090/S0025-5718-1975-0368393-5>

Two 18-point rules of degree 9 for the square and one 18-point rule for the disk (four points outside), stored in the family `piessens_haegemans_1975`, made by `code/import_piessens_haegemans_1975.py`.

Summary in our own words: the paper constructs cubature rules of degree 9 with 19 points for planar regions and weight functions that are symmetric in each variable, and with 18 points where they exist; it lists two 18-point rules for the square and one for the disk with 20 digits.

### R. Piessens, A. Haegemans: Cubature formulas of degree eleven for symmetric planar regions. J. Comput. Appl. Math. 1(2) (1975) 79–83 <https://doi.org/10.1016/0771-050X(75)90024-8>

Degree-11 rules for the square (25 and 26 points) and the disk (26 points), stored in the family `piessens_haegemans_jcam_1975`, made by `code/import_planar_degree11_literature.py`. The paper prints 10 digits only, so the rules were refined by Gauss–Newton steps. Table 4 (whole plane, weight exp(−r²), 26 points) is stored in the domain `plane_gauss`, made by `code/import_gaussian_plane_literature.py` and refined to 40 digits; table 5 (weight exp(−r)) is not an atlas domain and is not imported.

Summary in our own words: the paper gives cubature rules of degree 11 with 25 and 26 points for the square and the disk, constructed with orthogonal polynomials, and for the whole plane with the weights exp(−r²) and exp(−r).

### D. R. Hunkins: Cubatures of precision 2k and 2k+1 for hyperrectangles. Math. Comp. 29 (1975) 1098–1104. <https://doi.org/10.1090/S0025-5718-1975-0388738-X>

Square rules of degree 7 (12 nodes) and degree 11 (30 nodes), stored in the family `hunkins_1975`, made by `code/import_hunkins_1975.py`. The printed tables have 5 to 6 decimals; the rules are recomputed to full precision from the paper's own construction.

Summary in our own words: the paper builds cubature rules of degree 2k, and for odd k of degree 2k+1, with (k+1)k^(n-1) nodes on the n-cube from generalised Radau and Gauss rules.

### A. Haegemans, R. Piessens: Construction of cubature formulas of degree eleven for symmetric planar regions, using orthogonal polynomials. Numer. Math. 25 (1976) 139–148 <https://doi.org/10.1007/BF01462267>

Degree-11 rules with 25 and 26 points for the square (Tables 1 and 2) and the disk (Tables 3 and 4), stored in the family `haegemans_piessens_1976`, made by `code/import_planar_degree11_literature.py`. Tables 5 and 6 (whole plane, weight exp(−r²), 26 and 25 points, 20 digits) are stored in the domain `plane_gauss`, made by `code/import_gaussian_plane_literature.py`.

Summary in our own words: the paper constructs fully symmetric degree-11 cubature rules with 28 points for planar regions from common zeros of three orthogonal polynomials with two free moment parameters, and obtains 26- and 25-point rules by choosing the parameters so that one weight vanishes or by a further condition.

### H. M. Möller: Kubaturformeln mit minimaler Knotenzahl. Numer. Math. 25 (1976) 185–200. <https://doi.org/10.1007/BF01462272>

Lower bounds for the number of nodes; listed in the references of the documentation (`content/references.json`).

Summary in our own words, the publisher's abstract is not reproduced: for double integrals the paper derives a lower bound for the number of nodes of a cubature formula of degree 2s-1. A formula of that degree attaining the bound exists exactly when a certain condition holds, and under this condition all such minimal formulas can be constructed. Examples and a generalisation to n dimensions are given.

### A. Grundmann, H.-M. Möller: Invariant Integration Formulas for the n-Simplex by Combinatorial Methods. SIAM J. Numer. Anal. 15 (1978), 282–290. <https://doi.org/10.1137/0715019>

Fully symmetric simplex rules with signed weights and successive embedded odd-degree companions are included in the Grundmann–Möller family.

> No abstract available

### H. M. Möller: Lower bounds for the number of nodes in cubature formulae. In: G. Hämmerlin (ed.), Numerische Integration, ISNM 45, Birkhäuser, Basel (1979) 221–230. <https://doi.org/10.1007/978-3-0348-6288-2_17>

Lower bound for the number of nodes; listed in the references of the documentation (`content/references.json`).

Summary in our own words, the publisher's abstract is not reproduced: it recalls that Gauss formulae have the fewest nodes among all quadrature formulae of a given degree on an interval, and says that the multidimensional analogue needs lower bounds for the number of nodes together with information on how sharp they are.

### S. I. Konyaev: Ninth-order quadrature formulas invariant with respect to the icosahedral group. Dokl. Akad. Nauk SSSR 233(5) (1977) 784–787. <https://www.mathnet.ru/eng/dan40411>

The 45-point rule of degree 9 for the unit ball (rule 1 for the weight 3/(4π)) is in the family `konyaev_1977`, made by `code/import_ball_konyaev.py` from its closed formulas; its weight of the 20 face-centre nodes follows from the sum of the weights.

_No abstract available._

### A. C. Genz, A. A. Malik: Remarks on algorithm 006: An adaptive algorithm for numerical integration over an N-dimensional rectangular region. J. Comput. Appl. Math. 6(4) (1980), 295–302. <https://doi.org/10.1016/0771-050X(80)90039-X>

The family `genz_malik_1980` contains fully symmetric embedded degree-5/7 orthotope formulas with signed weights.

> Summary: the paper describes an adaptive multidimensional integration algorithm and embedded formulas for estimating local integration error.

### A. Genz: Testing multidimensional integration routines. In: B. Ford, J. C. Rault, F. Thomasset (eds.), Tools, Methods, and Languages for Scientific and Engineering Computation. North-Holland (1984) 81–94. ISBN 0-444-87570-0. <https://people.math.sc.edu/Burkardt/f_src/testpack/testpack.html>

Introduces the test-integrand families used to assess multidimensional integration routines; cited in the documentation together with Kaarnioja's paper on their exact integral values.

Summary in our own words: the contribution presents a collection of test integrands for evaluating multidimensional integration routines.

### D. A. Dunavant: High degree efficient symmetrical Gaussian quadrature rules for the triangle. Int. J. Numer. Methods Eng. 21 (1985) 1129–1148. <https://doi.org/10.1002/nme.1620210612>

Early symmetric triangle collection. Distinct published weighted node sets are included; numerical duplicates are not repeated. The degree-12 and degree-19 node sets also occur in the higher-precision Zhang–Cui–Liu tables.

> Gaussian quadrature is required for the computation of matrices based on the isoparametric formulztion of the finite element method. A brief review of existing quadrature rules for the triangle is given, and the method for the determination of high degree efficient symmetrical rules for the triangle is discussed. New quadrature rules of degree 12–20 are presented, and a short FORTRAN program is included.

### P. Keast: Moderate-degree tetrahedral quadrature formulas. Comput. Methods Appl. Mech. Eng. 55 (1986), 339–348. <https://doi.org/10.1016/0045-7825(86)90059-9>

Fully symmetric tetrahedral formulas of moderate degree, including positive and signed rules. Distinct numerical tables are reproduced from the licensed Burkardt transcription.

### G. G. Rasputin: Construction of cubature formulas containing preassigned nodes. Izv. Vyssh. Uchebn. Zaved. Mat. (1986), no. 11, 44–51; Soviet Math. (Iz. VUZ) 30(11), 58–67. <https://www.mathnet.ru/eng/ivm7652>

Minimal degree-six disk rule with prescribed nodes and a degree-two simplex construction using reproducing kernels. Tables 1–2 and formula (5.5) define the corresponding literature family.

> The paper studies cubature with prescribed nodes, conditions for exactness, evaluation of weights, and reproducing-kernel constructions.

### J. W. Wissmann, T. Becker: Partially Symmetric Cubature Formulas for Even Degrees of Exactness. SIAM J. Numer. Anal. 23 (1986), 676–685. <https://doi.org/10.1137/0723043>

The family `wissmann_becker_1986` contains the partially symmetric square rules for even degrees.

> Summary: Additional symmetry assumptions reduce the moment equations and allow numerical construction of cubature rules of even degree for several planar regions.

### R. Cools, A. Haegemans: Construction of fully symmetric cubature formulae of degree 4k−3 for fully symmetric planar regions. J. Comput. Appl. Math. 17 (1987) 173–180 <https://doi.org/10.1016/0377-0427(87)90045-8>

A 36-point rule of degree 13 for the disk (Table 5), stored in the family `cools_haegemans_disk_1987`, made by `code/import_planar_degree11_literature.py`. Table 6 (whole plane, weight exp(−r²), 36 points, degree 13, 20 digits) is stored in the domain `plane_gauss` (same script); table 7 (weight exp(−r)) is not an atlas domain and is not imported.

Summary in our own words: the paper constructs fully symmetric cubature rules of degree 4k−3 for fully symmetric planar regions and weight functions and lists a 36-point degree-13 rule for the disk and for the whole plane with the weights exp(−r²) and exp(−r).

### D. H. Ackley: A Connectionist Machine for Genetic Hillclimbing. Kluwer Academic Publishers (1987). <https://doi.org/10.1007/978-1-4613-1997-9>

Original book reference for the Ackley benchmark function used in the documentation.

### R. Cools, A. Haegemans: An embedded pair of cubature formulae of degree 5 and 7 for the triangle. BIT 28 (1988), 357–359. <https://doi.org/10.1007/BF01934099>

The family `cools_haegemans_1988` contains the fully symmetric triangular pair with positive lower weights and signed upper weights.

> Summary: a fully embedded extension of a degree-five triangular formula gives a degree-seven rule for estimating integration error efficiently.

### J. Berntsen, T. O. Espelid: On the Construction of Higher Degree Three-Dimensional Embedded Integration Rules. SIAM J. Numer. Anal. 25 (1988), 222–234. <https://doi.org/10.1137/0725016>

The family `berntsen_espelid_1988` contains embedded cube pairs of degrees 7/9 and 9/11.

> Summary: the paper develops higher-degree embedded integration rules for three-dimensional regions.

### R. Cools, A. Haegemans: On the construction of multi-dimensional embedded cubature formulae. Numer. Math. 55 (1989), 735–745. <https://doi.org/10.1007/BF01389339>

The family `cools_haegemans_1989` contains fully symmetric positive embedded square pairs.

> Summary: the authors study construction of multidimensional cubature formulas sharing nodes to estimate integration errors.

### M. Dubiner: Spectral methods on triangles and other domains. J. Sci. Comput. 6 (1991) 345–390. <https://doi.org/10.1007/BF01060030>

Orthonormal Proriol–Koornwinder–Dubiner basis, used for the independent check of the rules in `code/simplex_cubature.py`.

Summary in our own words, the publisher's abstract is not reproduced: the paper obtains multidimensional spectral methods as warped products of one-dimensional ones, which generalises tensor products. Applications are spectral approximation on a disk and on a triangle, with the disk method used for Navier-Stokes simulation in a periodic pipe and the triangle method in a spectral element scheme; the approximation degree of the triangle method is computed in a new way.

### R. H. Hardin, N. J. A. Sloane: New spherical 4-designs. Discrete Math. 106/107 (1992) 255–264. <https://doi.org/10.1016/0012-365X(92)90552-Q>

Cited by the non-symmetric polyhedral sphere literature family for the published twisted-icosahedron and compound design constructions.

> Summary in our own words: The paper presents constructions of spherical designs, including a continuous family of 12-point spherical 4-designs and exact 16-point spherical 5-designs, with algebraic descriptions of their point sets.

### S. B. Stoyanova: Cubature formulae of the fifteenth degree of accuracy for a hypersphere. Comput. Math. Math. Phys. 32(12) (1992) 1675–1683. <https://www.mathnet.ru/eng/zvmmf2787>

Equation (9) is evaluated algebraically for S² and S³ by `code/import_stoyanova_1992.py`, yielding signed 15th-degree formulas with exact normalized moment identities. The decimal tables are not transcribed.

> No abstract available

### R. Cools, K. Kim: A survey of known and new cubature formulas for the unit disk. Korean J. Comput. Appl. Math. 7(3) (2000) 477–485. <https://doi.org/10.1007/BF03012263>

Disk rules of degree 17 (57 points), 19 (69 points) and 21 (88 points), stored in the family `cools_kim_2000`, made by `code/import_cools_kim_2000.py`.

Summary in our own words: the paper surveys all published cubature rules for the unit disk (Table 1, with quality and references), corrects three wrong rules of Kim and Song 1997 and adds three new rules with fewer points than known before.

### R. Cools, P. Rabinowitz: Monomial cubature rules since “Stroud”: a compilation. J. Comput. Appl. Math. 48 (1993) 309–326. <https://doi.org/10.1016/0377-0427(93)90027-9>

Compilation of known rules; cited in the documentation.

Summary in our own words, the publisher's abstract is not reproduced: a bibliography of references to cubature rules that appeared after Stroud's book (1971), for the standard regions n-cube, n-simplex, n-sphere and the whole space.

### A. S. Popov: Cubature formulae for a sphere invariant under cyclic rotation groups. Russ. J. Numer. Anal. Math. Modelling 9(6) (1994), 535–546. <https://doi.org/10.1515/rnam.1994.9.6.535>

The degree-four and degree-six polar square-antiprism formulas are evaluated from the exact formulas reproduced by Gorbachev (2026, p. 2) in `code/import_popov_1994.py`.

> No abstract available.

### R. H. Hardin, N. J. A. Sloane: McLaren’s improved snub cube and other new spherical designs in three dimensions. Discrete Comput. Geom. 15(4) (1996) 429–441. <https://doi.org/10.1007/BF02711518>

Cited by the polyhedral sphere literature families for spherical designs derived from snub solids and their compounds.

> Summary in our own words: The paper presents analytically constructed and numerically computed spherical designs in three dimensions. It relates McLaren's 24-node degree-seven construction to a deformation of the snub cube, gives further examples of designs at higher degrees, and discusses conjectures about possible sizes of such designs.

### S. B. Stoyanova: A cubature formula of the ninth degree of accuracy for a hypercube. Comput. Math. Math. Phys. 37(9) (1997), 1007–1011. <https://www.mathnet.ru/eng/zvmmf2016>

The explicit degree-nine formulas (5)–(16) and parameter choices of Tables 1–2 are included in the literature family for the cube and tesseract.

> Cubature formulas of degree nine invariant under signed coordinate permutations are constructed for the hypercube.

### R. Cools: Constructing cubature formulae: the science behind the art. Acta Numerica 6 (1997) 1–54. <https://doi.org/10.1017/S0962492900002701>

Survey of construction methods and of the theory of minimal rules; cited in the documentation.

> In this paper we present a general, theoretical foundation for the construction of cubature formulae to approximate multivariate integrals. The focus is on cubature formulae that are exact for certain vector spaces of polynomials. Our main quality criteria are the algebraic and trigonometric degrees. The constructions using ideal theory and invariant theory are outlined. The known lower bounds for the number of points are surveyed and characterizations of minimal cubature formulae are given. We include references to all known minimal cubature formulae. Finally, some methods to construct cubature formulae illustrate the previously introduced concepts and theorems.

### D. P. Laurie: Calculation of Gauss-Kronrod quadrature rules. Math. Comp. 66(219) (1997) 1133–1145. <https://doi.org/10.1090/S0025-5718-97-00861-2>

Five-term recurrence algorithm for the Jacobi–Kronrod matrix of a $(2m+1)$-point Gauss–Kronrod rule; cited in `rules/literature/1d/interval/sym/gauss_kronrod_1964/` and implemented in `code/gauss_kronrod_rules.py` (used to cross-check the ball-arithmetic Stieltjes computation in `tests/test_gauss_kronrod.py`).

> The Jacobi matrix of the (2n+1)-point Gauss-Kronrod quadrature rule for a given measure is calculated efficiently by a five-term recurrence relation. The algorithm uses only rational operations and is therefore also useful for obtaining the Jacobi-Kronrod matrix analytically. The nodes and weights can then be computed directly by standard software for Gaussian quadrature formulas.

### R. Cools: Monomial cubature rules since “Stroud”: a compilation – part 2. J. Comput. Appl. Math. 112 (1999) 21–27. <https://doi.org/10.1016/S0377-0427(99)00229-0>

Compilation of known rules; cited in the documentation.

> No abstract available

### V. I. Lebedev, D. N. Laikov: A quadrature formula for the sphere of the 131st algebraic order of accuracy. Doklady Mathematics 59(3) (1999) 477–481. <https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.lebedev_rule.html>

Source of the family `lebedev_laikov_1999` (domain sphere, i.e. the surface S² of the ball): the rules of orders 3 to 131 with positive weights are stored unchanged (`code/import_sphere_literature.py`) and credited in the column N_Lit.

Summary in our own words: octahedrally symmetric quadrature formulas on the unit sphere with positive weights, tabulated up to algebraic order 131.

### R. Cools: An encyclopaedia of cubature formulas. J. Complexity 19 (2003) 445–453. <https://doi.org/10.1016/S0885-064X(03)00011-6>

The online database at KU Leuven (https://nines.cs.kuleuven.be/ecf/) asks to cite this article together with the two compilations above; cited in the documentation.

Summary in our own words, the publisher's abstract is not reproduced: the author began collecting published cubature formulas for standard regions about 13 years earlier; the paper describes how this collection is made available to a wide audience through the World Wide Web.

### S. Wandzura, H. Xiao: Symmetric quadrature rules on a triangle. Comput. Math. Appl. 45 (2003) 1829–1840. <https://doi.org/10.1016/S0898-1221(03)90004-6>

Symmetric triangle rules; cited in the documentation. The six rules of its Tables 3–8 (degrees 5, 10, 15, 20, 25, 30) are the family `wandzura_xiao_2003` (made by `code/import_xiao_wandzura.py`).

Summary in our own words, the publisher's abstract is not reproduced: the paper constructs quadrature rules on triangles that have positive weights, full symmetry and rapid convergence, comparable to Gauss rules on intervals. A scheme that combines simple group theory with numerical optimisation gives such rules up to order 30; the approach formalises an older one by Lyness and Jespersen and extends to other regions, and example formulae and numerical results are shown.

### N. J. A. Sloane, R. H. Hardin, P. Cara: Spherical Designs in Four Dimensions. IEEE Information Theory Workshop (2003). <https://doi.org/10.1109/ITW.2003.1216742>

The published four-dimensional spherical designs are included in the literature families.

> No abstract available

### M. V. Noskov, I. M. Fedotova: On invariant cubature formulas for a torus in R³. Zh. Vychisl. Mat. Mat. Fiz. 43(9) (2003), 1323–1329. <https://www.mathnet.ru/eng/zvmmf960>

The explicit degree-five and degree-seven formulas of Examples 1 and 2 are evaluated for the atlas torus.

> The article constructs invariant cubature rules of degrees 5, 7, 9, 11 and 13 on the torus and tabulates coefficients.

### M. V. Noskov, H. J. Schmid: [On the number of nodes in n-dimensional cubature formulae of degree 5 for integrals over the ball](https://doi.org/10.1016/j.cam.2003.12.024). J. Comput. Appl. Math. 169 (2004), 247–254.

Section 5 establishes the degree-five lower bound in four dimensions, used in the positive interior hyperball search; Table 1 credits the earlier Stroud formulae.

> Relates attainment of the classical minimum for ball integration to the existence of tight spherical five-designs and increases the bound in dimensions where those designs do not exist.

### A. Hinrichs, E. Novak: Cubature formulas for symmetric measures in higher dimensions with few points. arXiv:math/0509101 (2005). <https://arxiv.org/abs/math/0509101>

Section 2 gives Möller's lower bound for centrally symmetric weights in explicit form; cited in the documentation.

> We study cubature formulas for d-dimensional integrals with an arbitrary symmetric weight function of tensor product form. We present a construction that yields a high polynomial exactness: for fixed degree l=5 or l=7 and large dimension, the number of knots is only slightly larger than the lower bound of Möller and much smaller compared to the known constructions. We also show, for any odd degree l=2k+1, that the minimal number of points is almost independent of the weight function. This is also true for the integration over the (Euclidean) sphere.

### I. Degani, J. Schiff, D. J. Tannor: Commuting extensions and cubature formulae. Numer. Math. 101 (2005) 479–500. <https://doi.org/10.1007/s00211-005-0628-z>

The tables of nodes and weights for the plane with the weight e^(−r²) (degrees 11, 13, 15, 17; 26, 35, 46, 57 nodes) are the family `degani_schiff_tannor_2005` in the domain `plane_gauss` (made by `code/import_degani_gaussian_plane.py`; the digits printed on the web page of J. Schiff are refined by Newton steps).

> No abstract available

### C. Easwaran, L. Fialkow, S. Petrović: Can a minimal degree 6 cubature rule for the disk have all points inside? J. Comput. Appl. Math. 185 (2006), 144–165. <https://doi.org/10.1016/j.cam.2005.02.001>

Theorem 1.1 supplies the positive inside lower bound for degree six on the disk. The family `easwaran_fialkow_petrovic_2006` contains optimal-size exterior rules on the disk and triangle.

> Summary: A moment-matrix obstruction excludes ten positive interior nodes on the closed disk at degree six. The authors construct ten-node formulas with just one exterior node, also for the triangle.

### I. P. Omelyan, V. B. Solovyan: Improved cubature formulae of high degrees of exactness for the square. J. Comput. Appl. Math. 188 (2006) 190–204. <https://doi.org/10.1016/j.cam.2005.04.005>

Its node counts for the square are in the column N_Lit (together with the earlier rules that it tabulates). The rotationally symmetric rules of the degrees 15, 17, 19 and 21 (Tables 2–5) are the family `omelyan_solovyan_2006`, made by `code/import_burkardt_rules.py`; the rule of degree 23 has a negative weight and is not used.

> The method of constructing minimal cubature rules with high algebraic degrees of exactness is developed by adapting a powerful algorithm for solving the system of nonlinear equations. As a result, new cubature formulae of degrees 15, 17, 19, 21, and 23 are derived for the square. They lead to lower numbers of knots and/or to better quality with respect to those known previously. The formulae obtained should be considered as the most efficient for the calculation of two-dimensional integrals with a high precision.

### G. Kuperberg: Numerical Cubature Using Error-Correcting Codes (2006). <https://doi.org/10.1137/040615572>

The equal-weight parity-code construction is included for the tesseract.

> No abstract available

### J. Prestin, D. Roşca: On some cubature formulas on the sphere. J. Approx. Theory 142 (2006), 1–19. <https://doi.org/10.1016/j.jat.2006.02.001>

Theorem 7 gives the positive staggered Gaussian latitude interpolation rules on the sphere: N=M² for M even, cubature exactness M and interpolation degree M−1. Independently evaluate the mathematical formula for the literature family `prestin_rosca_2006`; the companion author publication verifies its maximal exactness.

> Summary: constructs spherical interpolation-based cubatures on symmetric latitude circles, calculates weights and investigates positivity, spherical designs and polynomial exactness.

### D. Roşca: On the degree of exactness of some positive cubature formulas on the sphere. Automation Computers Applied Mathematics 15(1) (2006), 7–11. <https://users.utcluj.ro/~drosca/ACAM15%281%29200620.PDF>

Proposition 1.1 and formula (1) specify fundamental systems on latitude circles, and the proof establishes that positive formulas of this type cannot exceed cubature degree M. Used together with Prestin–Roşca Theorem 7.

> Summary: proves the maximum exactness of positive interpolatory formulas in the alternating latitude construction.

### M. A. Taylor: Asymmetric cubature formulas for polynomial integration in the triangle and square. J. Comput. Appl. Math. 218 (2008) 184–191. <https://doi.org/10.1016/j.cam.2007.04.050>

Asymmetric rules on the triangle and square; its node counts (triangle degrees 10 to 12, square degrees 10 and 12) are in the column N_Lit, and the five rules printed in Appendix A are stored in the family `taylor_2008` (made by `code/import_taylor_papanicolopulos.py`).

Summary in our own words, the publisher's abstract is not reproduced: the paper presents five new cubature formulas for exact integration of polynomials: degrees 10, 11 and 12 on the triangle and degrees 10 and 12 on the square. The points were computed with a cardinal function algorithm that imposes no symmetry. The formulas have positive weights, no points outside the domain, and fewer points than previously known results.

### L. Zhang, T. Cui, H. Liu: A set of symmetric quadrature rules on triangles and tetrahedra. J. Comput. Math. 27(1) (2009), 89–96. <https://doi.org/10.4208/jcm.v27.n1.p89>

The symmetric positive-interior triangle and tetrahedron rules are included as a literature family. Identical weighted node sets already represented in other families are not duplicated.

> Summary: A nonlinear least-squares method employing permutation symmetry constructs positive simplex cubatures through degree 21 on triangles and 14 on tetrahedra.

### H. Xiao, Z. Gimbutas: A numerical algorithm for the construction of efficient quadrature rules in two and higher dimensions. Comput. Math. Appl. 59 (2010) 663–676. <https://doi.org/10.1016/j.camwa.2009.10.027>

Cited in the docstrings of `code/cubature_search.py` and `code/simplex_cubature.py` for the node elimination idea; the tetrahedron counts in `code/simplex_cubature.py` are taken from its rules. Its node counts are in the column N_Lit (triangle, square, cube and tetrahedron); for the triangle degrees 31 to 50 these are the counts of its fully symmetric rules. The four rules with printed nodes (Tables 5–8: cube degree 5, triangle degrees 10, 30, 50) are the family `xiao_gimbutas_2010` (made by `code/import_xiao_wandzura.py`); in Table 8 the printed weights of the orbits of six are twice the weight of each node, and in Table 5 one printed weight does not satisfy the moment equations and is recomputed from them (both are recorded in the rule files). The asymmetric triangle rules of degrees 3–9 (4, 6, 7, 11, 12, 16 and 19 nodes) from the authors' original `triaarbq_table.txt` are also in the family `xiao_gimbutas_2010`; their coordinates and weights are mapped to the Atlas reference triangle. The other rules of its data tables are in the same family, made by `code/import_burkardt_rules.py` (including rules of the more recent tables of the authors that have fewer nodes than the counts of the paper): fully symmetric triangle rules of the degrees 32 to 49, rotationally symmetric triangle rules of the degrees 23, 28 and 29, square rules of the degrees 16, 20 and 22, tetrahedron rules of the degrees 11 to 15 and cube rules of the degrees 9, 11, 12, 13 and 15.

Summary in our own words, the publisher's abstract is not reproduced: the paper presents a numerical algorithm that constructs efficient high-order quadrature rules in two and more dimensions. The rules have positive weights and interior nodes, like Gauss rules in one dimension, and can be generated with different degrees of symmetry adapted to the domain. Examples are rules for polynomials on triangles, squares and cubes up to degree 50, which are described as near optimal in the number of nodes, many of them new.

### S. Mamone, G. Pileio, M. H. Levitt: Orientational Sampling Schemes Based on Four Dimensional Polytopes. Symmetry 2 (2010), 1423–1449. <https://doi.org/10.3390/sym2031423>

The published four-dimensional spherical designs are included in the literature families.

> No abstract available

### Z. Meng, Z. Luo: Constructing cubature formulae of degree 5 with few points. J. Comput. Appl. Math. 237 (2013) 354–362 (arXiv:1111.5094, 2011). <https://arxiv.org/abs/1111.5094>

States that for even degrees no lower bound beyond dim P_k is known; cited in the documentation.

> This paper will devote to construct a family of fifth degree cubature formulae for $n$-cube with symmetric measure and $n$-dimensional spherically symmetrical region. The formula for $n$-cube contains at most $n^2+5n+3$ points and for $n$-dimensional spherically symmetrical region contains only $n^2+3n+3$ points. Moreover, the numbers can be reduced to $n^2+3n+1$ and $n^2+n+1$ if $n=7$ respectively, the later of which is minimal.

### A. S. Popov: Search for the best cubature formulas for the sphere invariant under the tetrahedral rotation group. Cubature formulas, Monte Carlo methods and their applications, Krasnoyarsk (2011), 94–97. <https://matem.anrb.ru/sites/default/files/publications/2011._kubaturnye_formuly_metody_monte-karlo_i_ih_prilozheniya._krasnoyarsk_0.pdf#page=96>

The explicit degree-10 and degree-13 numerical orbit tables on p. 96 are expanded in the family `popov_2011`.

> Summary: The paper describes a search for compact tetrahedral-rotation-invariant spherical cubature, reporting results through degree 29 and giving parameters of two formulas.

### M. Festa, A. Sommariva: Computing almost minimal formulas on the square. J. Comput. Appl. Math. 236 (2012) 4296–4302. <https://doi.org/10.1016/j.cam.2012.05.021>

Node elimination on the square. Its node counts are in the column N_Lit of the square, together with the counts of earlier rules that it tabulates (Stroud 1971, Möller 1976, Cools–Haegemans 1988, Omelyan–Solovyan 2006); rules with negative weights or nodes outside are not counted. Its rules of the degrees 16, 20, 22, 27, 29 and 31 to 50 are stored in the family `festa_sommariva_2012` (the degrees 16 to 29 made by `code/import_burkardt_rules.py`).

Summary in our own words, the publisher's abstract is not reproduced: the paper introduces a numerical method for computing cubature rules on the square [-1,1]^2 that are almost minimal, that is with few points for the degree of precision. The rules for all degrees from 24 to 55 are new, and new rules are also given for degrees 15, 17, 19 and 23, with 43, 54, 67 and 96 points.

### M. K. Transtrum, J. P. Sethna: Improvements to the Levenberg-Marquardt algorithm for nonlinear least-squares minimization. arXiv:1201.5885 (2012). <https://arxiv.org/abs/1201.5885>

Exact analytic geodesic acceleration, delayed gratification, and bold uphill acceptance used in the Levenberg–Marquardt solvers of `code/square_cheb_c4.py` and `code/cube_cheb_s6.py`.

> When minimizing a nonlinear least-squares function, the Levenberg-Marquardt algorithm can suffer from a slow convergence, particularly when it must navigate a narrow canyon en route to a best fit. On the other hand, when the least-squares function is very flat, the algorithm may easily become lost in parameter space. We introduce several improvements to the Levenberg-Marquardt algorithm in order to improve both its convergence speed and robustness to initial parameter guesses. We update the usual step to include a geodesic acceleration correction term, explore a systematic way of accepting uphill steps that may increase the residual sum of squares due to Umrigar and Nightingale, and employ the Broyden method to update the Jacobian matrix. We test these changes by comparing their performance on a number of test problems with standard implementations of the algorithm. We suggest that these two particular challenges, slow convergence and robustness to initial guesses, are complimentary problems. Schemes that improve convergence speed often make the algorithm less robust to the initial guess, and vice versa. We provide an open source implementation of our improvements that allow the user to adjust the algorithm parameters to suit particular needs.

### N. O. Kotelina: Spherical semidesigns and cubature formulae for calculating integrals on a sphere. Dissertation abstract, Saint Petersburg State University (2013), pp. 13–14. <https://dha.spb.ru/PDF/abstractKotelina.pdf>

Proposition 5 gives a 22-node degree-seven positive cubature formula derived from Reznick's earlier Waring identity. The exact coordinates and weights are evaluated by `code/import_kotelina_2013.py`.

> Summary: the work studies weighted and unweighted spherical semidesigns and their relation to cubature, using Waring-type identities for even powers of linear forms.

### M. Sawa, Y. Xu: On positive cubature rules on the simplex and isometric embeddings (2014). <https://doi.org/10.1090/S0025-5718-2013-02762-7>

The positive symmetric simplex rules are included in the Sawa–Xu family.

> No abstract available

### A. S. Popov: Cubature formulas on a sphere invariant under the tetrahedral group with inversion. Siberian Electronic Mathematical Reports 11 (2014), 372–379. <https://www.mathnet.ru/eng/semr495>

The exact degree-11 formula and the degree-19 numerical orbit table in Section 3 are expanded in the family `popov_2014`.

> Summary: The paper develops an invariant cubature algorithm using elementary symmetric polynomials and a signed invariant. It reports formulas through degree 41, with exact low-degree parameters and a numerical degree-19 table.

### S.-A. Papanicolopulos: Computation of moderate-degree fully-symmetric cubature rules on the triangle using symmetric polynomials and algebraic solving. Comput. Math. Appl. 69(7) (2015) 650–666. <https://doi.org/10.1016/j.camwa.2015.02.014>

Fully symmetric PI triangle rules (degrees 7, 10, 11, 12 and 13) are stored in the family `papanicolopulos_2015`, made by `code/import_taylor_papanicolopulos.py`.

Summary in our own words, the publisher's abstract is not reproduced: the paper computes fully symmetric cubature rules of moderate degree on the triangle by expressing the moment equations in symmetric polynomials and solving the resulting polynomial systems algebraically.

### F. D. Witherden, P. E. Vincent: On the identification of symmetric quadrature rules for finite element methods. Comput. Math. Appl. 69 (2015) 1232–1241. <https://arxiv.org/abs/1409.1865>

Orbit parametrisation and orthonormal-basis moment equations (`code/cubature_search.py`); the family `witherden_vincent_2015` reproduces its triangle rules; its node counts, including the pyramid column of Table 1, are in N_Lit. The retired Polyquad WV family used the official [C++ Polyquad implementation](https://github.com/PyFR/Polyquad). Its exact pre-retirement rules and replay code remain in [the historical checkout](https://github.com/jukzi/cubature_atlas/tree/2aa215a019117ab6c2579337ce67e684f214953f/rules/polyquad_wv); beneficial proved rules were transferred into the appropriate Atlas families.



> In this paper we describe a methodology for the identification of symmetric quadrature rules inside of quadrilaterals, triangles, tetrahedra, prisms, pyramids, and hexahedra. The methodology is free from manual intervention and is capable of identifying an ensemble of rules with a given strength and a given number of points. We also present polyquad which is an implementation of our methodology. Using polyquad we proceed to derive a complete set of symmetric rules on the aforementioned domains. All rules possess purely positive weights and have all points inside the domain. Many of the rules appear to be new, and an improvement over those tabulated in the literature.

### M. V. Noskov, I. M. Fedotova: Minimal cubature formulas of degree 3 for a torus in R³. Mat. Tr. 18(2) (2015), 49–60. <https://doi.org/10.17377/mattrudy.2015.18.204>

Theorem 3 supplies the minimal six-node degree-three rule for the atlas torus.

> The authors characterize minimal cubature formulas of degree three for a torus, including both the degenerate and nondegenerate radii.

### S.-A. Papanicolopulos: New fully symmetric and rotationally symmetric cubature rules on the triangle using minimal orthonormal bases. J. Comput. Appl. Math. 294 (2016) 39–48 (arXiv:1411.5631). <https://doi.org/10.1016/j.cam.2015.08.001>

Fully symmetric PI triangle rules of degrees 21 to 24 and rotationally symmetric PI triangle rules of degrees 17 to 25 are stored in the family `papanicolopulos_2016`, made by `code/import_taylor_papanicolopulos.py`.

Summary in our own words, the publisher's abstract is not reproduced: the paper uses minimal symmetry-invariant orthonormal polynomial bases with nonlinear least-squares solving to construct new fully symmetric and rotationally symmetric cubature rules on the triangle.

### A. S. Popov: Cubature formulas on a sphere invariant under the dihedral group D2h. Siberian Electronic Mathematical Reports 13 (2016), 252–259. <https://doi.org/10.17377/semi.2016.13.018>

Positive sphere rules with symmetry under coordinate-plane reflections.

> The work constructs sphere cubature invariant under the dihedral group with inversion, including explicit formulas at selected degrees.

### F. Piazzon, A. Sommariva, M. Vianello: Caratheodory-Tchakaloff least squares. 2017 International Conference on Sampling Theory and Applications (SampTA), IEEE (2017) 672–676. <https://doi.org/10.1109/SAMPTA.2017.8024337>

Caratheodory–Tchakaloff subsampling, the idea behind the non-negative least squares start in `code/simplex_cubature.py`.

Summary in our own words, the publisher's abstract is not reproduced: the paper discusses Caratheodory-Tchakaloff subsampling, implemented by linear or quadratic programming, to compress multivariate discrete measures and to compress polynomial least squares problems.

### J. Bremer, V. Rokhlin: On the nonoscillatory phase function for Legendre's differential equation. J. Comput. Phys. 350 (2017) 326–342. <https://doi.org/10.1016/j.jcp.2017.08.041> (arXiv: <https://arxiv.org/abs/1701.03958>).

Used in `site_template/index.html`: the LegendrePhase scale in Figure 1 uses the centered continuous phase of the Legendre functions of the first and second kinds, normalized by $N+1/2$. Consecutive Gauss–Legendre nodes are separated by exactly $\pi/(N+1/2)$ in this coordinate. The atlas evaluates the phase by recurrence and sign variations. On simplex edges the composition with the affine coordinate $x=2\lambda_i-1$, where $\lambda_i$ is the barycentric coordinate of the positive endpoint, is an illustrative reference scale, not a result about multidimensional cubature nodes. The phase is not used by the search solver.

Summary in our own words: the authors represent a complex Legendre solution using an oscillatory factor and an integral of nonoscillatory functions, establish the existence of a smooth phase, and derive and numerically test asymptotic expansions for the Legendre functions and phase derivative.

### R. S. Womersley: Efficient spherical designs with good geometric properties. In: Contemporary Computational Mathematics, Springer (2018) 1243–1285. <https://doi.org/10.1007/978-3-319-72456-0_57>

Source of the family `womersley_2018` (domain sphere, i.e. the surface S² of the ball): the point files of the general and the symmetric designs are stored as equal-weight rules (`code/import_sphere_literature.py`) and credited in the column N_Lit. The symmetric designs also provide warm starts for fixed equal-weight refits (`code/sphere_design_refit.py`). The designs on the 3-sphere S³ (domain `sphere3`, degrees up to 21) are stored in the same family by `code/import_sphere3_womersley.py` (Gauss–Newton refinement of the point files).

Summary in our own words: spherical t-designs with about t²/2 points are computed by numerical optimization, in a general and an antipodally symmetric variant, and their geometric quality is discussed.

### A. S. Popov: Cubature formulas on a sphere invariant under the dihedral group of rotations with inversion D5d. Sib. Elektron. Mat. Izv. 15 (2018), 389–396. <https://doi.org/10.17377/semi.2018.15.035>

The exact degree-eleven formula in section 3 is expanded as the D5d literature family by `code/import_popov_2018.py`.

> Summary: the study constructs positive sphere cubature with fivefold dihedral symmetry and inversion, reporting optimal-found formulas through degree 35 within that symmetry class.

### J. R. Van Zandt: Efficient Cubature Rules. ETNA 51 (2019), 219–239. <https://doi.org/10.1553/etna_vol51s219>

The published rules for disk, ball and hyperball are collected in the Van Zandt literature family; its rules for the weight e^(−r²) on the plane, the space and the hyperspace form the family `vanzandt_gaussian_2019`.

> No abstract available

### A. S. Popov: Cubature formulas on a sphere that are invariant under the transformations of the dihedral group of rotations with inversion D3d. Siberian Electronic Mathematical Reports 16 (2019), 1196–1204. <https://doi.org/10.33048/semi.2019.16.081>

Positive sphere rules with dihedral symmetry and inversion.

> The work describes a search for compact sphere cubature invariant under rotations and inversion, giving explicit formulas at selected degrees.

### J. Jaśkowiec, N. Sukumar: High-order cubature rules for tetrahedra. Int. J. Numer. Methods Eng. 121 (2020) 2418–2436. <https://doi.org/10.1002/nme.6313>

Non-symmetric tetrahedron rules, degrees 2 to 20. Its node counts are in the column N_Lit of the tetrahedron; the 20 rules (degree 19 twice) are stored in the family `jaskowiec_sukumar_2020_nonsym`.

> In this paper, we construct new high‐order numerical integration schemes for tetrahedra, with positive weights and integration points that are in the interior of the domain. The construction of cubature rules is a challenging problem, which requires the solution of strongly nonlinear algebraic (moment) equations with side conditions given by affine inequality constraints. We present a robust algorithm based on a sequence of three modified Newton procedures to solve the constrained minimization problem. In the literature, numerical integration rules for the tetrahedron are available up to order
                    p
                    =15. We obtain integration rules for the tetrahedron from
                    p
                    =2 to
                    p
                    =20, which are computed using multiprecision arithmetic. For
                    p
                    ≤15, our approach provides integration rules that have the same or fewer number of integration points than existing rules; for
                    p
                    =16 to
                    p
                    =20, our rules are new. Numerical tests are presented that verify the polynomial‐precision of the cubature rules. Convergence studies are performed for the integration of exponential, rational, weakly singular and trigonometric test functions over tetrahedra with flat and curved faces. In all tests, improvements in accuracy is realized as
                    p
                    is increased, though in some cases nonmonotonic convergence is observed.

### L. M. M. van den Bos, B. Sanderse, W. Bierbooms, G. van Bussel: [Generating nested quadrature rules with positive weights based on arbitrary sample sets](https://arxiv.org/abs/1809.09842). SIAM/ASA J. Uncertainty Quantification 8 (2020), 139–169. <https://doi.org/10.1137/18M1213373>.

The positive null-space elimination idea is used for fixed-node lower-degree companions in `tools/embedding.py`, with the exact reference moments of the Atlas domains rather than empirical sample moments.

> Summary: positive nested formulas are obtained by using null-space directions of the Vandermonde system to select nodes from samples, including dependent distributions.

### R. Orive, J. C. Santos-León, M. M. Spalević: Cubature formulae for the Gaussian weight. Some old and new rules. Electron. Trans. Numer. Anal. 53 (2020) 426–438. <https://doi.org/10.1553/etna_vol53s426>

Equations (2.1) and (2.6) and Section 3 provide independent mathematical formulas and literature counts for the Gaussian-weighted full-space entries of the Stroud family.

> Summary: reviews established Gaussian-weighted multidimensional cubature methods, develops new degree-five rules, and compares their numerical stability and efficiency.

### D. M. Williams, C. V. Frontin, E. A. Miller, D. L. Darmofal: A family of symmetric, optimized quadrature rules for pentatopes. Comput. Math. Appl. 80 (2020) 1405–1420. <https://doi.org/10.1016/j.camwa.2020.07.004>

Fully symmetric positive interior rules on the pentatope with 1, 5, 15, 35, 70 and 126 points (degrees 1, 2, 3, 5, 6, 8), family `williams_2020`, made by `code/import_williams_2020.py` from the orbit parameters of Section 4; its counts are in the column N_Lit of the domain pentatope.

Summary in our own words, the publisher's abstract is not reproduced: the rules are invariant under the symmetries of the pentatope, have positive weights and interior nodes, and a rule of a given degree has the "pentatopic" number of points for the smallest interpolation space it contains (1, 5, 15, 35, 70, 126), so it also serves for interpolation. The residual of the next higher moments was minimised under the exactness constraints.

### A. S. Popov: Cubature formulas on the sphere that are invariant under the transformations of the dihedral group of rotations D4. Siberian Electronic Mathematical Reports 17 (2020), 964–970. <https://doi.org/10.33048/semi.2020.17.071>

Degree-ten and degree-twelve positive sphere rules, expanded from the published rotation orbits.

> The work describes a search for compact sphere cubature formulas invariant under proper dihedral rotations and tabulates new parameters at selected accuracy orders.

### P. D. Brubeck, Y. Nakatsukasa, L. N. Trefethen: Vandermonde with Arnoldi. SIAM Review 63 (2021) 405–415. <https://doi.org/10.1137/19M130100X>

Idea of the Arnoldi-type construction of the polynomial basis in `code/simplex_cubature.py`.

> Vandermonde matrices are exponentially ill-conditioned, rendering the familiar “polyval(polyfit)” algorithm for polynomial interpolation and least-squares fitting ineffective at higher degrees. We show that Arnoldi orthogonalization fixes the problem. This amounts to on-the-fly construction of discrete orthogonal polynomials by Stieltjes orthogonalization.

### J. Jaśkowiec, N. Sukumar: High-order symmetric cubature rules for tetrahedra and pyramids. Int. J. Numer. Methods Eng. 122 (2021) 148–171. <https://doi.org/10.1002/nme.6528>

Fully symmetric tetrahedron and pyramid rules, stored in the family `jaskowiec_sukumar_2020`. The pyramid tables are from the [MIT-licensed numerical transcription by John Burkardt](https://people.sc.fsu.edu/~jburkardt/py_src/pyramid_jaskowiec_rule/pyramid_jaskowiec_rule.html) of the published data. Pyramid counts for degrees 2–20 in N_Lit follow Table 6 of Diallo and Worku (2026), column [8].

> In this article, we present an algorithm to construct high‐order fully symmetric cubature rules for tetrahedral and pyramidal elements, with positive weights and integration points that are in the interior of the domain. Cubature rules are fully symmetric if they are invariant to affine transformations of the domain. We divide the integration points into symmetry orbits where each orbit contains all the points generated by the permutation stars. These relations are represented by equality constraints. The construction of symmetric cubature rules require the solution of nonlinear polynomial equations with both inequality and equality constraints. For higher orders, we use an algorithm that consists of five sequential phases to produce the cubature rules. In the literature, symmetric numerical integration rules are available for the tetrahedron for orders p = 1–10, 14, and for the pyramid up to p = 10. We have obtained fully symmetric cubature rules for both of these elements up to order p = 20. Numerical tests are presented that verify the polynomial‐precision of the cubature rules. Convergence studies are performed for the integration of exponential, weakly singular, and trigonometric test functions over both elements with flat and curved faces. With increase in p, improvements in accuracy is realized, though nonmonotonic convergence is observed.

### J. Jaśkowiec, N. Sukumar: Addendum to the paper “High-order symmetric cubature rules for tetrahedra and pyramids”. Int. J. Numer. Methods Eng. 122 (2021) 1875–1883. <https://doi.org/10.1002/nme.6600>

Addendum to the previous entry. Its cube rules that could be proven with interval arithmetic are stored in the families `jaskowiec_sukumar_2021` (fully symmetric, odd degrees 5 to 21; degree 3 with 6 boundary nodes is left out because its interval proof does not succeed) and `jaskowiec_sukumar_2021_nonsym` (non-symmetric, degrees 1 to 4, 6, 8 and 10 to 20; degrees 5, 7 and 9 are left out because their interval proofs do not succeed due to rank-deficient or vanishing-weight configurations), made by `code/import_jaskowiec_2021_cube.py`. The same families also cover symmetric prism and nonsymmetric prism/pyramid tables from the authors’ original 128-digit supplemental archive.

> In Jaśkowiec and Sukumar (Int J Numer Methods Eng, doi: 10.1002/nme.6528, 2020), we presented high‐order (p = 2–20) symmetric cubatures rules for tetrahedra and pyramids. This algorithm was sensitive to the initial location of the cubature nodes, and it did not converge for p > 11 over prisms and hexahedra (cubes). In this addendum, we resolve this issue and obtain high‐order symmetric rules over prisms and cubes. For the prism, we use the initial guess for the cubature rule as the tensor product of a cubature rule over a triangle and a univariate Gauss quadrature rule, and for the cube the initial guess is the tensor product of univariate Gauss quadrature rules. Verification and convergence tests are presented to affirm the accuracy of the cubature rules. On applying the cubature algorithm described in Jaśkowiec and Sukumar (Int J Numer Methods Eng, 121(11), 2418–2436, 2020), we also construct nonsymmetric high‐order (p = 2–20) cubature rules over prisms, cubes, and pyramids. In the supplementary materials, all cubature rules (128 digits of precision) are provided in a text file and in  format.

### C. V. Frontin, G. S. Walters, F. D. Witherden, C. W. Lee, D. M. Williams, D. L. Darmofal: Foundations of space-time finite element methods: Polytopes, interpolation, and integration. Appl. Numer. Math. 166 (2021) 92–113. <https://doi.org/10.1016/j.apnum.2021.03.019>

Fully symmetric positive interior rules on the tesseract (degrees 3–17) and the pentatope (degrees 2–16), family `frontin_2021`, made by `code/import_frontin_2021.py`; its counts are in the column N_Lit of the domains tesseract and pentatope. The rules for the tetrahedral prism are not used (the atlas has no such domain).

> The main purpose of this article is to facilitate the implementation of space-time finite element methods in four-dimensional space. In order to develop a finite element method in this setting, it is necessary to create a numerical foundation, or equivalently a numerical infrastructure. This foundation should include a collection of suitable elements (usually hypercubes, simplices, or closely related polytopes), numerical interpolation procedures (usually orthonormal polynomial bases), and numerical integration procedures (usually quadrature rules). It is well known that each of these areas has yet to be fully explored, and in the present article, we attempt to directly address this issue. We begin by developing a concrete, sequential procedure for constructing generic four-dimensional elements (4-polytopes). Thereafter, we review the key numerical properties of several canonical elements: the tesseract, tetrahedral prism, and pentatope. Here, we provide explicit expressions for orthonormal polynomial bases on these elements. Next, we construct fully symmetric quadrature rules with positive weights that are capable of exactly integrating high-degree polynomials, e.g. up to degree 17 on the tesseract. Finally, the quadrature rules are successfully tested using a set of canonical numerical experiments on polynomial and transcendental functions.

### G. Chuluunbaatar, O. Chuluunbaatar, A. A. Gusev, S. I. Vinitsky: PI-type fully symmetric quadrature rules on the 3-, …, 6-simplexes. Comput. Math. Appl. 124 (2022) 89–97. <https://doi.org/10.1016/j.camwa.2022.08.016>

Fully symmetric rules of the triangle and the tetrahedron up to degree 20 and of the pentatope (4-simplex) up to degree 16, stored in the family `chuluunbaatar_2022` (`code/import_chuluunbaatar_2022.py` for the pentatope); the tetrahedron counts are tabulated in `code/simplex_cubature.py` and are in the column N_Lit.

Summary in our own words, the publisher's abstract is not reproduced: the paper gives fully symmetric quadrature rules with positive weights and nodes inside the simplex (PI type): up to order 20 on the tetrahedron, 16 on the 4-simplex and 10 on the 5- and 6-simplexes. The node counts do not exceed the known ones and most rules are new. They were computed with modified Levenberg-Marquardt methods for nonlinear equations with convex constraints, first in FORTRAN to 25 digits and then refined to 50 digits in MAPLE.

### N. Takaki, G. W. Forbes, J. P. Rolland: Schemes for cubature over the unit disk found via numerical optimization. J. Comput. Appl. Math. 407 (2022) 114076. <https://doi.org/10.1016/j.cam.2021.114076>

Rules for the unit disk with uniform weight, degrees 17 to 77 (odd), stored in the family `takaki_2022`, made by `code/import_disk_takaki.py`; they are in the column N_Lit of the domain disk.

> Cubature schemes, in this case for uniformly weighted integration over the unit disk, enable exact evaluation of numerical integrals of polynomials but have been explicitly constructed for only low or moderate degrees. In this paper, cubature formulae are discovered for a wider range of degrees by leveraging numerical optimization. These results include a degree-17 cubature scheme with fewer points than existing solutions and up to a degree-77 solution with 1021 cubature points. Optimization heuristics and patterns in the distributions of cubature points are discussed, which serve as vital guides in this work. For example, these heuristics leverage a connection to circle-packing configurations to facilitate the discovery of fully symmetric cubature schemes.

### J.-B. Bellet, M. Brachet, J.-P. Croisille: Quadrature and symmetry on the Cubed Sphere. J. Comput. Appl. Math. 409 (2022) 114142. <https://doi.org/10.1016/j.cam.2022.114142>

Cited by the symmetric polyhedral sphere literature family for quadrature on projected cube grids. A grid alone is not taken as an exact rule.

> Summary in our own words: The article develops integration formulas based on interpolation in a spherical harmonic subspace associated with cubed-sphere nodes and investigates their behavior using the symmetry of the grid.

### A. Slobodkins, J. Tausch: A node elimination algorithm for cubature of high-dimensional polytopes. Comput. Math. Appl. 144 (2023) 229–236 (arXiv:2207.10737, 2022). <https://doi.org/10.1016/j.camwa.2023.06.001>

Ranking of the nodes by the norm of the minimum-norm linearised correction, used in `code/` and in the GPU search. The published cubature rules are included in the literature family for polytopes.

> Node elimination is a numerical approach to obtain cubature rules for the approximation of multivariate integrals. Beginning with a known cubature rule, nodes are selected for elimination, and a new, more efficient rule is constructed by iteratively solving the moment equations. This paper introduces a new criterion for selecting which nodes to eliminate that is based on a linearization of the moment equation. In addition, a penalized iterative solver is introduced, that ensures that weights are positive and nodes are inside the integration domain. A strategy for constructing an initial quadrature rule for various polytopes in several space dimensions is described. High efficiency rules are presented for two, three and four dimensional polytopes. The new rules are compared with rules that are obtained by combining tensor products of one dimensional quadrature rules and domain transformations, as well as with known analytically constructed cubature rules.

### T. Tanaka: Efficient spherical quadrature rules with positive weights. Zenodo dataset (2023), version 1. <https://doi.org/10.5281/zenodo.10042399>

Positive-weight rules on the unit sphere; the published dataset refers to the work of Gräf (2013). The atlas uses its tabulated polar and azimuthal angles and corresponding weights.

> No abstract available (dataset description: the deposit provides positive spherical quadrature with tabulated angular points and weights for even algebraic degrees up to 100).

### Z. A. Worku, J. E. Hicken, D. W. Zingg: Quadrature rules on triangles and tetrahedra for multidimensional summation-by-parts operators. J. Sci. Comput. 101(1) (2024), article 24. <https://doi.org/10.1007/s10915-024-02656-5> (Preprint: <https://arxiv.org/abs/2311.15576>).

Cited by the `boundary_collocated` (`SBP`) family and `code/sbp_collocated.py` for the diagonal-E summation-by-parts boundary-collocated quadrature formulation on triangles and tetrahedra (facet nodes coinciding with Gauss–Lobatto or Gauss–Legendre facet rules); the published rules are stored in the family `worku_hicken_zingg_sbp_2024` (triangle degrees 1 to 20 with Gauss and Gauss–Lobatto facet rules and 2 to 60 with Lobatto edge nodes, tetrahedron degrees 1 to 10 and 2 to 40 with boundary nodes; made by `code/import_burkardt_rules.py`, sources `sbp_tri_lg`, `sbp_tri_lgl`, `sbp_tet`, `sbp_pbtri`, `sbp_pbtet`).

> Multidimensional diagonal-norm summation-by-parts (SBP) operators with collocated volume and facet nodes, known as diagonal-$ \mathsf{E} $ operators, are attractive for entropy-stable discretizations from an efficiency standpoint. However, there is a limited number of such operators, and those currently in existence often have a relatively high node count for a given polynomial order due to a scarcity of suitable quadrature rules. We present several new symmetric positive-weight quadrature rules on triangles and tetrahedra that are suitable for construction of diagonal-$ \mathsf{E} $ SBP operators. For triangles, quadrature rules of degree one through twenty with facet nodes that correspond to the Legendre-Gauss-Lobatto (LGL) and Legendre-Gauss (LG) quadrature rules are derived. For tetrahedra, quadrature rules of degree one through ten are presented along with the corresponding facet quadrature rules. All of the quadrature rules are provided in a supplementary data repository. The quadrature rules are used to construct novel SBP diagonal-$ \mathsf{E} $ operators, whose accuracy and maximum timestep restrictions are studied numerically.

### Y. Xu: Minimal cubature rules and Koornwinder polynomials. arXiv:2407.09903 (2024). <https://arxiv.org/abs/2407.09903>

Theorem 3.1 states Möller's bound with the structural matrices of the three-term relation; cited in the documentation.

> In his classical paper [5], Koornwinder studied a family of orthogonal polynomials of two variables, derived from symmetric polynomials. This family possesses a rare property that orthogonal polynomials of degree $n$ have $n(n+1)/2$ real common zeros, which leads to important examples in the theory of minimal cubature rules. This paper aims to give an account of the minimal cubature rules of two variables and examples originating from Koornwinder polynomials, and we will also provide further examples.

### Z. A. Worku, J. E. Hicken, D. W. Zingg: Quadrature rules on triangles and tetrahedra for multidimensional summation-by-parts operators. J. Sci. Comput. 101(1) (2024), article 24. <https://doi.org/10.1007/s10915-024-02656-5> (Preprint: <https://arxiv.org/abs/2311.15576>).

Cited by the `boundary_collocated` (`SBP`) family and `code/sbp_collocated.py` for the diagonal-E summation-by-parts boundary-collocated quadrature formulation on triangles and tetrahedra (facet nodes coinciding with Gauss–Lobatto or Gauss–Legendre facet rules); the published rules are stored in the family `worku_hicken_zingg_sbp_2024` (triangle degrees 1 to 20 with Gauss and Gauss–Lobatto facet rules and 2 to 60 with Lobatto edge nodes, tetrahedron degrees 1 to 10 and 2 to 40 with boundary nodes; made by `code/import_burkardt_rules.py`, sources `sbp_tri_lg`, `sbp_tri_lgl`, `sbp_tet`, `sbp_pbtri`, `sbp_pbtet`).

> Multidimensional diagonal-norm summation-by-parts (SBP) operators with collocated volume and facet nodes, known as diagonal-$ \mathsf{E} $ operators, are attractive for entropy-stable discretizations from an efficiency standpoint. However, there is a limited number of such operators, and those currently in existence often have a relatively high node count for a given polynomial order due to a scarcity of suitable quadrature rules. We present several new symmetric positive-weight quadrature rules on triangles and tetrahedra that are suitable for construction of diagonal-$ \mathsf{E} $ SBP operators. For triangles, quadrature rules of degree one through twenty with facet nodes that correspond to the Legendre-Gauss-Lobatto (LGL) and Legendre-Gauss (LG) quadrature rules are derived. For tetrahedra, quadrature rules of degree one through ten are presented along with the corresponding facet quadrature rules. All of the quadrature rules are provided in a supplementary data repository. The quadrature rules are used to construct novel SBP diagonal-$ \mathsf{E} $ operators, whose accuracy and maximum timestep restrictions are studied numerically.

### Y. Xu: Minimal cubature rules and Koornwinder polynomials. arXiv:2407.09903 (2024). <https://arxiv.org/abs/2407.09903>

Theorem 3.1 states Möller's bound with the structural matrices of the three-term relation; cited in the documentation.

> In his classical paper [5], Koornwinder studied a family of orthogonal polynomials of two variables, derived from symmetric polynomials. This family possesses a rare property that orthogonal polynomials of degree $n$ have $n(n+1)/2$ real common zeros, which leads to important examples in the theory of minimal cubature rules. This paper aims to give an account of the minimal cubature rules of two variables and examples originating from Koornwinder polynomials, and we will also provide further examples.

### J.-B. Bellet, M. Brachet, J.-P. Croisille: Quadrature on the cubed sphere: the low resolution case. Preprint, 21 November 2024. <https://jeanpierre-croisille.fr/images/document/publication/optimalQuadrature_20241121.pdf>

Cited by the symmetric polyhedral sphere literature family for the explicit low-resolution cubed-sphere rules.

> Summary in our own words: The preprint uses the geometry of the first four equiangular cubed-sphere grids to obtain explicit positive integration weights, establishing exactness through degree four times the grid resolution minus one. The construction uses integrated Lagrange polynomials.

### C. Langlois, T. van Putten, H. Bériot, E. Deckers: Frugal numerical integration scheme for polytopal domains. Engineering with Computers 41 (2025), 1211–1224 (online 2024). <https://doi.org/10.1007/s00366-024-02080-1>

The `polyquad` family uses the authors' Python implementation through `code/generate_polyquad.py`.

> The method avoids subdividing polygons and polyhedra by selecting quadrature nodes on a surrounding Cartesian box. Analytic monomial integrals determine weights via moment matching; the expensive QR factorization is reusable across shapes at a given degree.

### Z. A. Worku, J. E. Hicken, D. W. Zingg: Very high-order symmetric positive-interior quadrature rules on triangles and tetrahedra. J. Comput. Appl. Math. 472 (2026) 116782. <https://doi.org/10.1016/j.cam.2025.116782> (Preprint: <https://arxiv.org/abs/2409.02027>).

Fully symmetric rules up to degree 84 (triangle) and 40 (tetrahedron); comparison counts and elimination idea cited in `code/simplex_cubature.py`; its tetrahedron counts for the degrees 21 to 40 and its triangle counts for the degrees 31 to 50 are in the column N_Lit; its triangle counts for the degrees 51 to 84 (from the published data files) are in the column N_Lit as well; the triangle rules of the degrees 31 to 82 and 84 (without 80) and the tetrahedron rules of the degrees 21 to 40 that could be proven with interval arithmetic are stored in the family `worku_hicken_zingg_2024` (the tetrahedron degrees 21 to 30 and the triangle degrees 51 to 84 made by `code/import_burkardt_rules.py`). The efficiency figure for triangles and tetrahedra uses the node-count estimates and efficiency ratio in Section 2.1.

> We present novel fully-symmetric quadrature rules with positive weights and strictly interior nodes of degrees up to 84 on triangles and 40 on tetrahedra. Initial guesses for solving the nonlinear systems of equations needed to derive quadrature rules are generated by forming tensor-product structures on quadrilateral/hexahedral subdomains of the simplices using the Legendre-Gauss nodes on the first half of the line reference element. In combination with a methodology for node elimination, these initial guesses lead to the development of highly efficient quadrature rules, even for very high polynomial degrees. Using existing estimates of the minimum number of quadrature points for a given degree, we show that the derived quadrature rules on triangles and tetrahedra are more than 95% and 80% efficient, respectively, for almost all degrees. The accuracy of the quadrature rules is demonstrated through numerical examples.

### M. Diallo, Z. A. Worku: High-order symmetric positive interior quadrature rules on two and three dimensional domains. arXiv:2601.14488 (2026). <https://arxiv.org/abs/2601.14488>

Fully symmetric square, cube and pyramid rules, family `diallo_worku_2026` (square up to degree 77, the degrees 53 to 77 made by `code/import_burkardt_rules.py`; cube up to degree 45, pyramid degrees 1–30 via `code/import_pyramid_dw.py` and Table 6 counts through degree 30 in N_Lit); priority order of the orbit elimination in `code/cubature_search.py`; its counts are in the column N_Lit.

> Fully symmetric positive interior (f-SPI) quadrature rules are key building blocks for high-order discretizations of partial differential equations, yet high-degree rules with few nodes remain scarce on reference elements commonly used in mesh generation. We construct new f-SPI rules on the square, cube, prism, and pyramid by coupling a variable parameterization that enforces positivity and interiority with an efficient Levenberg-Marquardt optimization and a symmetry-aware node-reduction strategy that eliminates and collapses orbits, allowing transitions between symmetry types. The resulting rules achieve degrees up to 77 on the square, 45 on the cube, and 30 on the prism and pyramid, and for most degrees use fewer nodes than previously published f-SPI quadrature rules. Verification tests demonstrate comparable accuracy to existing rules. Complete node and weight data are also provided.

### J. Pinkse: Positive weight Hermite and Legendre quadrature rules. arXiv:2609.26840 (2026). <https://arxiv.org/abs/2609.26840>

Positive-weight cubature for the square, cube and tesseract and Gaussian-weighted plane, space and hyperspace, stored in the family `pinkse_2026`. The analytic standard-normal-to-Gaussian normalization changes coordinates by 1/√2 and weights by π^(d/2). Each published rule retains its documented provenance.

> This paper contains new 80-digit positive-weight Gauss-Hermite and positive-weight interior-node Gauss-Legendre quadrature rules for up to five dimensions and varying polynomial degree accuracy (depending on quadrature type and dimension). Some of these rules improve on the best available rules in the literature and some offer rules where none (other than the tensor product) existed. The results were produced by combining methodology developed by previous researchers with new approaches. The full precision rules themselves are at https://doi.org/10.5281/zenodo.22881864. Software in Julia, Python, and R providing the rules is available via a package registry and/or GitHub: Quadriceps.jl (both 64-bit and 128-bit; https://github.com/NittanyLion/Quadriceps.jl), quadriceps-py (64-bit only; https://github.com/NittanyLion/quadriceps-py), and quadriceps-r (64-bit only; https://github.com/NittanyLion/quadriceps-r). The software used to create these rules is available via PositiveWeightQuadratureSolvers.jl (https://github.com/NittanyLion/PositiveWeightQuadratureSolvers.jl). The replication package is at QuadricepsReplicationPackage.jl (https://github.com/NittanyLion/QuadricepsReplicationPackage.jl). A snapshot of all five packages is archived at https://doi.org/10.5281/zenodo.22883240.

### C. Shukla: Two cubature rules for the hypercube, with independent verification. Zenodo dataset (2026). <https://doi.org/10.5281/zenodo.24085371>

Centrally symmetric PI rule of degree 7 on the tesseract with 52 nodes, stored in the family `shukla_2026` (made by `code/import_shukla_2026.py`). The 5D rule of the dataset is not used (the atlas has no 5D domain).

> Explicit nodes and weights for two positive interior cubature rules for the uniform measure on the hypercube: a 31-node rule of degree 5 on [-1,1]^5, which attains Moller's lower bound and is therefore minimal, and a 52-node rule of degree 7 on [-1,1]^4. Both have strictly positive weights and all nodes strictly interior, and both node sets are centrally symmetric. A standard-library checker verifies every monomial of the stated degree against exact rational targets, and a second script evaluates Moller's bound. Priority against the earlier cubature literature has not been established and no novelty is claimed.
### C. Vander Galien: Twenty-one fully symmetric quadrature rules with positive weights and interior nodes for the tetrahedron and triangular prism. Zenodo dataset, version 1.1 (2026). <https://doi.org/10.5281/zenodo.25200184>

Fully symmetric PI tetrahedron rules; the tetrahedron rules of the degrees 21 and 24 to 40 are stored in the family `vandergalien_2026` (made by `code/import_burkardt_rules.py`, source `tetra_vg`). The author states that AI models found the rules and checked them. The triangular prism rules of the dataset are not used (they guarantee total-degree exactness only).

> Version 1.1 adds 15 fully symmetric tetrahedron rules with positive weights and strictly interior nodes, one for each total degree from 26 through 40. Each uses fewer points than the smallest fully symmetric positive-weight rule we found on the closed tetrahedron as of 14 December 2026. At degrees 26–31 and 40 the saving also holds across all symmetry classes. The six rules from version 1.0 remain unchanged. The triangular prism rules guarantee total-degree exactness only. PyFR and Basix default prism quadrature require tensor-product exactness. The dataset includes symmetry orbits, decimal and binary64 tables, interval certificates and verification code. The certificates prove that exact rules exist near the rounded values.

### I. M. Fedotova, M. I. Medvedeva, A. S. Katsunova: Methods for constructing invariant cubature formulas for integrals over the surface of a torus in R^3. Vestnik Rossiiskikh Universitetov. Matematika 29(146) (2024) 218-228. <https://doi.org/10.20310/2686-9667-2024-29-146-218-228>

Section 1 uses the reflection group D2 × Z2 (two perpendicular vertical mirror planes and the horizontal mirror). The Atlas adopts this finite eligibility convention for symmetric torus rules. Invariant degree 5 and 7 rules with 18 and 36 nodes for the torus surface; the atlas torus has ring radius 2 and tube radius 1 (ratio 2), the paper tabulates ratios 1, 2 and 100. The rules of ratio 2 are stored in the family `fedotova_2024` (made by `code/import_torus_fedotova.py`). The printed numbers have 4 digits, so they are refined by Newton iteration on the exact moment equations. Together with the following two papers (same authors, CC BY).

> The article proposes invariant cubature formulas of degree 5 and 7 for the surface of a torus with a number of nodes close to the minimum, and studies how nodes and coefficients depend on the ratio of the radii.

### I. M. Fedotova, M. I. Medvedeva, A. S. Katsunova: Features of constructing invariant cubature formulas of high degree of accuracy for approximate integration over the surface of a torus. Mat. Struct. Model. 2024, No. 2 (70), 29-41. <https://doi.org/10.24147/2222-8772.2024.2.29-41>

Invariant degree 11 rule with 112 nodes (group D8 x Z2) and degree 13 rules with 144 nodes for several ratios of the radii; the degree 11 rule of ratio 2 is stored in the family `fedotova_2024`. The degree 13 rules exist only for small ratios (1 and 1.25) and are not stored.

> Invariant cubature formulas of degree 11 and 13 for the torus in R^3 are constructed and an algorithm is described.

### I. M. Fedotova, M. I. Medvedeva, A. S. Katsunova: An algorithm for constructing minimal cubature formulas of degree 2 for integrals over the surface of a torus in R^3. Mat. Struct. Model. 2025, No. 3 (75), 80-89. <https://doi.org/10.24147/2222-8772.2025.3.80-89>

Minimal degree 2 rule with 4 nodes for the ratio 2, stored in the family `fedotova_2025` (made by `code/import_torus_fedotova.py`).

> A general algorithm for minimal degree 2 cubature formulas with 4 nodes for the torus surface by the reproducing kernel method, for ratios of the radii from 1 up to 8000.

### A. T. Zaidi: Mineur's method revisited: exact cubature formulas on the square and certified formulas through degree 23. Preprint (2026). <https://www.preprints.org/manuscript/202612.0607>

Reference for certified fully symmetric square cubature formulas. Theorems 6.6 and 7.1 distinguish a proven lower bound and a balanced feasible orbit-count estimate.

> Revisits symmetric square cubature, derives orbit restrictions and counts, and certifies positive closed-domain rules through degree 23.

### Online collections (no date)

### Z. Cheng, D. Yu: Positive cubature on S²: low-degree rigidity and uniform bounds. arXiv:2609.40210 (2026). <https://arxiv.org/abs/2609.40210>

Theorems 1.1–1.2 and Section 4 establish global lower bounds for positive cubature on S², independent of symmetry. In particular, degree-seven and degree-nine minimum node counts are 22 and 32. The stated degree-eight conjecture is not a proven bound.

> Summary: a hemisphere-rank argument excludes one node beyond the Fisher bound, and known constructions give exact low-degree minimum values. The work gives constructive upper bounds and explicit lower bounds using spherical kernels.

### D. V. Gorbachev: Parametric Families of Minimal Positive Cubature Formulas of Degrees 4 and 6 on the 2-Sphere. arXiv:2610.14287 (2026). <https://arxiv.org/abs/2610.14287>

The paper reproduces Popov's exact formulas and proves the minimum positive node count 18 for degree six. Its rational Legendre coefficients and positivity argument are used for that exact lower bound.

> Summary: the paper analyzes deformation families of minimal positive spherical formulas and gives an elementary lower-bound proof for degree six.

### L. M. Faria, Z. Moitier: HAdaptiveIntegration.jl: Adaptive numerical integration over simplices and orthotopes. J. Open Source Software 11(126) (2026), 10833. <https://doi.org/10.21105/joss.10833>

Published embedded cubature rules reproduced in the Cools–Haegemans, Berntsen–Espelid, Genz–Malik and Grundmann–Möller families.

> Summary: a Julia package for adaptive integration on simplices and orthotopes supports reusable embedded cubature pairs.

A. Sommariva: Cubature rules on the triangle (simplex). University of Padova, online sets with 26 cited sources; the page shows no date. <https://www.math.unipd.it/~alvise/SETS_CUBATURE_TRIANGLE/rules_triangle.html> Online collection used for comparison.

J. Burkardt: Quadrature rule collections (cube_arbq_rule, tetrahedron_jaskowiec_rule, triangle_wandzura_rule and more). Online collection. <https://people.math.sc.edu/Burkardt/f_src/cube_arbq_rule/cube_arbq_rule.html> Online collection used for comparison.

### I. Pihlajamaa and contributors: CubatureRules.jl. Julia package, MIT licence (2026). <https://github.com/IlianPihlajamaa/CubatureRules.jl>

Its seed tables of fully symmetric positive interior rules for the triangle, square, disk and ball are stored in the family `pihlajamaa_2026` (made by `code/import_cubaturerules_seeds.py`); only rules with fewer nodes than the fully symmetric atlas rules at the time of the import are used.

> No abstract available

## 2. Tried, not worthwhile

### M. A. Taylor, B. A. Wingate, L. P. Bos: Several new quadrature formulas for polynomial integration in the triangle. arXiv:math/0501496 (2005). <https://arxiv.org/abs/math/0501496>

Asymmetric triangle rules; not used in the atlas.

> We present several new quadrature formulas in the triangle for exact integration of polynomials. The points were computed numerically with a cardinal function algorithm which imposes that the number of quadrature points $N$ be equal to the dimension of a lower dimensional polynomial space. Quadrature forumulas are presented for up to degree $d=25$, all which have positive weights and contain no points outside the triangle. Seven of these quadrature formulas improve on previously known results.

### B. Bajnok: [Orbits of the hyperoctahedral group as Euclidean designs](https://arxiv.org/abs/2406.04023). J. Algebraic Combinatorics 25 (2007), 375–397.

Corollary 9, parts 2 and 3, gives candidate orbit layouts for a 3D shell and 4D ball. The necessary radial moment equations for the specified uniform domains are incompatible with those layouts. No direct import.

> Classifies the strengths of weighted Euclidean designs supported on generalized hyperoctahedra, using invariant harmonic polynomials, and exhibits several tight designs on concentric spheres.

## 3. Not used yet

### Ph. Delsarte, J. M. Goethals, J. J. Seidel: Spherical codes and designs. Geometriae Dedicata 6 (1977), 363–388. <https://doi.org/10.1007/BF03187604>

Fisher-type cardinality bounds for spherical designs, a candidate for the equal-weight lower-bound display.

> No abstract available.

### R. Cools, A. Haegemans: Optimal addition of knots to cubature formulae for planar regions. Numer. Math. 49 (1986), 269–274. <https://doi.org/10.1007/BF01389629>

Embedded planar cubature construction; the disk formulas remain a potential literature addition.

> Summary: the paper considers how to extend a planar cubature formula by adding as few knots as possible.

### R. Cools, A. Haegemans: Construction of sequences of embedded cubature formulae for circular symmetric planar regions. In: Numerical Integration (1987), 165–172. <https://doi.org/10.1007/978-94-009-3889-2_16>

Nested disk rules remain a potential literature addition.

> No abstract available.

### G. Alefeld, A. Gienger, F. Potra: Efficient numerical validation of solutions of nonlinear systems. SIAM J. Numer. Anal. 31 (1994) 252–260. <https://doi.org/10.1137/0731013>

Numerical validation of solutions of nonlinear systems. `tools/verify_rigorous.py` already contains a Krawczyk test; not used.

> A new stopping criterion for Newton’s method is derived by combining the properties of the Krawczyk operator and a corollary of the Newton–Kantorovich theorem. When this criterion is satisfied the authors use the last three Newton iterates to compute an interval vector that is very likely to contain a solution of the given nonlinear system. The existence of such a solution is tested using Krawczyk’s operator. Furthermore, each element from this interval vector considered as an approximation to the solution has a relative error that is of the order of the machine precision. Extensive numerical testing has shown that the proposed method has very good practical performance.

### J. Korevaar, J. L. H. Meyers: Chebyshev-type quadrature on multidimensional domains. Journal of Approximation Theory 79 (1994), 144–164. <https://doi.org/10.1006/jath.1994.1119>

Equal-weight multidimensional quadrature estimates, a candidate reference for family-dependent node-count bounds.

> Studies the required number of equal-weight quadrature samples as the polynomial degree increases on various regions.

### Y. Xu: [Orthogonal polynomials and cubature formulae on spheres and on balls](https://doi.org/10.1137/S0036141096307357). SIAM J. Math. Anal. 29 (1998), 779–793.

Theorems 4.1–4.2 relate cubature on the sphere and ball with reflection-symmetric weights. A uniform full-sphere formula projects to the ball with the inverse square-root boundary density, not directly to uniform-volume cubature with the atlas theoretical weights.

> Summary: orthogonal polynomials and cubature formulas on balls and spheres are linked by coordinate projections and symmetric extensions of the weight function.

### S. De, K. J. Bathe: [The method of finite spheres](https://doi.org/10.1007/s004660050481). Computational Mechanics 25 (2000), 329–345.

Two-dimensional annular-sector product quadrature; no compact three-dimensional shell rules to import.

> Describes a meshless discretization with local spherical integration regions, Gaussian product rules for sectors, and numerical examples.

### G. Petrova: Cubature formulae for spheres, simplices and balls. J. Comput. Appl. Math. 162 (2004), 483–496. <https://doi.org/10.1016/j.cam.2003.08.036>

Uses integrals over concentric balls or spheres instead of point evaluations. Not a direct point-rule import.

> Derives Gaussian formulas exact on polyharmonic functions and gives error bounds for smooth functions.

### J. Eriksson, P.-Å. Wedin, M. E. Gulliksson, I. Söderkvist: Regularization methods for uniformly rank-deficient nonlinear least-squares problems. J. Optim. Theory Appl. 127 (2005) 1–26. <https://doi.org/10.1007/s10957-005-6389-0>

Rank-deficient nonlinear least squares problems; not used yet.

Summary in our own words, the publisher's abstract is not reproduced: Levenberg-Marquardt and similar methods run into trouble when the Jacobian is rank-deficient or very ill-conditioned at the solution. The paper studies uniformly rank-deficient problems, where the Jacobian has the same deficient rank near a solution, so the solution is not locally unique, and presents two techniques, a minimum-norm solution and Tikhonov regularisation, with optimality conditions, algorithms, convergence results and numerical experiments. The ideas extend to more general rank-deficient or ill-conditioned problems.

### M. A. Taylor, B. A. Wingate, L. P. Bos: A cardinal function algorithm for computing multivariate quadrature points. SIAM J. Numer. Anal. 45 (2007) 193–205. <https://doi.org/10.1137/050625801>

Different construction of quadrature points (cardinal functions instead of node elimination); not used.

> We present a new algorithm for numerically computing quadrature formulas for arbitrary domains which exactly integrate a given polynomial space. An effective method for constructing quadrature formulas has been to numerically solve a nonlinear set of equations for the quadrature points and their associated weights. Symmetry conditions are often used to reduce the number of equations and unknowns. Our algorithm instead relies on the construction of cardinal functions and thus requires that the number of quadrature points N be equal to the dimension of a prescribed lower dimensional polynomial space. The cardinal functions allow us to treat the quadrature weights as dependent variables and remove them, as well as an equivalent number of equations, from the numerical optimization procedure. We give results for the triangle, where for all degrees $d \le 25$, we find quadrature formulas of this form which have positive weights and contain no points outside the triangle. Seven of these quadrature formulas improve on previously known results.

### C. Ahrens, G. Beylkin: Rotationally invariant quadratures for the sphere. Proc. R. Soc. A 465 (2009), 3103–3125. <https://doi.org/10.1098/rspa.2009.0104>

McLaren efficiency for spherical quadrature (Eq. 3.5), a candidate for the efficiency display.

> Constructs compact quadratures invariant under icosahedral rotations and studies their associated representations and algorithms.

### M. Hirao, M. Sawa: [On Minimal Cubature Formulae of Small Degree for Spherically Symmetric Integrals](https://doi.org/10.1137/070711207). SIAM J. Numer. Anal. 47 (2009), 3195–3211.

Structural characterization of minimal radial cubature; not used yet.

> Connects extremal cubature formulas for symmetric radial integrals with Euclidean designs, including restrictions on node radii and examples of nonexistence.

### E. Bannai, E. Bannai, M. Hirao, M. Sawa: [Cubature formulas in numerical analysis and Euclidean tight designs](https://doi.org/10.1016/j.ejc.2009.03.035). European J. Combin. 31 (2010), 423–441.

The designs in Sections 3.3 and 3.4 are candidates for layered shell and ball initializations, not direct uniform-volume cubature imports.

> Discusses the relationship between tight Euclidean designs and minimal cubature, classifies certain two-sphere configurations, and considers the inverse problem of finding a compatible radial measure.

### G. Kerkyacharian, G. Kyriazis, E. Le Pennec, P. Petrushev, D. Picard: [Inversion of noisy Radon transform by SVD based needlets](https://arxiv.org/abs/0809.3332). Appl. Comput. Harmon. Anal. 28 (2010), 24–45. <https://doi.org/10.1016/j.acha.2009.06.001>.

Section 3.2.5 gives an upper-hemisphere construction for uniform ball cubature, with the projected weights multiplied by the last coordinate. An equal-weight hemisphere formula of precision n+1 would yield degree n with weights proportional to the square root of one minus squared radius, exactly the ball theoretical-weight relation. The existence result allows variable hemisphere weights, so it is not an explicit equal-weight hemisphere table.

> Summary: the authors discretize a localized needlet construction for Radon inversion using positive cubature on the ball, obtained by projecting suitable upper-hemisphere nodes.

### R. Peled: Simple universal bounds for Chebyshev-type quadratures. Journal of Approximation Theory 162 (2010), 2317–2348. <https://arxiv.org/abs/0903.4625>

Theorem 1.6 states Bernstein's finite Gaussian-weight bound; a candidate for equal-weight node-count lower bounds via affine marginals.

> Derives general upper and lower bounds for equal-weight moment matching and discusses randomized constructions and multivariate examples.

### J. W. Helton, J. Nie: A semidefinite approach for truncated K-moment problems. arXiv:1105.0410 (2011). <https://arxiv.org/abs/1105.0410>

Flat-extension test for the moment problem; not used (the semidefinite programs are too large for rules with several hundred nodes).

> A truncated moment sequence (tms) of degree d is a vector indexed by monomials whose degree is at most d. Let K be a semialgebraic set.The truncated K-moment problem (TKMP) is: when does a tms y admit a positive Borel measure supported? This paper proposes a semidefinite programming (SDP) approach for solving TKMP. When K is compact, we get the following results: whether a tms y of degree d admits a K-measure or notcan be checked via solving a sequence of SDP problems; when y admits no K-measure, a certificate will be given; when y admits a K-measure, a representing measure for y would be obtained from solving the SDP under some necessary and some sufficient conditions. Moreover, we also propose a practical SDP method for finding flat extensions, which in our numerical experiments always finds a finitely atomic representing measure for a tms when it admits one.

### I. C. F. Ipsen, C. T. Kelley, S. R. Pope: Rank-deficient nonlinear least squares problems and subset selection. SIAM J. Numer. Anal. 49 (2011) 1244–1266. <https://doi.org/10.1137/090780882>

Treats stagnation of Levenberg–Marquardt on ill-conditioned problems and proposes subset selection; a possible addition to the LM step.

> We examine the local convergence of the Levenberg–Marquardt method for the solution of nonlinear least squares problems that are rank-deficient and have nonzero residual. We show that replacing the Jacobian by a truncated singular value decomposition can be numerically unstable. We recommend instead the use of subset selection. We corroborate our recommendations by perturbation analyses and numerical experiments.

### A. Cuyt, B. Benouahmane, Hamsapriye, I. Yaman: [Symbolic–numeric Gaussian cubature rules](https://doi.org/10.1016/j.apnum.2011.03.003). Applied Numerical Mathematics 61 (2011), 929–945.

Sections 3 and 6 use parameter-dependent directional projections and a polynomial-basis decomposition rather than a fixed set of multivariate evaluation nodes. Section 7 relates these to known Radon disk formulas; useful for projected-moment initialization but not a new independent Atlas rule.

> Summary: the paper constructs parameterized Gaussian formulas using spherical orthogonal polynomials and relates them to multivariate polynomial integration and familiar fixed-node cubatures.

### S. De Marchi, M. Marchioro, A. Sommariva: Polynomial approximation and cubature at approximate Fekete and Leja points of the cylinder. Applied Mathematics and Computation 218 (2012), 10617–10629. <https://doi.org/10.1016/j.amc.2012.04.023>

Candidate method for cylinder interpolation; the article describes extracting approximate Fekete or Leja points by matrix pivoting, not a prescribed mathematical formula with fixed nodes.

> Summary: the authors study polynomial interpolation, least-squares approximation and cubature on the product of a unit disk with an interval using discrete extremal point sets extracted from weakly admissible meshes.

### M. D. Ramazanov: [Asymptotically optimal unsaturated lattice cubature formulae with bounded boundary layer](https://doi.org/10.1070/SM2013v204n07ABEH004328). Sbornik: Mathematics 204 (2013), 1003–1027.

Lattice cubature for asymptotically small Sobolev-space error; not a fixed polynomial-exact rule. No atlas rule imported.

> Develops asymptotically optimal lattice weights with a bounded boundary layer for smooth domains and discusses uniform convergence across Sobolev smoothness classes.

### B. Vioreanu, V. Rokhlin: Spectra of multiplication operators as a numerical tool. SIAM J. Sci. Comput. 36 (2014) A267–A288. <https://doi.org/10.1137/110860082>

A different route to quadratures; not used.

> We introduce a numerical procedure for the construction of interpolation and quadrature formulae on bounded convex regions in the plane. The construction is based on the behavior of spectra of certain multiplication operators and leads to nodes which are inside a prescribed convex region in ${\mathbb R}^2$. The resulting interpolation schemes are numerically stable and the quadrature formulae have positive weights and almost (but not quite) optimal numbers of nodes. The performance of the algorithm is illustrated by several numerical examples.

### S.-A. Papanicolopulos: Efficient computation of cubature rules with application to new asymmetric rules on the triangle. J. Comput. Appl. Math. 304 (2016) 73–83. <https://doi.org/10.1016/j.cam.2016.03.013>

Asymmetric rules on the triangle; not used.

Summary in our own words, the publisher's abstract is not reproduced: the paper presents a method for computing cubature rules based on least-squares minimisation and orthogonal bases, applicable to any integration domain. It is tested on asymmetric rules on the triangle, including how to optimise the computation of the basis and its derivatives, and gives three new rules with fewer points than known rules of the same degree.

### A. Abdelfattah, A. Haidar, S. Tomov, J. Dongarra: Performance tuning and optimization techniques of fixed and variable size batched Cholesky factorization on GPUs. Procedia Computer Science 80 (2016) 119–130. <https://doi.org/10.1016/j.procs.2016.05.303>

Batched Cholesky factorisation on GPUs for many small systems; possibly relevant to the minimum-norm step of the search, which factorises one matrix per candidate.

> Solving a large number of relatively small linear systems has recently drawn more attention in the HPC community, due to the importance of such computational workloads in many scientific applications, including sparse multifrontal solvers. Modern hardware accelerators and their architecture require a set of optimization techniques that are very different from the ones used in solving one relatively large matrix. In order to impose concurrency on such throughput-oriented architectures, a common practice is to batch the solution of these matrices as one task offloaded to the underlying hardware, rather than solving them individually.This paper presents a high performance batched Cholesky factorization on large sets of relatively small matrices using Graphics Processing Units (GPUs), and addresses both fixed and variable size batched problems. We investigate various algorithm designs and optimization techniques, and show that it is essential to combine kernel design with performance tuning in order to achieve the best possible performance. We compare our approaches against state-of-the-art CPU solutions as well as GPU-based solutions using existing libraries, and show that, on a K40c GPU for example, our kernels are more than 2 faster.

### S. Gilboa, R. Peled: Chebyshev-type quadratures for doubling weights. Constructive Approximation 45 (2017), 193–216. <https://arxiv.org/abs/1507.01505>

Sharp asymptotic orders for equal-weight quadrature of doubling weights, including Jacobi weights; a potential reference for projected cubature bounds.

> Determines the order of the number of equiweighted nodes needed for quadrature with doubling weights.

### F. Dai, H. Feng: Chebyshev-type cubature formulas for doubling weights on spheres, balls and simplexes. arXiv:1705.04864 (2017). <https://arxiv.org/abs/1705.04864>

Equal-weight cubature cardinality scaling and existence, candidate context for the efficiency figure.

> Proves matching cardinality estimates for strict equal-weight formulas with doubling measures on spheres and related balls and simplexes.

### M. Collowald, E. Hubert: Algorithms for computing cubatures based on moment theory. Studies in Applied Mathematics (2018). <https://doi.org/10.1111/sapm.12240>

Symmetry-adapted moment theory, a candidate source for rigorous symmetry-dependent lower bounds.

> Derives symbolic and numerical methods for characterizing minimal cubature using moment theory and symmetry-adapted polynomial bases.

### C. Heitzinger, G. Pammer, S. Rigger: [Cubature Formulas for Multisymmetric Functions and Applications to Stochastic Partial Differential Equations](https://doi.org/10.1137/17M1125418). SIAM/ASA J. Uncertainty Quantification 6 (2018), 213–242.

The compressed rules require permutation-invariant integrands (Remark 3), so their node counts do not represent exactness for arbitrary polynomials. No general cubature formula imported.

> Summary: constructs positive quadratures for functions invariant under permutations of variable blocks, using invariant polynomial bases and linear programming.

### J. Bremer, H. Yang: Fast algorithms for Jacobi expansions via nonoscillatory phase functions. IMA J. Numer. Anal. 40 (2020) 2019–2051 (arXiv:1803.03889, 2018). <https://doi.org/10.1093/imanum/drz016> (arXiv: <https://arxiv.org/abs/1803.03889>).

A possible extension of the LegendrePhase reference scale to Jacobi-weighted coordinates on simplices; not implemented or tested. The paper's algorithms primarily address parameters $\alpha,\beta\in(-1/2,1/2)$, so their applicability to the simplex weights needs separate examination.

Summary in our own words: the authors exploit a slowly varying phase associated with Jacobi's equation to accelerate polynomial evaluation, forward and inverse transforms, and Gaussian quadrature construction; numerical experiments assess the algorithms.

### P. Breiding, K. Rose, S. Timme: Certifying zeros of polynomial systems using interval arithmetic. arXiv:2011.05000 (2020). <https://arxiv.org/abs/2011.05000>

Krawczyk's method for certifying solutions of square polynomial systems in HomotopyContinuation.jl. Our proof in `tools/verify_rigorous.py` uses a Krawczyk test for an underdetermined system; not used.

> We establish interval arithmetic as a practical tool for certification in numerical algebraic geometry. Our software HomotopyContinuation.jl now has a built-in function certify, which proves the correctness of an isolated nonsingular solution to a square system of polynomial equations. The implementation rests on Krawczyk's method. We demonstrate that it dramatically outperforms earlier approaches to certification. We see this contribution as powerful new tool in numerical algebraic geometry, that can make certification the default and not just an option.

### G. Ismatullaev, S. Bakhromov, R. Mirzakabilov: Construction of cubature formulas with minimal number of nodes. AIP Conference Proceedings 2365 (2021), 020019. <https://doi.org/10.1063/5.0056961>

The worked fourth- and fifth-degree constructions concern the positive quadrant with a Laguerre-type product weight; they do not supply constant-density bounded-domain cubature rules for the atlas.

> Summary: the authors use orthogonal polynomials, reproducing kernels and free parameters to construct formulas attaining a node-count lower bound for weighted integration.

### L. M. M. van den Bos, B. Sanderse: [A geometrical interpretation of the addition of nodes to an interpolatory quadrature rule while preserving positive weights](https://arxiv.org/abs/1902.07477). J. Comput. Appl. Math. 391 (2021), 113430. <https://doi.org/10.1016/j.cam.2021.113430>.

Candidate method for nested positive interpolation rules. The explicit examples are univariate; no prescribed prism or pyramid node set is supplied.

> Summary: the geometry of the Vandermonde system determines where new nodes may be added while retaining positive weights, and can be used to construct nested rules.

### J. Glaubitz: Construction and application of provable positive and exact cubature formulas. IMA J. Numer. Anal. 43 (2023) 1616–1652 (arXiv:2108.02848, 2021). <https://arxiv.org/abs/2108.02848>

Least squares construction of cubature formulas that are provably positive and exact. Related to the positivity part of our interval proof, but it constructs rules rather than certifying given ones; not used.

> Many applications require multi-dimensional numerical integration, often in the form of a cubature formula. These cubature formulas are desired to be positive and exact for certain finite-dimensional function spaces (and weight functions). Although there are several efficient procedures to construct positive and exact cubature formulas for many standard cases, it remains a challenge to do so in a more general setting. Here, we show how the method of least squares can be used to derive provable positive and exact formulas in a general multi-dimensional setting. Thereby, the procedure only makes use of basic linear algebra operations, such as solving a least squares problem. In particular, it is proved that the resulting least squares cubature formulas are ensured to be positive and exact if a sufficiently large number of equidistributed data points is used. We also discuss the application of provable positive and exact least squares cubature formulas to construct nested stable high-order rules and positive interpolatory formulas. Finally, our findings shed new light on some existing methods for multivariate numerical integration and under which restrictions these are ensured to be successful.

### W. Wang, S.-A. Papanicolopulos: Explicit consistency conditions for fully symmetric cubature on the tetrahedron. Engineering with Computers 39 (2023), 4013–4024. <https://doi.org/10.1007/s00366-023-01845-4>

Consistent orbit structures give counting estimates for fully symmetric tetrahedral rules, rather than a universal existence guarantee.

> Derives a basis of invariant polynomials and consistency conditions for the reduced moment equations, then uses integer programming to identify promising orbit structures.

### T. Lundquist, A. R. Winters, J. Nordström: [Encapsulated generalized summation-by-parts formulations for curvilinear and non-conforming meshes](https://arxiv.org/abs/2305.18195). J. Comput. Phys. 498 (2024), 112699. <https://doi.org/10.1016/j.jcp.2023.112699>.

Generalized SBP operators need not use boundary-conforming volume nodes; this construction does not provide a collocated prism or pyramid rule to import.

> Summary: the authors develop energy-stable generalized summation-by-parts discretizations on non-conforming curvilinear meshes using polynomial bases, tensor products and interpolation/projection.

### Z. A. Worku, J. E. Hicken, D. W. Zingg: [Tensor-product split-simplex summation-by-parts operators](https://arxiv.org/abs/2408.10494). J. Comput. Phys. 527 (2025), 113796. <https://doi.org/10.1016/j.jcp.2025.113796>.

Split-simplex quadrature and sparse SBP operators are an alternative construction for triangle and tetrahedron, not compact standalone prism/pyramid collocation formulas.

> Summary: split simplices are mapped to quadrilateral or hexahedral subdomains, enabling sparse tensor-product operators assembled with shared interface nodes.

### G. P. Ismatullaev: Construction of cubature formulas for regions symmetrical with respect to coordinate axes. Uzbek Mathematical Journal 69(3) (2025), 93–99. <https://doi.org/10.29229/uzmj.2025-3-9>

The fifth- and seventh-degree source equations concern two variables, with a central node and, in some constructions, derivative evaluations. They do not give a three-dimensional spherical-shell point cubature.

> Summary: construction of cubature formulas on regions symmetric across the coordinate axes using orthogonal polynomials and a reproducing kernel.

### A. Schwarz, A. Anders, C. Brower, H. Bayraktar, J. Gunnels, K. Clark, R. G. Xu, S. Rodriguez, S. Cayrols, P. Tabaszewski, V. Podlozhnyuk: Guaranteed DGEMM accuracy while using reduced precision tensor cores through extensions of the Ozaki scheme. arXiv:2511.13778 (2025); SCA/HPCAsia 2026. <https://arxiv.org/abs/2511.13778>

FP64 emulation on tensor cores. It might speed up the slow float64 polish; not tested.

> The rapid growth of artificial intelligence (AI) has made low-precision formats such as FP16, FP8, and, most recently, block-scaled FP4 the primary focus of modern GPUs, where Tensor Cores now deliver orders-of-magnitude higher throughput than traditional FP64 pipelines. This hardware shift has sparked a new line of algorithm research: using low-precision units to emulate double-precision accuracy through schemes such as Ozaki decompositions. We advance this direction with Automatic Dynamic Precision (ADP), a fully GPU-resident framework that makes emulated FP64 matrix multiplication both efficient and reliable. At its core is the Exponent Span Capacity (ESC), a hardware-agnostic estimator that conservatively determines the decomposition parameter (also known as slices) required to achieve FP64-level accuracy. Built on ESC, ADP integrates exception handling, run time heuristics, and seamless fallback to native FP64, ensuring correctness without host-device synchronization or user intervention. Additionally, we further improve Ozaki-style decompositions with an unsigned integer slicing scheme, which increases representational efficiency and reduces computational waste. Validated against recently proposed BLAS grading tests, ADP consistently preserves FP64 fidelity on challenging inputs while incurring less than 10% run time overhead. In a 55-bit mantissa setting, our approach achieves up to 2.3x and 13.2x speedups over native FP64 GEMM on NVIDIA Blackwell GB200 and the RTX Pro 6000 Blackwell Server Edition, respectively. Our results demonstrate that low-precision accelerators can serve as a practical, production-ready foundation for high-fidelity and high-performance scientific computing workloads.

### M. Schäfer, T. Ullrich: Beyond Tchakaloff quadrature: positive functionals, frames and widths. arXiv:2511.15425 (2025). <https://arxiv.org/abs/2511.15425>

Generalises Tchakaloff's theorem and bounds the Tchakaloff widths (the smallest possible node counts); not used (for tetrahedron degrees the guaranteed number is dim P_k).

> Tchakaloff's theorem from 1957 asserts the existence of exact quadrature rules with non-negative weights for any polynomial space of finite degree on $\mathbb{R}^d$ if the underlying measure is positive, compactly supported, and absolutely continuous with respect to the Lebesgue measure. This classical result coined the term Tchakaloff quadrature for quadrature that is exact and only uses non-negative weights. It has been a long-standing endeavor, under which conditions such rules exist. A final answer was given in 2012 by Bisgaard with the insight that, in fact, every finite-dimensional space of integrable functions on a positive measure space admits them. In this article we recall this result and provide a major extension to the question of positive discretizability of $\mathbb{C}$-linear functionals on finite-dimensional spaces. We introduce the notion of strict $S$-positivity for such functionals, where $S$ are subsets of the functional's domain, and show the equivalence of positive discretizability to being strictly $S$-positive for a suitable choice of $S$. We further investigate consequences for other discretization problems. One fundamental implication is the guaranteed existence of $L_p$-Marcinkiewicz-Zygmund equalities in finite-dimensional spaces of $p$-integrable functions in case that $p$ is an even integer, another the exact discretizability of any frame in $\mathbb{K}^n$, where $\mathbb{K}\in\{\mathbb{R},\mathbb{C}\}$, if a rescaling of the frame elements is allowed. In addition, we provide bounds for Tchakaloff quadrature widths $κ_n^+$ and, addressing the question of constructibility of discretization points, establish a connection to $D$-optimal design.
### S. F. Potter: Fast construction of efficient cut cell quadratures. arXiv:2611.38293 (2026). <https://arxiv.org/abs/2611.38293>

General polynomial-degree-of-freedom efficiency ratio and its generic interpretation, candidate context for the figure.

> Studies fast construction of compact positive quadratures for cut cells using moment matching and numerical optimization.

