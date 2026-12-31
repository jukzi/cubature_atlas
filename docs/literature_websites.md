# Literature website review ledger

Purpose: track what has actually been examined so subsequent searches do not repeat the same work. This operational ledger complements [literature.md](../literature.md) (bibliography and research outcomes) and [references.json](../content/references.json) (stable citations). It is not a claim that every rule on a cited site has been evaluated.

## How to maintain this file

- Before a search, scan the existing URLs and DOIs, including the bibliography and current rule families/PRs. Prefer previously unexamined sources or unresolved concrete leads over repeating identical queries. Check changed datasets again when the version/date changes.
- Record each reviewed page, data download or query with review date, domain, candidate family/quality, coverage (degree/node count where known), evidence/access and outcome: `lead`, `index reviewed`, `data compared`, `imported/proposed`, `duplicate`, `no usable rules`, `blocked`, or `failed validation`. Explicitly distinguish checking bibliographic metadata from inspecting source nodes and weights. Add the PR/reference link or the reason for not importing. Never mark a whole site exhausted if only some tables were checked.
- Keep the existing bibliography rules: verify original sources, exact numerical provenance and reuse terms, add a reference to literature.md and references.json as appropriate; no reconstructed or adjusted original published tuples. Derived rules must be explicitly distinguished from originals.
- Rotate research across every Atlas region and eligible family, including interval (literature only; no numerical search), triangle, square, disk, sphere S², tetrahedron, cube, pyramid, prism, ball, hypersphere S³, pentatope, tesseract and hyperball. Include positive/negative and interior/exterior, full symmetry, interpolation, boundary and recursive collocation, equal weights and theoretical weights; look for efficient new rules rather than product-rule duplicates. Record excluded weights/domains or unavailable data.

## Source websites and concrete follow-up leads

| Reviewed | URL | Coverage / status | Outcome and next step |
|---|---|---|---|
| 2026-12-31 | <https://www.mathnet.ru/eng/semr495> | Popov 2014, sphere, primary text and orbit parameters | Direct orbit expansion, no fitting; [(11, 48), (19, 138)]; stock numerical checks passed. Earlier known polyhedral formulas excluded; other counts without parameter tables not imported. |
| 2026-12-31 | <https://matem.anrb.ru/sites/default/files/publications/2011._kubaturnye_formuly_metody_monte-karlo_i_ih_prilozheniya._krasnoyarsk_0.pdf#page=96> | Popov 2011, sphere, primary text and orbit parameters | Direct orbit expansion, no fitting; [(10, 44), (13, 68)]; stock numerical checks passed. Earlier known polyhedral formulas excluded; other counts without parameter tables not imported. |
| 2026-12-31 | <https://doi.org/10.17377/semi.2018.15.035> | sphere D5d; exact degree-eleven formula | Primary pp. 390, 394 evaluated without fitting; 52 nodes, positive, stock numerical/family checks passed. Higher degrees 13–35: only node counts and errors. Degrees 1,3 trivial; degree 5 and 9 known polyhedral formulas; degree 7 attributed to Popov (1994), corresponding to existing Gräf configuration (weight and pairwise dot spectra). |
| 2026-12-31 | <https://doi.org/10.33048/semi.2019.16.081> / <https://www.mathnet.ru/eng/semr1122> | Popov 2019, sphere D3d, original §3 pp.1200,1202 | Exact analytic degree 7/24 and 11/48 seeds expanded without fitting; both strict PI proofs pass. Higher-order summary table does not supply their parameters. |
| 2026-12-31 | <https://doi.org/10.17377/semi.2018.15.035> / <https://www.mathnet.ru/eng/semr926> | Popov 2018, sphere D5d, original §3 | Explicit degree 11/52 formula is a potential later source, not yet expanded. Other reported degree <=9 formulas are mostly credited earlier; orders above 11 only tabulate counts, not parameters. |
| 2026-12-31 | <https://doi.org/10.17377/semi.2016.13.018> / <https://www.mathnet.ru/eng/semr668> | Popov 2016, sphere D2h, original §3 pp.256–257 | Exact degree 7/22 radicals and degree 13/64 decimal seeds expanded unchanged, normalized area weights. Strict PI proofs pass. Other fully specified low orders are older known formulas; high-order summary table does not supply their parameters. |
| 2026-12-31 | <https://doi.org/10.33048/semi.2020.17.071> / <https://www.mathnet.ru/eng/semr1265> | Popov 2020, sphere D4, original full text §3 p.968 | Published degree 10/42 and 12/58 Cartesian orbit parameters read; expanded unchanged except standard area-weight normalization. Both strict PI proofs pass; weights differ from Tanaka 2023 by over 0.05 (sorted), so not coordinate or rotation duplicates. q4/10 and q6/18 already credited to older sources. Higher-order summary table has no parameters. |
| 2026-12-31 | <https://journals.rcsi.science/1560-7526/article/view/418969> / <https://doi.org/10.15372/SJNM20250107> | Popov 2025, sphere dihedral, alternate publisher | Subscription Access confirmed, no supplementary files; original parameters of orders 6, 10, 12 not accessible from metadata. q10/42 and q12/58 are available in the author’s earlier 2020 publication, separately evaluated. |
| 2026-12-31 | <https://arxiv.org/abs/2609.26840> / <https://doi.org/10.5281/zenodo.22881864> / <https://github.com/NittanyLion/Quadriceps.jl/tree/bd2d53eb508bea6157eeb623e26bb6befb4eab42/data> / <https://github.com/NittanyLion/QuadricepsReplicationPackage.jl/tree/ebd7650b0fe69540c050b4c5567944d6380496c3/data/gh/rules> | Pinkse (2026) Gaussian-weighted Euclidean rules, primary archive's exact 80-digit binary320 tables, source data CC BY 4.0, package MIT | Pinned data/rules80.bin Git blob d8a9b08b35d49ba4a9aedefac3867325cd0fcfea; SHA256 cc645e405941ee1a98e777367c8af3ccef8f4943911247dc0de67b840c5c301a. Independent parser checks original standard-normal zeroth/second moments and analytically maps x→x/√2, w→π^(d/2)w. 10 PI rules for 2D (q3/4,7/12,15/44,17/55), 3D (q3/6,13/128,15/184), 4D (q3/8,9/116,11/193); all 10 stock numerical/family checks and all 10 strict interval proofs pass, max rigorous stored residual 4.1e−59, max witness distance 2.6e−15. Replication ledger labels q17(d2), q15(d3), q9/q11(d4) authors' own; other selected rows' original creator unrecorded despite binary source_id=0, explicitly identified in each JSON. Earlier-original credited rules withheld for separate source attribution. |
| 2026-12-31 | <https://etna.ricam.oeaw.ac.at/vol.53.2020/pp426-438.dir/pp426-438.pdf> | Orive–Santos-León–Spalević (2020), Gaussian-weighted full space | Eq. (2.1), (2.6), section 3: older Stroud formula counts and exact mathematical forms. Three-/four-dimensional original formulas prepared; 4D 25-point degree-five formula not proposed because stock proof could not certify it despite numerical residual 2.7e-60. |
| 2026-12-31 | <https://people.math.sc.edu/Burkardt/f77_src/stroud/stroud.f> | Stroud Gaussian E_n^{r^2}:5-1 and 7-1, formula data compared | Mathematical constants used independently, no LGPL source code reused. Original published mathematical data; no claim of an open license on Stroud’s book. 4D degree 5, 22 points, PI and 3D/4D degree 7, 27/49 points, PI checked rigorously. |
| 2026-12-31 | <https://ir.cwi.nl/pub/9067> / <https://ir.cwi.nl/pub/9067/9067D.pdf> | Hemker (1973), NW 3/73, triangle nested, Tables 1–2 and Fig. 3g | Exact rational source evaluation yields four d-2/d pairs, all jointly rational certified: 2/4 K4/H10 PI/PI, K3/H10 PI/NI, 3/5 K7/H13 PI/NI and K7/H16 NI/NI. Table 1 Fig.4.9 centroid numerator 2187 confirmed directly in author's original algorithm p.11 (table typo 2178), and Table 2 redundant third coordinate determined by Fig.3g and first two coordinates. Printed Table 1 Fig.4.10 does not integrate the constant (error 1/2520 for area 1/2), excluded without refitting. Public report, original terms; no explicit open license. |
| 2026-12-31 | <https://people.math.sc.edu/burkardt/f_src/cubpack/cubpack.html> / <https://people.math.sc.edu/burkardt/f_src/cubpack/rule_t3.f90> | Genz–Cools CUBPACK | Tetrahedral degree-8 rule with 43 nodes has null rules of degrees 5 and below; triangles/squares degree-13 and cube degree-11 use null rules of degree 7 or below. No explicit reduced d-2 companion in these source tables; not imported as embedded. |
| 2026-12-31 | <https://lirias.kuleuven.be/1946030> / <https://lirias.kuleuven.be/1946029> | Cools–Haegemans TW76/TW83 original repository catalogue | Additional canonical primary-report links located for earlier disk tables; catalogue redirects to Limo, no accessible report PDF or numerical data retrieved. |
| 2026-12-31 | <https://doi.org/10.1137/0720038> / <https://lirias.kuleuven.be/1142720> | Genz–Malik 1983 and Cools–Haegemans 1994 product-region embedded families | Published nested families confirmed; useful independent lead for high-degree cube and Gaussian products after new Gaussian domains, but full generation constants not established in this pass. |
| 2026-12-30 | <https://github.com/zmoitier/HAdaptiveIntegration.jl/tree/a3eb3aea6a4f347b2f8d442b0052e3967e7be53f/src/Rule> / <https://github.com/zmoitier/HAdaptiveIntegration.jl/blob/a3eb3aea6a4f347b2f8d442b0052e3967e7be53f/LICENSE> / <https://doi.org/10.21105/joss.10833> | Embedded simplex/orthotope tables and formulas; Faria–Moitier 2026 MIT, copyright 2025 Zoïs Moitier and Luiz M. Faria | Exact source decimal affine transform for square/cube tables and mathematical formula evaluation for simplex/orthotope; 20 published pairs independently checked and prepared, no refitting. Segment Gauss–Kronrod and Radon–Laurie triangle 5/8 excluded (degree gaps not 2). |
| 2026-12-30 | <https://doi.org/10.1007/BF01389339> / <https://www.cs.kuleuven.be/publicaties/lirias/TEST2/numapub.php?year=1989> | Cools–Haegemans 1989, square embedded, data compared | q5/7 K13/H21, q7/9 K21/H25; both positive. Exact joint certificates, distances 7.76e-35 and 1.22e-34; prepared for import. |
| 2026-12-30 | <https://doi.org/10.1137/0725016> | Berntsen–Espelid 1988, cube embedded, data compared | q7/9 K41/H65 and q9/11 K91/H115; lower signed, upper positive. Joint signed-permutation interval proof distances 4.33e-35 and 1.46e-33; prepared for import after #3469. |
| 2026-12-30 | <https://doi.org/10.1007/BF01934099> / <https://www.academia.edu/15399703/An_embedded_pair_of_cubature_formulae_of_degree_5_and_7_for_the_triangle> | Cools–Haegemans 1988, triangle Table 1, data compared | q5/7 K7/H16; lower positive, upper signed. Published quadratic radical formulas checked symbolically; shared exact witness proved, unchanged data prepared after #3469. |
| 2026-12-30 | <https://doi.org/10.1007/BF01389629> / <https://www.academia.edu/15399740/Optimal_addition_of_knots_to_cubature_formulae_for_planar_regions> / <https://www.cs.kuleuven.be/publicaties/rapporten/TW/1994-1969/> | Cools–Haegemans 1986, planar regions, disk tables 2–3, blocked | Mathematical construction reviewed; numerical table OCR illegible and page-image download returns 403. No extraction/refit attempted; obtain genuine table PDF rather than retrying unavailable image. |
| 2026-12-30 | <https://doi.org/10.1007/978-94-009-3889-2_16> / <https://www.cs.kuleuven.be/publicaties/lirias/TEST2/numapub.php?year=1987> | Cools–Haegemans 1987, circular symmetric sequences, bibliographic lead | Report TW83 catalog confirmed; original disk tuple tables unavailable; no candidate. |
| 2026-12-30 | <https://doi.org/10.1016/0771-050X(80)90039-X> / <https://github.com/zmoitier/HAdaptiveIntegration.jl/blob/a3eb3aea6a4f347b2f8d442b0052e3967e7be53f/src/Rule/orthotope.jl> | Genz–Malik 1980, embedded orthotope formula, exact data compared | q5/7 K13/H17 square, K25/H33 cube, K41/H57 tesseract; all signed, same high tesseract data already in atlas. Exact radical/rational parity and joint interval certificates; preserve existing tesseract core. |
| 2026-12-30 | <https://doi.org/10.1137/0715019> / <https://github.com/zmoitier/HAdaptiveIntegration.jl/blob/a3eb3aea6a4f347b2f8d442b0052e3967e7be53f/src/Rule/simplex.jl> | Grundmann–Möller 1978, Eq. 4.1, simplex embedded, exact data compared | Triangle, tetrahedron, pentatope q3/5/7/9; adjacent odd degrees share the smaller support. All 12 pairs checked symbolically and certified. Triangle q3 is a Dunavant duplicate; pentatope upper rules already present; preserve existing core. |
| 2026-12-30 | <https://nines.cs.kuleuven.be/ecf/description.html> | Encyclopedia of Cubature Formulas, embedded sequences | Describes fully and partially embedded sequences (P flag); protected node/weight data not retrieved. No partial table imported. |
| 2026-12-30 | <https://users.utcluj.ro/~drosca/ACAM15%281%29200620.PDF> / <https://doi.org/10.1016/j.jat.2006.02.001> | Sphere interpolatory, Prestin–Roşca 2006 / Roşca 2006, 2006 author paper pp7–11 Proposition 1.1 and (1), cites Theorem 7; equally spaced longitudes alternating half-spacing per Gaussian latitude; exact degree M, interpolation M−1, N=M² for even M. | Independent formula evaluation q4,6,…20: 9/9 family pass, stock moment≤2.07e−15; q+1 fails 1.47e−11…1.92e−2; interpolation SVD confirms degree M−1. q2 tetrahedron duplicate, omitted. None of q4–20 duplicates same-count rules (rotation-invariant sorted pair distances + sorted weights). No explicit open-source license on paper; no copyrighted tables, text, or code copied; original evaluation of mathematical formula. |
| 2026-12-30 | <https://www.math.uni-luebeck.de/mitarbeiter/prestin/ps/cubature.pdf> | Prestin–Roşca 2006 author preprint | Old PDF URL returns 404 via both HTTP and Firecrawl; use Roşca companion PDF above. |
| 2026-12-30 | <https://pages.uoregon.edu/yuan/paper/SIAMsphere.pdf> / <https://doi.org/10.1137/S0036141096307357> | Xu (1998), Theorems 4.1–4.2, pp. 789–791 | Full-sphere projection yields an inverse-square-root ball integration weight for uniform sphere measure; not the new uniform-volume theoretical-weight family. No direct import. |
| 2026-12-30 | <https://arxiv.org/abs/0809.3332> / <https://doi.org/10.1016/j.acha.2009.06.001> | Kerkyacharian et al. (2010), §3.2.5, formulas (3.15)–(3.16), Proposition 3.1 | Upper hemisphere degree n+1 projection gives uniform-volume ball degree n, multiplying each hemisphere weight by height. Equal hemisphere weights imply new TW density; proposition does not force equal weights or provide fixed numerical tables. Useful motivation and potential search start, no direct import. |
| 2026-12-30 | <https://www.heitzinger.info/Papers/Heitzinger2018cubature.pdf> / <https://doi.org/10.1137/17M1125418> | Heitzinger–Pammer–Rigger (2018), Remark 3 and §4 | The reduced rules are exact only for permutation-invariant integrands; the counts cannot be compared to general polynomial cubature. Expanding permutation orbits restores general exactness but increases counts. No fixed general cubature rule imported. |
| 2026-12-30 | <https://www.sciencedirect.com/science/article/pii/0377042787900446> | Keast (1987), surface cubature for spheres, publisher abstract | Structures through degree 17 for ambient dimensions 3 and 4; original tables not accessible in this review. Concrete S³ literature lead; no rules imported. |
| 2026-12-30 | <https://arxiv.org/abs/2305.18195> / <https://doi.org/10.1016/j.jcp.2023.112699> | Lundquist–Winters–Nordström (2024), generalized SBP paper and §3 | Nonconforming surface and volume nodes explicitly allowed; no compact prism/pyramid boundary-collocated rule imported. |
| 2026-12-30 | <https://arxiv.org/abs/2408.10494> / <https://doi.org/10.1016/j.jcp.2025.113796> | Worku–Hicken–Zingg (2025), split-simplex SBP, publisher abstract and construction | Triangle/tetrahedron subdivided tensor products, not standalone prism/pyramid formulas. No new import; potential alternative simplex construction. |
| 2026-12-30 | <https://arxiv.org/abs/1809.09842> / <https://doi.org/10.1137/18M1213373> | van den Bos et al. (2020), positive nested implicit quadrature, author abstract and Algorithm 3 | Sample-dependent positive moment compression, no ready-to-import uniform prism/pyramid tables; adapted to exact moments for embedded companions in tools/embedding.py. |
| 2026-12-30 | <https://arxiv.org/abs/1902.07477> / <https://doi.org/10.1016/j.cam.2021.113430> | van den Bos–Sanderse (2021), §§3–4 | Positive node addition/partial nesting, worked univariate examples; no new multidimensional rule imported. |
| 2026-12-30 | <https://doi.org/10.1016/j.apnum.2011.03.003> / <https://medialibrary.uantwerpen.be/oldcontent/container2652/files/papers/Cu_Be_ea_sym_11.pdf> | Cuyt–Benouahmane–Hamsapriye–Yaman (2011), §§3, 6–7 | Symbolic directional Gaussian points depend on the projection parameter. Numeric integration uses a decomposition into powers of linear forms, not fixed multivariate point weights; the fixed disk examples are known Radon formulas. No new hyperball, cube or disk tuple to import. |
| 2026-12-30 | <https://arxiv.org/pdf/2406.04023> | Bajnok (2007), Corollary 9(2)–(3), proof pp. 17–18 | Exact angular layouts (26 nodes in 3D, 48 nodes in 4D) are tight for discrete radial measures. Eliminating the required uniform shell radial moments gives coprime polynomials; the two-shell 4D ball Gaussian radial moments violate the requisite equal sixth-moment layer masses. No import. See shell and hyperball search notes. |
| 2026-12-30 | <https://doi.org/10.1016/j.cam.2003.12.024> / <https://ikit.sfu-kras.ru/sites/default/files/ea_files/publications/%D0%9D%D0%BE%D1%81%D0%BA%D0%BE%D0%B2_n-dimensional_11_15vpwzhn.pdf> | Noskov–Schmid (2004), §5 Table 1, degree-five balls | Proves lower bound 22 in four dimensions; applied only to positive interior search. Cites the historical Stroud rules, not new independent nodes. General central-parity argument without an origin also gives 14 for the degree-five spherical shell. |
| 2026-12-30 | <https://doi.org/10.1137/070711207> | Hirao–Sawa (2009), spherical symmetry and minimal designs, publisher abstract | Structural result for minimal degree 4k+1; full paper unavailable in this review, no new fixed-measure node table imported. |
| 2026-12-30 | <https://doi.org/10.1016/j.ejc.2009.03.035> | Bannai–Bannai–Hirao–Sawa (2010), §3.3–3.4 and §4.1 | Designs on discrete concentric spheres do not automatically integrate a uniform volume measure. Their 4D 48-node degree-seven construction is a concrete starting lead; check radial-moment compatibility and Bajnok (2007), DOI 10.1007/s10801-006-0042-3, for 3D shell orbits before any import. |
| 2026-12-30 | <https://web.mit.edu/kjb/www/Principal_Publications/The_Method_of_Finite_Spheres.pdf> / <https://doi.org/10.1007/s004660050481> | De–Bathe (2000), shell/annular domains; sections 6, 8 and appendix reviewed | Two-dimensional annuli and sectors use Gaussian product integration; three-dimensional generalization left open. No compact 3D shell data to import. |
| 2026-12-30 | <https://www.mathnet.ru/eng/sm8142> / <https://doi.org/10.1070/SM2013v204n07ABEH004328> | Ramazanov (2013), lattice cubature on smooth domains, theorem 5 | Asymptotic Sobolev error minimization, not a polynomial-exact fixed-node rule; explicitly excludes the right circular cone from its general boundary assumptions. No rule import. |
| 2026-12-30 | <https://doi.org/10.1063/5.0056961> / <https://my.nuu.uz/storage/resources/2210/2DNkAsDRusLkIxKV8NO5HRSQsVI29zXKSnH1fMzi.pdf> | Ismatullaev–Bakhromov–Mirzakabilov (2021), cited by the 2025 shell-keyword article; paper reviewed | The actual example domain is the unbounded positive quadrant with weight e^(−x−y) x^α y^α; no atlas constant-density shell or compact-domain tuples. No import. |
| 2026-12-30 | <https://doi.org/10.1016/j.cam.2003.08.036> / <https://www.sciencedirect.com/science/article/pii/S0377042703007611> | Petrova 2004, sphere and ball; no usable point-rule tables | Abstract and Eqs. (1.1), (4.1), Theorem 4.6 use integrals over spheres or balls as the data, not finitely many function evaluations; not an original shell or ball point quadrature. |
| 2026-12-30 | <https://art.torvergata.it/retrieve/e291c0d3-cc18-cddb-e053-3a05fe0aa144/torus-multivariate.pdf#page=6> | Torus, §2.4 search excerpt reviewed | Flat periodic torus with dt/(2π), trigonometric quadrature; not an area-weighted embedded R=2, r=1 torus. No Cartesian tuples established. |
| 2026-12-30 | <https://www.mathnet.ru/eng/ivm7652> | Rasputin 1986, disk and simplices; original data compared | Tables 1–2: degree 6/10 PO on disk, two genuine exterior nodes, positive masses, no comparable q6 PO in current disk families; stock normalized residual 4.52e−15 with original printed decimals and pi scaling. Eq. (5.5) gives distinct tetra/pentatope degree 2 with 4/5 nodes and positive weights on included boundary (1.67e−16/1.04e−17). Triangle case is Cowper 1973 midpoint duplicate, omitted. Pending independent strict proofs. |
| 2026-12-30 | <https://nines.cs.kuleuven.be/ecf/refs.html> | Bibliographic leads reviewed | Weiß (1991) 3-cube degree 4/10 is a master's thesis; no original numerical table retrieved. Rasputin 1983 triangle 6/10 existence lead (exterior point), seek original publication/data, not enough to import. |
| 2026-12-30 | <https://doi.org/10.1137/0723043> and [pinned libMesh table](https://github.com/libMesh/libmesh/blob/bcecf200fc0b576787ac176c9fabe1cbeeaf43d9/src/quadrature/quadrature_monomial_2D.C) | Square, data compared; article metadata verified (full journal text requires access) | Six mathematical tuples (two each q4/6, q6/10, q8/16) independently checked; retain smaller sum w² each (first, second, second), all PI, not D4 duplicates of Atlas/literature. Source transcription explicitly credited; no libMesh program copied. Disk and hexagon table not retrieved. |
| 2026-12-30 | <https://cs.newpaltz.edu/~fialkowl/files/disk10.pdf> / <https://doi.org/10.1016/j.cam.2005.02.001> | Disk and triangle q6/10, author preprint data compared | Theorem 1.1 proves no 10-node positive closed-disk rule; lower bound 11. Examples 4.1/4.3 disk and 5.1/5.2 triangle pass unchanged moment checks; choose 4.3 and 5.2 by sum w² (each one exterior node). Examples 4.2 and 5.3 fail normalized monomial residual .1615 and .3112 respectively, not imported or corrected. |
| 2026-12-29 | <https://nines.cs.kuleuven.be/ecf/> | Cubature encyclopedia, all dimensions; index reviewed | Public overview and references identified. The site says actual nodes and weights require login; do not bypass or assume reviewed. Public table endpoint below. |
| 2026-12-29 | <https://nines.cs.kuleuven.be/ecf/mtables.html> | Cubes, balls, simplices, 2D–4D; blocked by unreadable frames | Review individual public table links or original referenced publications; no new tuples obtained. |
| 2026-12-29 | <https://nines.cs.kuleuven.be/ecf/datafiles.html> | Data-file description; blocked | Not readable via current fetch; points/weights protected according to index. |
| 2026-12-29 | <https://dlmf.nist.gov/3.5#x> | Disk/square, index and Table 3.5.21 reviewed | Stroud (1971) formulas with normalized weights; compare exact low-degree rules against existing Stroud family before considering import. |
| 2026-12-29 | <https://www.math.unipd.it/~alvise/sets.html> | Interval/triangle/square/disk/sphere/tetrahedron/cube; index discoverable, redirected direct fetch | Relevant author-maintained pointsets. Several Padua, Festa–Sommariva and other families already known; check remaining individual tables, not all exhausted. |
| 2026-12-29 | <https://github.com/zgimbutas/triasymq> | Triangle/square/tetrahedron/cube, published source tables | Previously imported/compared several table series; latest square/interpolation PRs #2686–2691 and existing Xiao–Gimbutas families. Check newly released or not-yet-covered tables before import. |
| 2026-12-29 | <https://people.sc.fsu.edu/~jburkardt/py_src/pyramid_jaskowiec_rule/pyramid_jaskowiec_rule.html> | Pyramid, degree ≤20; index reviewed | Jaśkowiec–Sukumar source already represented; check for genuinely uncovered variants, not mirrors. |
| 2026-12-29 | <https://people.sc.fsu.edu/~jburkardt/c_src/prism_jaskowiec_rule/prism_jaskowiec_rule.html> | Prism, degree ≤20; index reviewed | Known Jaśkowiec–Sukumar family. Avoid duplicating source. |
| 2026-12-29 | <https://people.sc.fsu.edu/~jburkardt/py_src/tetrahedron_jaskowiec_rule/tetrahedron_jaskowiec_rule.html> | Tetrahedron, degree ≤20; index reviewed | Known Jaśkowiec–Sukumar family. |
| 2026-12-29 | <https://people.math.sc.edu/Burkardt/c_src/cube_arbq_rule/cube_arbq_rule.html> | Cube, degree ≤15; index reviewed | Xiao–Gimbutas transcription; compare original source, not a new paper. |
| 2026-12-29 | <https://people.math.sc.edu/Burkardt/f_src/sandia_cubature/sandia_cubature.html> | Higher-dimensional weighted/unweighted rules, index reviewed | Filter constant-weight domains, compare with Stroud/Sandia references. Not all data evaluated. |
| 2026-12-29 | <https://people.math.sc.edu/burkardt/datasets/quadrature_rules_pyramid/quadrature_rules_pyramid.html> | Pyramid, index reviewed | Check Felippa named formulas against Atlas; do not import redundant tensor products. |
| 2026-12-29 | <https://people.sc.fsu.edu/~jburkardt/datasets/quadrature_rules_tri/quadrature_rules_tri.html> | Triangle, index reviewed | Multiple old table variants; cross-check citations and exact nodes. |
| 2026-12-29 | <https://people.math.sc.edu/Burkardt/datasets/sphere_design_rule/sphere_design_rule.html> | S² equal weights, index reviewed | Hardin–Sloane designs already represented in Atlas; check uncovered designs/version. |
| 2026-12-30 | <https://arxiv.org/abs/2609.40210> | Cheng–Yu (2026), S² positive lower bounds; primary PDF theorem and constructions reviewed | Theorem 1.1, Thm 3.4, Prop 4.2–4.4: arbitrary positive weights on distinct unit-sphere nodes, no antipodal/full-symmetry assumption. Exact minima N7=22, N9=32; q odd 2m+1 m≥3 has bound (m+1)(m+2)+2, plus strict rational bound N>(160m²+400m+220)/147 (6.1). Reznick q7 matches Kotelina 2013; Hughes–Waldron q9 has same weights and dual-polyhedra geometry as existing McLaren 1963. q8 claim unproved and not used. |
| 2026-12-30 | <https://arxiv.org/abs/2610.14287> | Gorbachev (2026), explicit Popov q4/10 and q6/18; original reproduced formulas reviewed | Page 2 exact orbit formulas; normalized all monomials independently verified algebraically. Stored q4/q6 residuals 1.131e-15 / 1.272e-15; next degree fails. Distinct from existing Tanaka weights. Section 5 proof q6 global minimum N≥18; all stated Legendre coefficient signs and bound 3520/207 independently checked with exact rational arithmetic. |
| 2026-12-30 | <https://doi.org/10.1515/rnam.1994.9.6.535> | Popov 1994 original bibliographic source; publisher metadata confirmed | Primary article access restricted; explicit original mathematical formulas are reproduced in Gorbachev (2026) p. 2 and independently evaluated, with secondary provenance stated. No invented digits or refit. |
| 2026-12-30 | <https://api.openalex.org/works?filter=title_and_abstract.search:cubature,publication_year:%3E2000,is_oa:true> | OpenAlex discovery endpoint | Web retrieval unavailable; separate Firecrawl paper search yielded Cheng–Yu and Gorbachev above. No alternate access-control bypass. |
| 2026-12-30 | <https://dha.spb.ru/PDF/abstractKotelina.pdf> | S² q7/22 PI; exact source formula independently evaluated | Proposition 5, equations (13)–(15), pages 13–14. Exact normalized monomials through degree 7; q8 fails with normalized error 0.007256235827664. Full sign reflections plus x/y exchange, D4h not octahedral. Distinct from existing Atlas and Gräf 2013 q7/22 (different normalized weight multisets), so historical matching benchmark; source cites Reznick 1992 Waring identity. S³ q7/48 on p. 15 duplicates existing dual 24-cell configuration, not imported. Reference 161. |
| 2026-12-30 | <https://www.math.unipd.it/~demarchi/papers/PaperCylinder.pdf> | Cylinder interpolatory cubature, De Marchi–Marchioro–Sommariva (2012), DOI 10.1016/j.amc.2012.04.023; source reviewed | Sections 3–5 specify approximate Fekete/Leja extraction by QR/LU pivots on cylinder WAMs and compare interpolation/condition/functional errors, without fixed node/weight tables. Suitable for separately labeled reproducible Atlas construction, not a one-to-one publication import. Author software listing did not expose a cylinder dataset. |
| 2026-12-30 | <https://uzmj.mathinst.uz/index.php/uzmj/article/view/32> | Ismatullaev (2025), DOI 10.29229/uzmj.2025-3-9; no usable shell rules | Original issue PDF pages 93–99: despite spherical-shell keyword, equations (1.2), (1.5), (1.7), (2.5), (3.1) are bivariate and require the origin among nodes; some include second derivatives. Not a 3D shell point quadrature. |
| 2026-12-29 | <https://zenodo.org/records/10042399> | S² positive weights, Tanaka/Gräf; partial data compared | 50 MAT files q2,4,…100, 4–3403 nodes; CC BY 4.0 confirmed. Three successful browser downloads, then blocked; user supplied 19 original MAT files q2–38, all MD5 verified, normalized monomial residual ≤1.70e−15, harmonic residual ≤2.61e−16. q2/4 duplicates regular tetrahedron; 18 new rules staged (family registry #2754); q40–100 not yet received. |
| 2026-12-29 | <https://hal.archives-ouvertes.fr/hal-03223150/file/xyzwCSN.zip> | S² cubed-sphere quadrature, data compared | User supplied exact published ZIP, SHA256 5893b8810fcd082186b6f9c07dc5c13d831bb50efa6759c8e55502911f4ff252, matching the prior archive. CS1–32 already covered or dominated (13 imported q19–67). CS64 q139/24578 stock normalized monomial residual ≤1.28e−15, full symmetry, new rule PR #2753, strict CI proof pending. |
| 2026-12-29 | <https://github.com/NittanyLion/quadriceps-r> | 2D–5D cube, lead | Author package `inst/extdata/rules.bin` Git blob `226f400b99a9802884b2945f9130d7b98698a884` SHA256 `887a93c7c75087bdb93f419e12f38bb76ddca1d9a8aa269e553612ef64703eec`, identical to earlier downloaded source. Uniform LE q1–77 (2D), q1–45 (3D), q1–23 (4D), odd. Tesseract q1–21 already present; q23/3244 in #2498. 15 distinct author-owned source_id 0 PI rules proposed: square q3/4,5/7,7/12,11/24,17/54,19/67,21/81,23/96,27/131,29/150 (#2749); cube q3/6,5/13,7/26,9/48,19/360 (#2750). Stock numerical/family checks passed, max residual ≤2.22e−16; CI proofs pending. Metadata/license #2748. All signed-permutation node-set comparisons against live existing tuples nonduplicate. Square q9/13 duplicates; q15/25 source_id16 not Pinkse. Gaussian and d5 not applicable. |
| 2026-12-29 | <https://doi.org/10.5281/zenodo.22904159> | Pinkse cube datasets, lead | Paper record; data DOI 10.5281/zenodo.22881864. Direct record opens inaccessible in this session; official package binary available and compared as above. |
| 2026-12-29 | <https://github.com/FEniCS/basix/blob/main/cpp/basix/quadrature.cpp> | Simplex/box/prism/pyramid, index reviewed | Source implementation identifies rules; trace back to original publications; skip duplicate product rules. |
| 2026-12-29 | <https://api.openalex.org/works?filter=title_and_abstract.search:cubature,publication_year:%3E2000,is_oa:true> | Multi-domain research discovery query, lead/blocked previously | Earlier anonymous API received HTTP 429; resume by domain and year if available, or use indexed public results. Record pages/cursors actually inspected. |
| 2026-12-29 | <https://hal.science/hal-03223150/file/xyzwCSN.zip> | S² cubed-sphere table, blocked | HTTP 200 returned HTML challenge rather than ZIP; no source tuples accessed. |
| 2026-12-29 | <https://www.mathworks.com/matlabcentral/fileexchange/137076-efficient-spherical-quadrature-rules-with-positive-weights> | S² positive weights, blocked | Tanaka/Gräf mirror HTTP 403, alternate archive path 404. |
| 2026-12-29 | <https://amath.colorado.edu/faculty/beylkin/papers/AHR-BEY-2009net.pdf> | S² icosahedral quadrature; article and supplementary data reviewed | Ahrens–Beylkin 2009, DOI 10.1098/rspa.2009.0104, reported q23/192 and q145/7212; supplementary data contain icosahedron vertices and symmetry operators, not numerical quadrature generators and weights. No import. |
| 2026-12-29 | <https://doi.org/10.5281/zenodo.22881864> | Pinkse datasets, blocked | Data DOI; official R source binary checked independently. |
| 2026-12-29 | <https://github.com/NittanyLion/quadriceps-r/blob/main/inst/extdata/rules.bin> | Uniform cube binary, data compared | Exact blob/record SHA above; 15 proposed rules #2749–2750. |
| 2026-12-29 | <https://github.com/NittanyLion/quadriceps-r/blob/main/inst/extdata/index.tsv> | Uniform vs Gaussian data indexes, reviewed | Filters dimension, strength and source attribution. |
| 2026-12-29 | <https://github.com/NittanyLion/quadriceps-r/blob/main/README.md> | Package docs, reviewed | See also RULES.md, FORMAT.md, NOTICE.md, LICENSE.md in same repository; documented author records, MIT notice, normalization. |
| 2026-12-29 | <https://sampotter.github.io/papers/cut-cell-quadrature.pdf> | General domain efficiency, §§2.2–2.4 reviewed | Eq. (2.6), generic equation counting (not hard bound); compare to actual Atlas values. |
| 2026-12-29 | <https://arxiv.org/pdf/2409.02027> | Triangle/tetrahedron full-symmetry estimates reviewed | Worku–Hicken–Zingg; already used by Figure F; compare with alternatives. |
| 2026-12-29 | <https://www.preprints.org/manuscript/202612.0607> | Square, Thms. 6.6 and 7.1 reviewed | Explicit proven lower bound and balanced configuration estimate. Preprint; distinguish evidence type. |
| 2026-12-29 | <https://link.springer.com/article/10.1007/s00366-023-01845-4> | Tetrahedron symmetric consistencies reviewed | Non-overdetermined orbit structures, not guaranteed lower bounds. |
| 2026-12-29 | <https://arxiv.org/pdf/0903.4625> | Equal weights, Thm. 1.6 reviewed | Bernstein bound using outer Gaussian weights; derive projection to other domains. |
| 2026-12-29 | <https://arxiv.org/pdf/1705.04864> | Equal weights on spheres, balls, simplexes | Asymptotic cardinality with unknown constants; no exact numerical target asserted. |
| 2026-12-29 | <https://arxiv.org/pdf/1507.01505> | Equal weights, doubling/Jacobi weights | Asymptotic counts and extension to affine marginals. |
| 2026-12-29 | <https://arxiv.org/pdf/2311.15576> | Boundary-collocated simplex rules, §2 reviewed | Use actual facet conditions for rigorously derived stratum bounds. |
| 2026-12-29 | <https://arxiv.org/pdf/2601.14488> | Product reference savings, §6.1 | Alternative baseline measures savings vs constructed reference, not lower bound. |

| 2026-12-29 | <https://www.personal.soton.ac.uk/jf1w07/nodes/nodes.html> | S², Fliege–Maier 1999 interpolatory rules; complete public data audit | Downloaded all 29 author `N.txt` tables for N=2² through 30², degree q=√N−1. Original exact decimal coordinates/weights unchanged. Stock normalized monomial and independent harmonic checks plus exact rational radial-squared check: only N=4, 9, 25 passed numerical screen for PI, N=9/q2 and N=25/q4 already imported; N=4/q1 near regular tetrahedron, no advantage over existing exact q2 tetrahedron. All other 26 violate unchanged strict radial-squared limit 1e−12 (1.06–1.56e−12), several higher degrees also exceed harmonic residual target or have negative weights (e.g. N=900 min w −0.00312). No new original import, and no normalization/refit disguised as original data. |
| 2026-12-29 | <https://www.personal.soton.ac.uk/jf1w07/nodes/LS2/LS2.html> | S², author's report outline/abstract reviewed | Facility-dispersion construction followed by cubature weights; reported test-function accuracy is not a degree guarantee. See complete numerical table audit above. |
| 2026-12-29 | <https://nines.cs.kuleuven.be/ecf/selection.html> | Cubes, balls, simplexes; public selection criteria reviewed | Explains degree/node-count/quality conventions and preference for efficient nonredundant formulas. Actual nodes/weights remain password-protected as recorded above; no new tuples obtained. |
| 2026-12-29 | <https://mathbases.org/d/encyclopaedia-cubature-formulas> | Database index lead | Links to KU Leuven original database; public index only, no separate data license stated or new tuples. |
| 2026-12-29 | <https://doi.org/10.2307/2001942> | Spherical shell, Peirce 1957; bibliographic lead | W. H. Peirce, MTAC 11, pp. 244–249, spherical shell product formula. Generalized by Mustard (1964), now in shell-domain PR #2772. Original article not fully evaluated this round; avoid redundant product imports while domain/metadata pending. |
| 2026-12-30 | <https://www.mathnet.ru/eng/zvmmf960> | Torus, Noskov–Fedotova 2003 | Original equations (4)–(6) and Example 2: R/a=2, positive q5/24 and q7/48 evaluated without refitting. Also q5/30 is dominated by q5/24; q9/72 and higher tabulated decimals require further exact-formula or precision recovery, not imported from the rounded table. |
| 2026-12-30 | <https://doi.org/10.17377/mattrudy.2015.18.204> | Torus, Noskov–Fedotova 2015 | Theorems 1 and 3 evaluated for fixed R/a=2, positive q3/6, meets proven source lower bound; no refitting of published nodes. |
| 2026-12-30 | <https://doi.org/10.1016/0010-4655(89)90115-X> | Spherical shell 1989 | Program for spherical-coordinate grid; no compact independent node data exposed in abstract. Peirce/Mustard product lineage already covered. |
| 2026-12-29 | <https://doi.org/10.2307/2002944> | n-dimensional spherical shell, Mustard 1964; bibliographic lead | Math. Comp. 18, pp. 578–589; user repo has active shell-domain importer #2772. Do not duplicate its formulas. |
| 2026-12-29 | <https://doi.org/10.1016/j.cam.2015.05.010> | Ball, extended polyharmonic cubature; abstract reviewed | H. Nguyen and G. Petrova (2015), *Extended Gaussian type cubatures for the ball*, combines surface integrals of functions and derivatives. Not a pure finite node/value formula, so not an import candidate in that form. |

| 2026-12-29 | <https://zenodo.org/api/records/10042399> | Tanaka S², complete dataset downloads verified | Direct wget access returned HTTP 200 on the supplied 064-01411.mat URL without a query string. Official API manifest lists 50 MAT files and CC BY 4.0. All 31 remaining degrees 40–100 now downloaded and matched exact published MD5 and byte size (one transient network failure at degree 84 retried successfully). Original polar angles/weights converted directly into Cartesian coordinates and surface weights; independent harmonic and stock moment checks (max normalized moment residual ≤1.98e−15), family/interpolation metrics passed. PRs #2791, #2792, #2794, #2795 (10/10/4/7) cover all 31; high degree 88–100 isolated for CI workspace risk, proofs pending. Across prior #2779/#2780 and these PRs all 50 original MAT files are accounted for: 49 distinct rules submitted, q2 regular tetrahedron duplicate excluded. Do not repeat this download unless new source version. |

| 2026-12-30 | <https://www.mathnet.ru/eng/zvmmf2787> | Stoyanova (1992), S²/S³ q15 formulas; equation (9) reevaluated exactly | Follow-up to the inaccurate printed tables: independently evaluated equations (4)–(9) by rational elimination, quadratic/cubic roots and Newton power sums. Full 98/384-node signed NI orbits satisfy every normalized moment through degree 15 exactly; q16 does not. Serialized numerical residuals 1.414e-15 / 7.199e-16; no altered table tuples or numerical refit. Reference 160, importer `code/import_stoyanova_1992.py`; CI existence certificates still required. S³ may need a generic algebraic signed-orbit proof route if its antipodal proof fails. |
| 2026-12-30 | <https://www.mathnet.ru/eng/znsl1726> | Stoyanova (1992), degree-7 hypercube formulas; equations/data compared | DOI 10.1007/BF02366130 (1996 translation). Equation (8), lower-sign 4D 57-node PI formula has exactly the three radii 0.986614654721, 0.849521332457 and 0.505408105853 already present in the Frontin 2021 q7/57 rule (orbits 1+8+32+16); not another rule. Upper-sign 4D q7/57 PO has no point-saving advantage over PI. Earlier historical source noted without changing Frontin's published data. |
| 2026-12-30 | <https://www.mathnet.ru/eng/zvmmf2016> | Cube/tesseract, Stoyanova 1997 | Original publication equations (5)–(16), Tables 1–2. Evaluated the algebraic formulas directly at n=3 and n=4 (q=0.6245), matching original rounded parameters, no refitting. Cube q9/53 NO and tesseract q9/145 NI, stock moment residuals below 1.2e-16. Independent rule PRs follow metadata. |
| 2026-12-30 | <https://stanford.edu/~boyd/papers/pdf/gauss_quad_lp.pdf> | Torus, Ryu–Boyd 2014 | §5.4 gives order 56 (degree 5), N=24, figure only; written parameter integral uses dφdθ without the toroidal surface Jacobian. Cannot treat as the atlas Euclidean-area measure or reconstruct exact published tuples. |
| 2026-12-30 | <https://www.mathnet.ru/eng/zvmmf7775> | Mysovskikh 1964 | Original paper covers disk, square, solid n-ball, n-cube; not cylinder, cone or shell as published. |
| 2026-12-30 | <https://github.com/cenit/jburkardt/blob/master/stroud/stroud.cpp> (source blob, see <https://cenit.github.io/jburkardt/stroud/stroud.html>) | Cylinder, cone, shell; Burkardt transcription of Stroud 1971 | No cylinder-specific routine; cone_unit_3d is CN:S2:7-1 (48 nodes, 4×12 product, rounded axial coefficients; transcription constant integral has an extra factor 1/3 as written). sphere_shell_03_nd is exact 2n-node octahedral formula for shell, original source credited to Mustard 1964 by Stroud §8.5 p.293. Shell q3/6 independently evaluated in rule PR #2949. |
| 2026-12-30 | <https://archive.org/details/approximatecalcu0000stro_b8j7/> | Stroud 1971 Sections 8.5, 8.17–8.19 | Shell q3/6 historical credit and exact source as above; q7 rule is radial lift of arbitrary sphere formula (product). Cone only q7/48 conical product, not duplicated. TOR3 entries integrate solid 3D tori, not the existing surface torus. |
| 2026-12-30 | <https://doi.org/10.1016/j.amc.2012.04.023> and <https://www.math.unipd.it/~demarchi/papers/PaperCylinder.pdf> | Cylinder, De Marchi–Marchioro–Sommariva 2012 | Fekete/Leja interpolation cubature via WAM1/WAM2 and pivoted linear algebra; no fixed numerical tables. Recreated rules would be derived from the algorithm, not identical published tuples. |
| 2026-12-30 | <https://doi.org/10.14658/pupj-drna-2013-Special_Issue-4> and <https://drna.padovauniversitypress.it/system/files/papers/DeMarchiVianello-2013-PAP.pdf> | Cone, De Marchi–Vianello 2013 | Polynomial meshes and Fekete/Leja node extraction, not tabulated polynomial cubature weights; good initialization lead only. |

## Baseline: publication links already in the repository

The following 132 distinct URLs are seeded from the existing bibliography and citations at commit `40c6ddc1bc8b6b7f9f80a5062105ab74c4c6c349`. `used in Atlas`, `tried` and `not used yet` reflect the existing bibliography sections, not a fresh exhaustive reading of the whole website or every supplement. Reference numbers are stable. Do not import a second copy of already represented rules; inspect unresolved data only.

| URL | Existing bibliography / citation status |
|---|---|
| <https://archive.org/details/approximatecalcu0000stro_b8j7/> | used in Atlas; reference [2] |
| <https://arxiv.org/abs/1105.0410> | not used yet |
| <https://arxiv.org/abs/1111.5094> | used in Atlas |
| <https://arxiv.org/abs/1201.5885> | used in Atlas |
| <https://arxiv.org/abs/1409.1865> | used in Atlas |
| <https://arxiv.org/abs/1701.03958> | used in Atlas |
| <https://arxiv.org/abs/1803.03889> | not used yet |
| <https://arxiv.org/abs/2011.05000> | not used yet |
| <https://arxiv.org/abs/2108.02848> | not used yet |
| <https://arxiv.org/abs/2311.15576> | used in Atlas |
| <https://arxiv.org/abs/2407.09903> | used in Atlas; reference [27] |
| <https://arxiv.org/abs/2409.02027> | used in Atlas |
| <https://arxiv.org/abs/2511.13778> | not used yet |
| <https://arxiv.org/abs/2511.15425> | not used yet |
| <https://arxiv.org/abs/2601.14488> | used in Atlas; reference [30] |
| <https://arxiv.org/abs/2609.26840> | used in Atlas; reference [31] |
| <https://arxiv.org/abs/math/0501496> | tried; reference [121] |
| <https://arxiv.org/abs/math/0502473> | used in Atlas |
| <https://arxiv.org/abs/math/0509101> | used in Atlas; reference [15] |
| <https://catalogues.royalsociety.org/CalmView/Record.aspx?id=CLP%2F22ii%2F5&src=CalmView.Catalog> | used in Atlas |
| <https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.lebedev_rule.html> | used in Atlas; reference [40] |
| <https://documen.tician.de/modepy/quadrature.html> | reference [99] |
| <https://doi.org/10.1002/nme.1620210612> | used in Atlas |
| <https://doi.org/10.1002/nme.6313> | used in Atlas; reference [22] |
| <https://doi.org/10.1002/nme.6528> | used in Atlas; reference [23] |
| <https://doi.org/10.1002/nme.6600> | used in Atlas; reference [24] |
| <https://doi.org/10.1002/zamm.19580380102> | used in Atlas; reference [1] |
| <https://doi.org/10.1007/978-1-4613-1997-9> | used in Atlas; reference [7] |
| <https://doi.org/10.1007/978-3-0348-6288-2_17> | used in Atlas; reference [4] |
| <https://doi.org/10.1007/978-3-319-72456-0_57> | used in Atlas; reference [41] |
| <https://doi.org/10.1007/BF01060030> | used in Atlas; reference [9] |
| <https://doi.org/10.1007/BF01386223> | used in Atlas |
| <https://doi.org/10.1007/BF01462272> | used in Atlas; reference [3] |
| <https://doi.org/10.1007/BF01932995> | used in Atlas |
| <https://doi.org/10.1007/BF02162160> | used in Atlas; reference [78] |
| <https://doi.org/10.1007/bf02247942> | reference [8] |
| <https://doi.org/10.1007/BF02711518> | used in Atlas; reference [64] |
| <https://doi.org/10.1007/s00366-024-02080-1> | used in Atlas |
| <https://doi.org/10.1007/s10665-025-10456-5> | reference [134] |
| <https://doi.org/10.1007/s10915-022-01890-z> | reference [137] |
| <https://doi.org/10.1007/s10915-024-02656-5> | used in Atlas; reference [39] |
| <https://doi.org/10.1007/s10957-005-6389-0> | not used yet |
| <https://doi.org/10.1016/0012-365X(92> | used in Atlas |
| <https://doi.org/10.1016/0012-365X(92)90552-Q> | reference [67] |
| <https://doi.org/10.1016/0045-7825(86> | used in Atlas |
| <https://doi.org/10.1016/0045-7825(86)90059-9> | reference [97] |
| <https://doi.org/10.1016/0377-0427(93> | used in Atlas |
| <https://doi.org/10.1016/0377-0427(93)90027-9> | reference [10] |
| <https://doi.org/10.1016/j.aml.2024.109444> | reference [29] |
| <https://doi.org/10.1016/j.apnum.2021.03.019> | used in Atlas; reference [43] |
| <https://doi.org/10.1016/j.cam.2005.04.005> | used in Atlas; reference [16] |
| <https://doi.org/10.1016/j.cam.2007.04.050> | used in Atlas; reference [17] |
| <https://doi.org/10.1016/j.cam.2012.03.032> | reference [98] |
| <https://doi.org/10.1016/j.cam.2012.05.021> | used in Atlas; reference [20] |
| <https://doi.org/10.1016/j.cam.2012.06.004> | reference [19] |
| <https://doi.org/10.1016/j.cam.2014.01.007> | reference [110] |
| <https://doi.org/10.1016/j.cam.2015.08.001> | used in Atlas; reference [38] |
| <https://doi.org/10.1016/j.cam.2016.03.013> | not used yet; reference [69] |
| <https://doi.org/10.1016/j.cam.2021.114076> | used in Atlas; reference [45] |
| <https://doi.org/10.1016/j.cam.2022.114142> | used in Atlas; reference [65] |
| <https://doi.org/10.1016/j.cam.2023.115643> | reference [118] |
| <https://doi.org/10.1016/j.cam.2025.116782> | used in Atlas; reference [28] |
| <https://doi.org/10.1016/j.camwa.2009.10.027> | used in Atlas; reference [18] |
| <https://doi.org/10.1016/j.camwa.2015.02.014> | used in Atlas; reference [37] |
| <https://doi.org/10.1016/j.camwa.2015.03.017> | reference [21] |
| <https://doi.org/10.1016/j.camwa.2020.07.004> | used in Atlas; reference [44] |
| <https://doi.org/10.1016/j.camwa.2022.08.016> | used in Atlas; reference [25] |
| <https://doi.org/10.1016/j.camwa.2023.06.001> | used in Atlas; reference [26] |
| <https://doi.org/10.1016/j.compfluid.2013.01.002> | reference [120] |
| <https://doi.org/10.1016/j.jcp.2017.08.041> | used in Atlas |
| <https://doi.org/10.1016/j.procs.2016.05.303> | not used yet |
| <https://doi.org/10.1016/S0377-0427(99> | used in Atlas |
| <https://doi.org/10.1016/S0377-0427(99)00229-0> | reference [12] |
| <https://doi.org/10.1016/S0885-064X(03> | used in Atlas |
| <https://doi.org/10.1016/S0885-064X(03)00011-6> | reference [14] |
| <https://doi.org/10.1016/S0898-1221(03> | used in Atlas |
| <https://doi.org/10.1016/S0898-1221(03)90004-6> | reference [13] |
| <https://doi.org/10.1017/S0962492900002701> | used in Atlas; reference [11] |
| <https://doi.org/10.1023/A:1004420829610> | reference [136] |
| <https://doi.org/10.1023/B:ACOM.0000016428.25905.da> | reference [131] |
| <https://doi.org/10.1090/S0002-9904-1933-05677-X> | reference [138] |
| <https://doi.org/10.1090/S0025-5718-1963-0159418-2> | used in Atlas; reference [63] |
| <https://doi.org/10.1090/S0025-5718-1964-0169378-7> | used in Atlas; reference [74] |
| <https://doi.org/10.1090/S0025-5718-1969-0258281-4> | used in Atlas; reference [62] |
| <https://doi.org/10.1090/S0025-5718-1971-0300440-5> | used in Atlas; reference [61] |
| <https://doi.org/10.1090/S0025-5718-1975-0368393-5> | used in Atlas; reference [60] |
| <https://doi.org/10.1090/S0025-5718-2013-02762-7> | used in Atlas; reference [73] |
| <https://doi.org/10.1090/S0025-5718-68-99866-9> | used in Atlas; reference [34] |
| <https://doi.org/10.1090/S0025-5718-71-99709-2> | used in Atlas; reference [80] |
| <https://doi.org/10.1090/S0025-5718-97-00861-2> | used in Atlas; reference [36] |
| <https://doi.org/10.1093/imanum/19.2.317> | reference [145] |
| <https://doi.org/10.1093/imanum/drz016> | not used yet |
| <https://doi.org/10.1109/ITW.2003.1216742> | used in Atlas; reference [77] |
| <https://doi.org/10.1109/SAMPTA.2017.8024337> | used in Atlas |
| <https://doi.org/10.1137/040615572> | used in Atlas; reference [75] |
| <https://doi.org/10.1137/050625801> | not used yet |
| <https://doi.org/10.1137/0704004> | used in Atlas; reference [79] |
| <https://doi.org/10.1137/0708025> | used in Atlas; reference [42] |
| <https://doi.org/10.1137/0710036> | used in Atlas |
| <https://doi.org/10.1137/0715019> | used in Atlas; reference [72] |
| <https://doi.org/10.1137/0731013> | not used yet |
| <https://doi.org/10.1137/090780882> | not used yet |
| <https://doi.org/10.1137/110860082> | not used yet; reference [109] |
| <https://doi.org/10.1137/18M1175549> | reference [141] |
| <https://doi.org/10.1137/19M130100X> | used in Atlas |
| <https://doi.org/10.1137/S0036142998337247> | reference [135] |
| <https://doi.org/10.1553/etna_vol51s219> | used in Atlas; reference [68] |
| <https://doi.org/10.3390/sym2031423> | used in Atlas; reference [76] |
| <https://doi.org/10.4208/jcm.v27.n1.p89> | used in Atlas; reference [96] |
| <https://doi.org/10.5281/zenodo.24085371> | used in Atlas; reference [49] |
| <https://doi.org/10.5281/zenodo.25200184> | used in Atlas; reference [48] |
| <https://encyclopediaofmath.org/wiki/Lobatto_quadrature_formula> | used in Atlas |
| <https://github.com/libMesh/libmesh/releases/tag/v1.8.4> | reference [142] |
| <https://github.com/zgimbutas/triasymq/blob/7cc61227a347dd334bf328c667b2dd1681f04386/tables/triaintq/data_post.m> | reference [132] |
| <https://github.com/zgimbutas/triasymq/commit/8e756e0d5e2a0edc0bf656cc5e7a7a10c290682c> | reference [130] |
| <https://jeanpierre-croisille.fr/images/document/publication/optimalQuadrature_20241121.pdf> | used in Atlas; reference [66] |
| <https://mathnet.ru/eng/smj4866> | used in Atlas |
| <https://osebje.famnit.upr.si/~vito.vitrih/papers/CubatureRules_rev.pdf> | reference [140] |
| <https://pages.uoregon.edu/yuan/paper/ball-inter.pdf> | reference [146] |
| <https://people.math.ethz.ch/~waldvoge/Papers/fejer.pdf> | reference [139] |
| <https://people.math.sc.edu/Burkardt/f_src/cube_arbq_rule/cube_arbq_rule.html> | reference [33] |
| <https://people.math.sc.edu/Burkardt/f_src/testpack/testpack.html> | used in Atlas; reference [5] |
| <https://people.math.sc.edu/Burkardt/f_src/triangle_dunavant_rule/triangle_dunavant_rule.html> | reference [6] |
| <https://www-user.tu-chemnitz.de/~potts/workgroup/graef/quadrature/index.php.en> | reference [116]; reference [122] |
| <https://www.cs.kuleuven.be/publicaties/lirias/TEST2/numapub.php?year=1987> | reference [101] |
| <https://www.math.unipd.it/~alvise/SETS_CUBATURE_TRIANGLE/rules_triangle.html> | reference [102]; reference [108]; reference [105]; reference [107]; reference [106]; reference [104]; reference [100]; reference [103]; reference [32] |
| <https://www.math.unipd.it/~marcov/pdf/hyperquad.pdf> | reference [133] |
| <https://www.mathnet.ru/eng/dan29027> | used in Atlas; reference [35] |
| <https://www.mathnet.ru/eng/dan40411> | used in Atlas; reference [46] |
| <https://www.numdam.org/item/JMPA_1874_2_19__19_0/> | used in Atlas |
| <https://www.preprints.org/manuscript/202612.0607> | reference [117] |
| <https://www.si.edu/object/siris_sil_414197> | used in Atlas |
