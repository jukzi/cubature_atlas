# Polyquad (Witherden–Vincent, 2015)

This family contains newly computed, fully symmetric positive interior rules.
It is distinct from `witherden_vincent_2015` (published literature tables) and
`polyquad` (the unrelated LMSD Python package).

F. D. Witherden and P. E. Vincent, *On the identification of symmetric
quadrature rules for finite element methods*, Computers & Mathematics with
Applications 69 (2015), 1232–1241.
[DOI: 10.1016/j.camwa.2015.03.017](https://doi.org/10.1016/j.camwa.2015.03.017).
Official implementation: [PyFR/Polyquad](https://github.com/PyFR/Polyquad).

## Build and reproducibility

Install CMake, a C++17 compiler, Eigen 3.4+, Boost program_options and
serialization (1.74+), then build the external GPLv3 upstream separately:

```sh
git clone https://github.com/PyFR/Polyquad.git
cd Polyquad
git checkout 17da45536a1d4c33e61801a901a40685a41c3a6c
python /path/to/cubature_atlas/code/patch_polyquad_wv_attempts.py "$PWD"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_MPI=TRUE -DPOLYQUAD_USE_MULTIPRECISION=OFF
cmake --build build -j1
export POLYQUAD_WV_BINARY="$PWD/build/polyquad"
```

The patch adds a seeded, attempt-limited mode to the external GPLv3
program. Build with MPI disabled. Every attempt means one seeded optimizer
start on one orbit decomposition. The default budget is 100 starts per
point count, with no wall-clock limit. Decompositions are enumerated with
reservoir sampling, keeping at most the attempt limit in memory. The seeded
sample is shuffled and visited round-robin. When there are more
decompositions than starts, the budget cannot cover all of them. Enumeration
still visits every legal decomposition before the first optimization start.

From the atlas root, with the normal atlas Python dependencies installed:

```sh
python code/generate_polyquad_wv.py triangle 5 7 --seed 12345 --attempts 100 --out results/triangle5
```

The first numerical candidate is immediately expanded and checked. If it
fails the Atlas checks, its attempt remains counted and the search resumes.
The first valid positive-interior fully symmetric candidate ends the search
and is written to the output directory. The exact compact orbit is stored
in the rule's replay command. `--maxfev` limits function evaluations per
start, not total starts. The numerical check is not an interval proof.

To search a decreasing sequence of point counts:

```sh
python code/generate_polyquad_wv.py triangle 6 11 --descending --seed 12345 --attempts 100 --out results/triangle6
```

The positional point count is the first count actually searched. A valid
rule is saved immediately, then the next smaller count is tried. Counts
without any orbit decomposition are skipped. The degree ends when 100
starts for a feasible point count yield no valid rule. Search records are
appended to a JSON Lines file in the output directory. An exhausted budget
is not an impossibility proof or a calibrated probability. The `--orbit`
replay needs no search.

The shared SQLite ledger defaults to `polyquad_wv_attempts.sqlite3` in the
parent of the atlas checkout. All invocations must use the same ledger to
share the 100-start limit; `--ledger PATH` selects a different ledger for
the single-domain program. A process lock serializes searches for the same
domain, degree and point count. Each slot is committed before the optimizer
starts, and validated candidates are stored before the solver is told to
stop. After interruption, the saved count and any candidate are reused. An
interruption after reservation but before the optimizer starts consumes that
slot conservatively. Do not delete the ledger while continuing the search.

For all five domains in parallel, start from the best stored rule for each
degree and search smaller point counts, proceeding to the next degree after
the first exhausted budget:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 python code/search_polyquad_wv_ladder.py --max-degree 8 --binary "$POLYQUAD_WV_BINARY" --seed 12345 --out results/wv-search
```

The degree limit bounds this run. Each domain prints a JSON status record
with UTC time, degree, best known point count and smallest count actually
tried. Where a proven positive interior fully symmetric rule from the
`fully_symmetric` or `minimal_fully_symmetric` family improves on the WV
baseline, the search starts at that known count. The status distinguishes
that external bound from a WV result. If no WV pyramid baseline exists, a
positive interior symmetric Gauss-product rule supplies a constructed upper
bound. Candidates and per-count records are written to the output directory.
Completed and interrupted counts are resumed through the shared ledger.
A degree with a recorded 100-start failure stays closed, even if a smaller
starting bound later appears. Keep both the ledger and output directory for
subsequent invocations because the degree completion records are in the
per-degree JSON Lines files.

The wrapper rejects nonpositive weights, noninterior nodes, duplicate
nodes, non-full symmetry and rules failing the atlas numerical moment
tolerance. Submit only the selected rule JSONs in same-domain rule PRs
and let the existing CI perform minimisation and rigorous proof.

The supported atlas domains are triangle, square, tetra, cube and
pyramid. The point count is a search parameter; high degrees may require
many independent decompositions and starts, and are not guaranteed to
converge.
