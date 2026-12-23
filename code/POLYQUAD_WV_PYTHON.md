# Witherden–Vincent Polyquad, Python implementation

This is a Python adaptation of the official
[PyFR/Polyquad](https://github.com/PyFR/Polyquad) code, pinned to upstream
commit `17da45536a1d4c33e61801a901a40685a41c3a6c` (version 1.1.0).
F. D. Witherden and P. E. Vincent, *On the identification of symmetric
quadrature rules for finite element methods*, Computers & Mathematics with
Applications 69 (2015), 1232–1241,
[DOI: 10.1016/j.camwa.2015.03.017](https://doi.org/10.1016/j.camwa.2015.03.017).
It is not the unrelated LMSD Python Polyquad package. Unlike the external
C++ implementation, this version uses NumPy/SciPy and optional Numba.
The C++ solver and its existing Atlas family remain distinct.

## Installation and usage

From the repository root, using Python 3.12:

```sh
python -m pip install -r code/polyquad_wv_python_requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/polyquad_wv_python.py find -s tri -q 5 -n 7 -p -w 5 --optimized
python code/polyquad_wv_python.py iterate -s quad -q 5 -l 4 -u 20 -p -w 30 --optimized
python code/generate_polyquad_wv_python.py triangle 5 7 --seed 12345 --seconds 5 --out /tmp/triangle5
```

On Windows PowerShell, set `$env:OPENBLAS_NUM_THREADS="1"` and
`$env:OMP_NUM_THREADS="1"` before running the Python commands.

The standalone solver accepts the same compact orbit syntax and actions
(`find`, `iterate`, `eval`, `expand`) as the Witherden–Vincent reference.
It supports triangle, quadrilateral, tetrahedron, hexahedron, pyramid and
prism; the Atlas exporter supports the five Atlas domains.

The default exporter mode `optimized` uses analytical derivatives and the
compiled damped solver. `--mode analytic` keeps the folded polynomial
basis and analytical Jacobian but uses SciPy MINPACK for nonlinear refinement.
`--mode numpy` uses the NumPy/SciPy variable-projection implementation
without requiring Numba. The standalone flags are `--optimized`,
`--optimized --minpack` (or `--analytic`), and
`--fast-jac --fast-basis` respectively.

Numba uses LLVM to compile the Python numerical kernels to native CPU code.
First-time compilation of the native LM solver took about 20 seconds in
local tests; subsequent runs can load the disk cache. No GPU or C++
compiler is required. Cold-start latency can exceed the requested search
time; the search budget starts after compilation.

For independent multi-process searches, use:

```sh
python code/parallel_polyquad_wv_python.py --workers 4 --runs 4 --base-seed 12345 -- find -s tri -q 12 -n 33 -p -w 5
```

Each worker gets a unique seed and the supplied per-run time budget.
The parent prewarms the kernels before launching children; near-identical
compact records are deduplicated. This is independent multistart, not a
shared iterate scheduler. Use single explicit seeds with the Atlas exporter
to record the actual provenance of each candidate.

## Solver and derivatives

Every orbit point is an affine function of orbit parameters. The moment
matrix A has one column per orbit, the sum of symmetry-reduced orthogonal
basis values at its points. QR eliminates the weights w by least squares.
For r = Aw − b, differentiating the normal equations gives

```
(A^T A) w' = -A^T A' w - (A')^T r
J = A'w + Aw'
```

The implementation uses the QR factors and triangular solves, not an
explicit inverse. The derivatives of the Legendre/Jacobi recurrences are
analytical. Their homogeneous forms avoid collapsed-coordinate divisions
near simplex vertices. The exact reflection symmetry in the even basis
axes and the first pair of simplex barycentric coordinates avoids repeated
polynomial evaluations; it does not remove any output points.

The compiled nonlinear solver forms the column-scaled Jacobian B,
residual gradient g = B^T r, and damped Gauss–Newton model
`(B^T B + mu I) delta = -g`. It accepts a step only if the actual cost
falls and adapts damping from the predicted/actual improvement ratio.
The scalar boundary residual is the Euclidean norm of the difference
between orbit parameters and their clamped values; the positive-weight
search also penalizes negative weights. The boundary penalty is not
a guarantee of strict interior nodes. Rank-deficient native models route
to the existing SciPy/LAPACK and MINPACK fallback. This random search
can take different trajectories from the C++ reference and between
different floating-point environments.

## Atlas integration

The separate family ID is `polyquad_wv_python` (tag `PQWVP`).
`code/generate_polyquad_wv_python.py` invokes the GPL solver as a
standalone subprocess, exports numerical candidates to the Atlas's
reference domains and uses the same PI, duplicate-node, full-symmetry
and 1e-11 moment-error checks as the C++ wrapper. It records the seed,
engine and exact compact orbit in `reproduce.command`. A previously
existing candidate file is not overwritten automatically; alternate
candidates are written into separate local directories. Example replay:

```sh
python code/generate_polyquad_wv_python.py triangle 2 3 --seed 12345 --mode numpy --orbit "0 1 0
0.16666666666666666" --out /tmp/replay
```

Every candidate is marked proposed; a floating-point check is **not**
an interval proof. Submit the selected rule files in separate same-domain
rule-only PRs and let the existing CI perform L2 minimization and rigorous
proof. This solver PR does not add or replace any rule data.

## Reproducible benchmark and tests

The matched-start fixture records compact orbit data derived from the
Cubature Atlas (CC BY 4.0), including three deterministic perturbed
starts per case. Install the tested dependencies as above. If installed,
build the official C++ reference in release mode using the flags
`-O3 -march=native -DNDEBUG` (see
[`rules/polyquad_wv/README.md`](../rules/polyquad_wv/README.md)).

```sh
python code/benchmark_polyquad_wv_python.py --cpp /path/to/polyquad --batch 6 --repeat 3 --out /tmp/wv-python-benchmark.csv
python -m unittest discover --start-directory tests --pattern 'test_polyquad_wv_python.py' --verbose
```

The benchmark uses six repetitions of the same three starts in each
process to amortize C++ process startup. Python imports and JIT compilation
are excluded; output records are independently evaluated in the pure
NumPy/SciPy basis for numerical PI. Results vary by machine, compiler,
solver convergence and search seed. The dedicated optional CI job tests
the compiled solver, analytical derivatives, rank-deficiency routing and
Atlas exporter. Without Numba, the pure NumPy/SciPy integration tests still
run and acceleration tests skip.

## Licensing

The standalone solver, its GPL-marked parallel runner, benchmark and tests
are GPL-3.0-or-later, preserving the PyFR/Polyquad copyright and license.
The license text is [polyquad_wv_python.COPYING](polyquad_wv_python.COPYING).
The Atlas exporter is a separate command-line client; the Atlas code,
benchmark input data and rule files remain under the Atlas's existing
license. Copyright © 2014, 2025 Freddie Witherden; Python adaptation and
optimization by ChatGPT, 2026.
