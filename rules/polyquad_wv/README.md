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
python - <<'PY'
from pathlib import Path
p = Path("src/shapes/base.hpp")
s = p.read_text()
old = "rand_eng_(std::random_device()())"
assert s.count(old) == 1
s = s.replace("#include <random>", "#include <random>\n#include <cstdlib>")
s = s.replace(old, 'rand_eng_(std::getenv("POLYQUAD_SEED") ? '
              'std::stoul(std::getenv("POLYQUAD_SEED")) : std::random_device()())')
p.write_text(s)
PY
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_MPI=TRUE -DPOLYQUAD_USE_MULTIPRECISION=OFF
cmake --build build -j1
export POLYQUAD_WV_BINARY="$PWD/build/polyquad"
```

The optional local patch only exposes the RNG seed for `find`; the
upstream numerical algorithm is unchanged. Upstream search is wall-clock
limited, so starts are seeded but the number of attempted starts can vary.
Each accepted rule records the exact 17-digit compact orbit description in
its replay command. Replay uses upstream `expand` and does not search.
The upstream code is not vendored in the atlas.

For large `eval -r` refinements on the cube, square, tetrahedron or triangle,
the optional [orbit-column cache builder](../../code/POLYQUAD_WV_CACHE.md)
uses the same pinned C++ domains and numerical solver, caching unchanged
least-squares columns. The original executable remains the fallback; its
expansion and the Atlas rigorous checks are unchanged.

From the atlas root, with the normal atlas Python dependencies installed:

```sh
python code/generate_polyquad_wv.py triangle 5 7 --seed 12345 --seconds 5 --out /tmp/triangle5
```

The wrapper uses the official `find -p` and `expand` actions, maps
the upstream reference element to the atlas reference element by an
affine coordinate change and Jacobian, and rejects nonpositive weights,
noninterior nodes, duplicate nodes, non-full symmetry and rules failing
the atlas numerical moment tolerance. Every accepted candidate is retained
(the greatest-margin candidate goes to the requested output directory;
other candidates go to the local `polyquad_wv_candidates/` directory).
The numerical check is not an interval proof. Submit only the selected
rule JSONs in same-domain rule PRs and let the existing CI perform
minimisation and rigorous proof.

The supported atlas domains are triangle, square, tetra, cube and
pyramid. The point count is a search parameter; high degrees may require
many independent decompositions and starts, and are not guaranteed to
converge.
