# Polyquad (Witherden–Vincent, 2015)

This family contains newly computed, fully symmetric positive interior rules.
It is distinct from `witherden_vincent_2015` (published literature tables).
The stored rules are retained for historical reference. Polyquad is no longer
a search backend: neither this family's `search.py` nor the global search
starts the executable. The instructions below are for reproducing old results.

F. D. Witherden and P. E. Vincent, *On the identification of symmetric
quadrature rules for finite element methods*, Computers & Mathematics with
Applications 69 (2015), 1232–1241.
[DOI: 10.1016/j.camwa.2015.03.017](https://doi.org/10.1016/j.camwa.2015.03.017).
Official implementation: [PyFR/Polyquad](https://github.com/PyFR/Polyquad).

## Historical build and reproducibility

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

From the atlas root, with the normal atlas Python dependencies installed:

```sh
python code/generate_polyquad_wv.py triangle 1 1 --seed 12345 --orbit '1 0 0' --out /tmp/triangle1
```

The wrapper uses the official `find -p` and `expand` actions, maps
the upstream reference element to the atlas reference element by an
affine coordinate change and Jacobian, and rejects nonpositive weights,
noninterior nodes, duplicate nodes, non-full symmetry and rules failing
the atlas numerical moment tolerance. Every accepted candidate is retained
(the greatest-margin candidate goes to the requested output directory;
other candidates go to the local `polyquad_wv_candidates/` directory).
The numerical check is not an interval proof. Existing stored rules retain
their ordinary independent validation and proofs. Do not start new Polyquad
searches through the Atlas search dispatcher.

The supported atlas domains are triangle, square, tetra, cube and
pyramid. The point count is a search parameter; high degrees may require
many independent decompositions and starts, and are not guaranteed to
converge.
