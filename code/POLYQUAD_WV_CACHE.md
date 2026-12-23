# Optional orbit-column cache for C++ Polyquad

This accelerator is for the Witherden–Vincent [PyFR/Polyquad](https://github.com/PyFR/Polyquad)
implementation, not the LMSD Python package. It builds a local, shape-specific
CLI adapter around the official C++ domain. No upstream sources, dependencies,
compiled binaries or new rule files belong in this code PR.

## Build

Use a POSIX system, Git, Python 3.10+, a C++17 compiler and Eigen 3.4 headers.
Build the original executable separately as described in
[`rules/polyquad_wv/README.md`](../rules/polyquad_wv/README.md). The builder
requires this exact external source revision:

```sh
git -C ../Polyquad checkout 17da45536a1d4c33e61801a901a40685a41c3a6c
python code/build_polyquad_wv_cache.py \
  --upstream ../Polyquad --eigen-include /usr/include/eigen3 \
  --stock-binary ../Polyquad/build/polyquad --shape quad \
  --out /tmp/polyquad-cache-quad
```

`--shape` accepts `hex` (cube), `quad` (square), `tet` (tetrahedron), or `tri`
(triangle). Build a separate executable per shape. `--cxx` selects the compiler
(default `CXX` or `c++`). `--out` must not be the original binary. Use `--force`
to replace a previous cache build. The program checks the pinned Git commit,
exports its tracked source files into a temporary directory, checks/applies the
embedded patch and compiles using `-std=c++17 -O3 -march=native -DNDEBUG`.
This neither modifies nor builds the upstream checkout. Rebuild on a different
CPU; the native binary is not intended to be portable. The caller-supplied
stock executable is resolved to an absolute path at build time; rebuild if it
moves. Keep the exact upstream commit, compiler/version, flags, Eigen version,
shape, stock fallback path and input orbit with a result.

## Use and numerical equivalence

The adapter implements the validated double-precision `eval` sequence for its
one designated shape. It consumes bare compact orbit streams (without comment
lines). It supports `-s`, `-q`, `-m`, `-p`, `-r`, `-P`, `-t` and their implemented
long spellings. `-t` is parsed but not used by upstream `eval`. Other CLI actions
(e.g. `find`, `iterate`, `expand`) are passed to `--stock-binary` unchanged;
unsupported eval flags/shapes are rejected. For general use, including input
comments and verbose output, invoke the original executable directly.

```sh
/tmp/polyquad-cache-quad eval -s quad -q 40 -p -r -m 10000 -P 17 \
  < input.orbit > refined.txt
# Completely bypass the cache when desired:
../Polyquad/build/polyquad eval -s quad -q 40 -r -m 10000 -P 17 \
  < input.orbit > stock.txt
```

The adapter routes `-p` to the official domain's positivity penalty. At the
pinned revision, the original `src/actions/eval.hpp` hardcodes
`dom.configure(qdeg, false, orb)`. For a like-for-like **positive** stock
comparison, build a local stock variant replacing that line with
`dom.configure(qdeg, vm["positive"].as<bool>(), orb);` and use it with `-p`.
This option-routing change is separate from the cache. Keep the stock version
and its build settings with the validation results. The adapter performs no
new random search; pass the same saved compact starting orbit to reproduce an
eval run.

The patch caches each column of the weight least-squares matrix, keyed by its
exact own orbit arguments. Numerical differentiation typically changes one
argument at a time. Recompute only changed orbit columns with original orbit
expansion, orthogonal basis and summation; invalidate the cache on every domain
configuration. Householder QR weights, finite-difference LM, positivity/domain
penalties, clamping and canonical sorting remain unchanged. This is an
optimization of the official C++ implementation, not a new solver or a proof.
Speedups depend on the domain, size and hardware: at high square degrees the
dense QR can still dominate. Last-digit agreement is not guaranteed across
compilers or CPUs. Compare stock and cached residuals and compact outputs on
identical starts, independently reevaluate the resulting compact orbit using
stock C++, export the candidate via `generate_polyquad_wv.py`, and let the
unchanged Atlas rigorous verifier/CI decide acceptance. Never treat a reduced
floating-point residual as an interval proof.

## Regression checks

```sh
python -m unittest discover -s tests -p test_polyquad_wv_cache.py
```

These offline tests verify the exact patch and all four validated adapter
source digests, and ensure that the generated adapter differs only in its
GPL notice and explicit fallback path. An integration smoke build of the
`quad` adapter used the pinned upstream commit, GCC 14.2.0 and Eigen 3.4.0.
It compared the complete `eval` stdout and delegated `expand` stdout against
stock C++ and the earlier cached adapter on identical saved degree-40 and
60 compact starts. All bytes matched. The degree-40 fit reduced its residual
from 0.965148 to 0.0130081; the degree-60 one-step test left its residual at
0.0464334. These were implementation comparisons, not accepted quadrature
rules or interval proofs. Invalid pin and overwrite attempts were rejected,
and the upstream checkout stayed clean.

## Licensing

The embedded patch, generated C++ adapter and Python builder derive from
Polyquad (Copyright 2014 Freddie Witherden) and are licensed under
**GPL-3.0-or-later** ([license text](POLYQUAD_WV_CACHE_LICENSE.txt)), as
identified in the builder and generated driver. This
is an exception to the Atlas's general CC BY 4.0 license. The upstream source
and its license remain external; if distributing a built adapter, comply with
its GPL source and notice obligations. The program builds local executables
only.
