#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Add reproducible counted searches to the pinned PyFR/Polyquad source.

Usage: python code/patch_polyquad_wv_attempts.py /path/to/Polyquad
Build the patched source with MPI disabled. This script modifies the external
GPL-licensed source tree, not Atlas rule data.
"""

import argparse
from pathlib import Path


SEARCH_MARKER = "// ATLAS_COUNTED_SEARCH_PROTOCOL_V1"
SEED_EXPR = (
    'rand_eng_(std::getenv("POLYQUAD_SEED") ? '
    'std::stoul(std::getenv("POLYQUAD_SEED")) : std::random_device()())'
)

START_MARKER = "// ATLAS_START_HANDSHAKE_V1"
OLD_LOOP = """            const int i = orbitseq[(attempt - 1) % orbitseq.size()];
            dom.configure(qdeg, poswts, orbits[i]);"""
START_LOOP = """            // ATLAS_START_HANDSHAKE_V1
            // Reserve the shared attempt before any numerical work begins.
            std::cout << "PQWV_START " << attempt << std::endl;
            std::string start_decision;
            if (!std::getline(std::cin, start_decision))
                throw std::runtime_error("Missing start decision");
            if (start_decision == "STOP")
            {
                std::cout << "PQWV_DONE " << (attempt - 1) << " exhausted" << std::endl;
                return;
            }
            if (start_decision != "START")
                throw std::runtime_error("Invalid start decision");
            const int i = orbitseq[(attempt - 1) % orbitseq.size()];
            dom.configure(qdeg, poswts, orbits[i]);"""


def replace_once(text, old, new, description):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one {description}, found {text.count(old)}")
    return text.replace(old, new, 1)


SAMPLE_DECL = """    // ATLAS_RESERVOIR_SAMPLING_V1
    static std::vector<VectorOrb> symm_decomps_sampled(int npts, int capacity,
                                                     std::mt19937_64& rng);
"""

SAMPLE_IMPL = """template<typename Derived, typename T, int Ndim, int Norbits>
inline auto
BaseDomain<Derived, T, Ndim, Norbits>::symm_decomps_sampled(
    int npts, int capacity, std::mt19937_64& rng) -> std::vector<VectorOrb>
{
    VectorOrb coeffs(Derived::npts_for_orbit);
    VectorOrb limits = VectorOrb::Constant(npts);
    VectorOrb partsoln = VectorOrb::Zero();
    std::vector<VectorOrb> sample;
    sample.reserve(capacity);
    std::uint64_t seen = 0;
    auto collect = [&](const VectorOrb& orb)
    {
        if (seen == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Too many orbit decompositions to sample");
        ++seen;
        if (sample.size() < static_cast<std::size_t>(capacity))
            sample.push_back(orb);
        else
        {
            const auto index = std::uniform_int_distribution<std::uint64_t>(0, seen - 1)(rng);
            if (index < sample.size())
                sample[index] = orb;
        }
    };
    auto visit = [&](auto&& self, VectorOrb coeff, int sum) -> void
    {
        int index;
        const int mcoeff = coeff.maxCoeff(&index);
        int range = std::min(sum / mcoeff, limits(index));
        if (range*mcoeff == sum)
        {
            partsoln(index) = range--;
            if (Derived::validate_orbit(partsoln))
                collect(partsoln);
        }
        if (coeff.count() == 1)
            return;
        while (range >= 0)
        {
            const int rem = sum - range*mcoeff;
            VectorOrb next = coeff;
            next(index) = 0;
            partsoln(index) = range--;
            for (int i = 0; i < next.rows(); ++i)
                if (next(i) != 0)
                    partsoln(i) = 0;
            self(self, next, rem);
        }
    };
    visit(visit, coeffs, npts);
    return sample;
}

"""


def add_reservoir(text):
    if "// ATLAS_RESERVOIR_SAMPLING_V1" in text:
        return text
    text = replace_once(text, "#include <algorithm>\n",
                        "#include <algorithm>\n#include <cstdint>\n#include <limits>\n#include <stdexcept>\n",
                        "base header")
    declaration = "    static std::vector<VectorOrb> symm_decomps(int npts, const VectorOrb& limits);\n"
    text = replace_once(text, declaration, declaration + SAMPLE_DECL,
                        "base decomposition declaration")
    anchor = "template<typename Derived, typename T, int Ndim, int Norbits>\n[[gnu::flatten]] inline void\nBaseDomain<Derived, T, Ndim, Norbits>::seed()"
    return replace_once(text, anchor, SAMPLE_IMPL + anchor, "base seed function")


def patch_base(text):
    if SEED_EXPR in text:
        if "#include <cstdlib>" not in text:
            text = replace_once(text, "#include <random>",
                                "#include <random>\n#include <cstdlib>",
                                "random header")
        return add_reservoir(text)
    text = replace_once(text, "rand_eng_(std::random_device()())", SEED_EXPR,
                        "upstream random engine")
    if "#include <cstdlib>" not in text:
        text = replace_once(text, "#include <random>",
                            "#include <random>\n#include <cstdlib>",
                            "random header")
    return add_reservoir(text)


def patch_main(text):
    added = '        ("attempts", po::value<int>(), "Maximum total search starts")\n'
    if added in text:
        return text
    anchor = '        ("npts,n", po::value<int>()->required(), "Desired number of points")\n'
    return replace_once(text, anchor, anchor + added, "find options")


def patch_sampling_call(text):
    marker = "// ATLAS_SAMPLED_DECOMPOSITIONS_V1"
    if marker in text:
        return text
    old = "    auto orbits = dom.symm_decomps(npts);"
    new = '''    // ATLAS_SAMPLED_DECOMPOSITIONS_V1
    std::vector<VectorOrb> orbits;
    if (vm.count("attempts"))
    {
#ifdef POLYQUAD_HAVE_MPI
        throw std::runtime_error("--attempts requires a build without MPI");
#endif
        const int capacity = vm["attempts"].as<int>();
        if (capacity < 1 || capacity > 100)
            throw std::runtime_error("--attempts must be between 1 and 100");
        if (twophase)
            throw std::runtime_error("--attempts cannot be combined with --two-phase");
        const char* seed_value = std::getenv("POLYQUAD_SEED");
        std::mt19937_64 reservoir_rng(seed_value ? std::stoul(seed_value)
                                                : std::random_device()());
        orbits = dom.symm_decomps_sampled(npts, capacity, reservoir_rng);
    }
    else
        orbits = dom.symm_decomps(npts);'''
    return replace_once(text, old, new, "decomposition sampling")


def patch_find(text):
    if SEARCH_MARKER in text:
        old_guard = '        if (max_attempts < 1)\n            throw std::runtime_error("--attempts must be positive");'
        new_guard = '        if (max_attempts < 1 || max_attempts > 100)\n            throw std::runtime_error("--attempts must be between 1 and 100");'
        if old_guard in text:
            text = replace_once(text, old_guard, new_guard, "attempt limit")
        elif new_guard not in text:
            raise ValueError("Counted search marker is present with an unexpected limit")
        if START_MARKER not in text:
            text = replace_once(text, OLD_LOOP, START_LOOP, "start handshake")
        return patch_sampling_call(text)
    text = replace_once(text, "#include <iostream>\n",
                        "#include <algorithm>\n#include <cstdlib>\n#include <iostream>\n"
                        "#include <random>\n#include <stdexcept>\n#include <string>\n",
                        "find header")
    anchor = '    if (twophase)\n    {\n        // Decide how many orbits to consider\n'
    body = '''    // ATLAS_COUNTED_SEARCH_PROTOCOL_V1
    // Every start and candidate has its own synchronous stdin decision.
    // Each completed minimisation counts once across all decompositions.
    if (vm.count("attempts"))
    {
#ifdef POLYQUAD_HAVE_MPI
        throw std::runtime_error("--attempts requires a build without MPI");
#endif
        const int max_attempts = vm["attempts"].as<int>();
        if (max_attempts < 1 || max_attempts > 100)
            throw std::runtime_error("--attempts must be between 1 and 100");
        if (twophase)
            throw std::runtime_error("--attempts cannot be combined with --two-phase");
        if (orbitseq.empty())
        {
            std::cout << "PQWV_DONE 0 no_decompositions" << std::endl;
            return;
        }

        // The separate seeded shuffle chooses a fair deterministic order even
        // when there are more decompositions than the requested start count.
        const char* seed_value = std::getenv("POLYQUAD_SEED");
        std::mt19937 orbit_rng(seed_value ? std::stoul(seed_value)
                                          : std::random_device()());
        std::shuffle(orbitseq.begin(), orbitseq.end(), orbit_rng);

        for (int attempt = 1; attempt <= max_attempts; ++attempt)
        {
{START_LOOP}
            dom.seed();
            auto [norm, args] = dom.minimise(maxfev);
            std::cout << "PQWV_ATTEMPT " << attempt << std::endl;
            if (norm < tol)
            {
                std::cout << "PQWV_CANDIDATE " << attempt << "\\n";
                print_compact(std::cout, outprec, orbits[i], args);
                std::cout << "PQWV_END" << std::endl;
                std::string decision;
                if (!std::getline(std::cin, decision))
                    throw std::runtime_error("Missing candidate decision");
                if (decision == "ACCEPT")
                {
                    std::cout << "PQWV_DONE " << attempt << " accepted" << std::endl;
                    return;
                }
                if (decision != "REJECT")
                    throw std::runtime_error("Invalid candidate decision");
            }
        }
        std::cout << "PQWV_DONE " << max_attempts << " exhausted" << std::endl;
        return;
    }

'''
    body = body.replace("{START_LOOP}", START_LOOP)
    text = replace_once(text, anchor, body + anchor, "find search loop")
    return patch_sampling_call(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned Polyquad source directory")
    args = parser.parse_args()
    paths = [args.source / "src/shapes/base.hpp", args.source / "src/main.cpp",
             args.source / "src/actions/find.hpp"]
    original = [path.read_text(encoding="utf-8") for path in paths]
    updated = [patch_base(original[0]), patch_main(original[1]), patch_find(original[2])]
    for path, before, after in zip(paths, original, updated):
        if before != after:
            path.write_text(after, encoding="utf-8")
            print(f"Patched {path}")
        else:
            print(f"Already patched {path}")


if __name__ == "__main__":
    main()
