"""Run relevant existing tests for an isolated website or domain-proof change.

Search/core changes and unknown diffs always use the full suite.
All tests still run after changes reach main and on manual workflow runs.
The runner does not create parallel jobs or delete tests.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
# A proof leaf can only change a single explicitly mapped domain or group
# of domains. The general dispatcher, shared math, or search infrastructure
# does not qualify for this scope.
PROOF_LEAVES = {
    "verify_disk": {"disk"},
    "verify_sphere3": {"sphere3", "hypersphere", "hyperball", "radial4d"},
    "verify_hyperball": {"hyperball", "radial4d"},
    "shell_proof": {"shell", "orbit_domain"},
    "torus_proof": {"torus", "orbit_domain"},
    "orbit_domain_proof": {"shell", "torus", "orbit_domain"},
    "volume_proof": {"cylinder", "cone", "volume"},
    "refine_volume_interpolation": {"cylinder", "cone", "volume", "interpolation"},
    "verify_4d": {"4d", "tesseract", "pentatope", "hyperball", "sphere3", "hypersphere"},
    "prism_proof": {"prism"},
    "prism_equal_sym_proof": {"prism"},
}
PROOF_ALWAYS = {"test_verify_rigorous.py", "test_build_atlas.py",
                "test_prepare_pr_rules.py", "test_unit_test_scope.py"}
WEB_PREFIXES = ("site_template/", "i18n/", "content/")
WEB_LEAVES = {"tools/home_static.py", "tools/assemble_pages.py"}
WEB_MARKERS = ("site_template", "i18n", "index.html", "404.html",
               "build_site(", "render_site(", "rule_page(", "home_static", "assemble_pages")


def changed_paths(base, root=ROOT):
    if not base:
        return None
    try:
        # --no-renames ensures moving a numerical source into a website
        # directory cannot accidentally be treated as a website-only diff.
        if base == "HEAD^1":
            commit = subprocess.run(["git", "cat-file", "-p", "HEAD"], cwd=root,
                                    check=True, capture_output=True).stdout
            if len([line for line in commit.split(b"\n\n", 1)[0].splitlines()
                    if line.startswith(b"parent ")]) != 2:
                return None  # not the expected synthetic pull-request merge
        result = subprocess.run(
            ["git", "diff", "--name-only", "-z", "--no-renames", base, "HEAD", "--"],
            cwd=root, check=True, capture_output=True,
        )
        return [p.decode("utf-8") for p in result.stdout.split(b"\0") if p]
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def web_path(path):
    return path.startswith(WEB_PREFIXES) or path in WEB_LEAVES


def web_test_files(paths, tests_dir):
    """Return a conservative website test subset, or None for a full run."""
    if not paths or not any(web_path(p) for p in paths):
        return None
    explicit = set()
    for path in paths:
        if web_path(path):
            continue
        if path.startswith("tests/test_") and path.endswith(".py") and path.count("/") == 1:
            explicit.add(Path(path).name)
            continue
        # Changes to any solver, proof, builder, test helper, dependency or
        # workflow can affect numerical tests; never narrow these.
        return None
    files = sorted(tests_dir.glob("test_*.py"))
    existing = {p.name for p in files}
    if not explicit.issubset(existing):
        # Deleted/renamed test: run the full remaining suite.
        return None
    try:
        matched = set()
        for p in files:
            text = p.read_text(encoding="utf-8")
            if any(marker in text for marker in WEB_MARKERS):
                matched.add(p.name)
    except (OSError, UnicodeError):
        return None
    # The essential frontend and builder suites must be present. In addition
    # to these, the source markers find future tests that read the templates,
    # translations, generated pages or invoke the site builder.
    required = {"test_frontend.py", "test_language_links.py", "test_build_atlas.py"}
    if not required.issubset(existing):
        return None
    return sorted(matched | required | explicit)


def proof_domains(path):
    if not path.startswith("tools/") or path.count("/") != 1 or not path.endswith(".py"):
        return None
    stem = Path(path).stem
    if stem in PROOF_LEAVES:
        return PROOF_LEAVES[stem]
    if stem.startswith("sphere3_"):
        return {"sphere3", "hypersphere", "radial4d"}
    if stem.startswith("ball_") and stem.endswith("_proof"):
        return {"ball"}
    return None


def proof_test_files(paths, tests_dir):
    """Domain-specific proof changes plus dispatcher, builder and PR checks.

    Each domain's tests and every test referring directly to a changed
    proof module are included. Shared proof/solver changes fail open to
    the complete suite; the complete suite is also run on main.
    """
    sources = set()
    domains = set()
    explicit = set()
    for path in paths or ():
        if path.startswith("tests/test_") and path.endswith(".py") and path.count("/") == 1:
            explicit.add(Path(path).name)
            continue
        scope = proof_domains(path)
        if scope is None:
            return None
        sources.add(Path(path).stem)
        domains.update(scope)
    if not sources:
        return None
    files = sorted(tests_dir.glob("test_*.py"))
    existing = {p.name for p in files}
    if not ((PROOF_ALWAYS - {"test_unit_test_scope.py"}) | explicit).issubset(existing):
        return None
    matched = set()
    try:
        for p in files:
            text = p.read_text(encoding="utf-8")
            if any(d in p.stem for d in domains) or any(source in text for source in sources):
                matched.add(p.name)
    except (OSError, UnicodeError):
        return None
    if not matched:
        return None
    return sorted(matched | (PROOF_ALWAYS & existing) | explicit)


def select_scope(paths, tests_dir):
    files = web_test_files(paths, tests_dir)
    if files is not None:
        return "Website-only", files
    files = proof_test_files(paths, tests_dir)
    if files is not None:
        return "Domain-proof-only", files
    return "Full", None


def run_tests(base=None):
    tests_dir = ROOT / "tests"
    scope, files = select_scope(changed_paths(base), tests_dir)
    loader = unittest.TestLoader()
    if files is None:
        print("Full unit test suite (numerical/core/unknown change or main).", flush=True)
        suite = loader.discover(str(tests_dir), pattern="test_*.py")
    else:
        print(scope + " change: running", len(files), "existing test modules.", flush=True)
        print(", ".join(files), flush=True)
        sys.path.insert(0, str(tests_dir))
        suite = unittest.TestSuite(loader.loadTestsFromName(Path(name).stem) for name in files)
    if suite.countTestCases() == 0:
        raise RuntimeError("no tests discovered")
    result = unittest.TextTestRunner(verbosity=2, durations=20).run(suite)
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="exact first parent of the tested PR merge commit")
    args = parser.parse_args()
    return run_tests(args.base)


if __name__ == "__main__":
    sys.exit(main())
