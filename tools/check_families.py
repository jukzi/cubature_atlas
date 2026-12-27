"""Run each affected family's check.py in one read-only CI process."""
import argparse
from collections import defaultdict
import runpy
import subprocess
import sys

import family_checks as checks


def changed(base):
    """Treat renames as additions, even when a file moves between families."""
    command = [
        "git", "diff", "--no-renames", "--diff-filter=AM", "--name-only", "-z",
        base, "--", ":(glob)rules/*/*/*.json",
    ]
    names = subprocess.check_output(command, cwd=checks.ROOT).decode().split("\0")
    return [checks.ROOT / name for name in names if name]


def verify(paths):
    """Load each checker once and select it by directory, never by JSON input."""
    groups = defaultdict(list)
    for path in paths:
        groups[path.parent.parent].append(path)
    failed = 0
    for folder in sorted(groups):
        script = folder / "check.py"
        if not script.is_file():
            raise FileNotFoundError(f"missing checker: {script}")
        check = runpy.run_path(str(script))["check"]
        failed |= checks.run(folder, sorted(groups[folder]), check)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="check additions and edits against this revision")
    args = parser.parse_args()
    for metadata in checks.RULES.glob("*/family.json"):
        script = metadata.with_name("check.py")
        if not script.is_file():
            parser.error(f"missing checker: {script}")
    paths = changed(args.base) if args.base else checks.RULES.glob("*/*/*.json")
    return verify(paths)


if __name__ == "__main__":
    sys.exit(main())
