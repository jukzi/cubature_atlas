"""Run each affected family's check.py in one read-only CI process."""
import argparse
from collections import defaultdict
import runpy
import subprocess
import sys

import family_checks as checks
from rule_paths import family_directories, family_directory, literature_folders, path_identity, rule_files


def changed(base):
    """Treat renames as additions, even when a file moves between families."""
    command = [
        "git", "diff", "--no-renames", "--diff-filter=AM", "--name-only", "-z",
        base, "--", ":(glob)rules/*/*/CA-*.json", ":(glob)rules/literature/*d/*/*/CA-*.json", ":(glob)rules/literature/*d/*/*/*/CA-*.json",
        ":(glob)rules/atlas/*/*/CA-*.json", ":(glob)rules/atlas/*/*/*/CA-*.json",
    ]
    names = subprocess.check_output(command, cwd=checks.ROOT).decode().split("\0")
    return [checks.ROOT / name for name in names if name]


def verify(paths):
    """Load each checker once and select it by directory, never by JSON input."""
    groups = defaultdict(list)
    family_homes = {}
    family_leaves = defaultdict(list)
    for family, domain, leaf in literature_folders(checks.RULES):
        family_leaves[family].append((domain, leaf))
    folder_leaves = {}
    for path in paths:
        if path.is_relative_to(checks.ROOT):
            family, _, _ = path_identity(path.relative_to(checks.ROOT).as_posix())
            if family not in family_homes:
                family_homes[family] = family_directory(checks.RULES, family,
                    literature_leaves=family_leaves[family])
            folder = family_homes[family]
            folder_leaves[folder] = family_leaves[family]
        else:
            folder = path.parent.parent
        groups[folder].append(path)
    failed = 0
    for folder in sorted(groups):
        script = folder / "check.py"
        if not script.is_file():
            raise FileNotFoundError(f"missing checker: {script}")
        check = runpy.run_path(str(script))["check"]
        failed |= checks.run(folder, sorted(groups[folder]), check,
                             literature_leaves=folder_leaves.get(folder))
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="check additions and edits against this revision")
    args = parser.parse_args()
    for _, folder in family_directories(checks.RULES):
        script = folder / "check.py"
        if not script.is_file():
            parser.error(f"missing checker: {script}")
    paths = changed(args.base) if args.base else rule_files(checks.RULES)
    return verify(paths)


if __name__ == "__main__":
    sys.exit(main())
