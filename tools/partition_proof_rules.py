"""Partition selected tracked rules into general and validated Gauss-copy proofs.

Read repository-relative rule paths from stdin. Write one path per line to
--general-list and --copy-list (the original gauss_legendre family is omitted:
it is checked separately by verify_gauss_rules.py). The comparison commit
must be the trusted base of a PR, or HEAD on a trusted manual run.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from prepare_pr_rules import ROOT, canonical_rule_path, validate_copied_rule
from rule_paths import path_identity

FAMILY = "gauss_legendre"


def marked_paths():
    """Find files containing the explicit JSON field without decoding every node table."""
    out = subprocess.run(
        ["git", "grep", "-l", "-z", "-F", '"copied_from"', "--", "rules/*/*/CA-*.json", "rules/literature/*d/*/*/CA-*.json", "rules/atlas/*/*/CA-*.json", "rules/atlas/*/*/*/CA-*.json"],
        cwd=ROOT, capture_output=True,
    )
    if out.returncode not in (0, 1):
        raise subprocess.CalledProcessError(out.returncode, out.args, out.stdout, out.stderr)
    return set(out.stdout.decode("utf8").split("\0"))


def partition(paths, base):
    """Return general paths and exact Gauss copies, rejecting invalid declarations."""
    marked = marked_paths()
    general, copies = [], []
    for path in paths:
        path = canonical_rule_path(path)
        if path_identity(path)[0] == FAMILY:
            continue
        if path in marked:
            target = Path(ROOT) / path
            rule = json.loads(target.read_text(encoding="utf8"))
            if "copied_from" in rule:
                source = canonical_rule_path(rule["copied_from"])
                if path_identity(source)[0] == FAMILY:
                    if not validate_copied_rule(str(target), base):
                        raise ValueError("unvalidated Gauss copy: " + path)
                    copies.append(path)
                    continue
        general.append(path)
    return general, copies


def write_paths(path, paths):
    Path(path).write_text("".join(p + "\n" for p in paths), encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="trusted comparison commit")
    ap.add_argument("--general-list", required=True)
    ap.add_argument("--copy-list", required=True)
    args = ap.parse_args()
    paths = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    general, copies = partition(paths, args.base)
    # Write only after successful validation of all selected declarations.
    write_paths(args.general_list, general)
    write_paths(args.copy_list, copies)
    print("Selected %d ordinary rules and %d validated Gauss copies" % (len(general), len(copies)))


if __name__ == "__main__":
    main()
