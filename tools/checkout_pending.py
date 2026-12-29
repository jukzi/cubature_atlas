"""Materialize only the changed rule JSON and corresponding proof files.

Invoked from the sparse pending-proof checkout of the site workflow. The
full site/atlas checks still use a complete checkout.
"""
import argparse
import json
import os
import subprocess


def literal_pattern(path):
    # Non-cone sparse-checkout entries are gitignore-style patterns. Anchor
    # at the repository root and escape literal pattern metacharacters.
    if "\n" in path or "\r" in path:
        raise ValueError("rule path contains a line break")
    return "/" + "".join("\\" + c if c in "\\*?[] " else c for c in path)


def changed_json(base):
    raw = subprocess.check_output([
        "git", "diff", "--no-renames", "--diff-filter=AM", "--name-only", "-z",
        base, "HEAD", "--", "rules",
    ])
    return [path for entry in raw.split(b"\0") if
            (path := os.fsdecode(entry)).endswith(".json")
            and path.rsplit("/", 1)[-1] != "family.json"]


def changed_patterns(paths):
    return sorted({literal_pattern(p) for path in paths
                   for p in (path, path[:-5] + ".proof")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    args = parser.parse_args()
    paths = changed_json(args.base)
    patterns = changed_patterns(paths)
    if patterns:
        subprocess.run(["git", "sparse-checkout", "add", "--stdin"],
                       input=os.fsencode("\n".join(patterns) + "\n"), check=True)
    # Copy validation can resolve a historical source path through the current
    # filesystem layout. Preserve that exact behavior with a full checkout.
    for path in paths:
        with open(path, encoding="utf-8") as file:
            rule = json.load(file)
        if isinstance(rule, dict) and rule.get("copied_from"):
            subprocess.run(["git", "sparse-checkout", "disable"], check=True)
            break


if __name__ == "__main__":
    main()
