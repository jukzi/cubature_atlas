"""Set the field "symmetry" of rule files to the key of the symmetry group computed from the nodes and weights.

The key is a short English word per domain (full, chiral, demi, central, mirror, none, ...; see
SYMMETRY_KEYS in tools/atlas_symmetry.py). tools/build_atlas.py rejects a rule whose stored key differs from
the computed one. tools/rule_io.dumps_rule sets the field when it writes a rule, so this program is only needed
for files written in another way.

Usage:
    python tools/set_symmetry.py rules/<family>/<domain>/<id>.json ...
    python tools/set_symmetry.py --all
    python tools/set_symmetry.py --all --check
Only the line of the field changes; the numbers and the interval proof (its checksum covers domain, degree,
quality, nodes and weights) stay valid.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas_symmetry import rule_symmetry_key
from rule_io import unpack_rule, content_sha

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELD = re.compile(r'^ "symmetry": .*?(,?)$', re.M)
QUALITY = re.compile(r'^( "quality": .*,)$', re.M)


def symmetry_text(text):
    """Text of a rule file with the field "symmetry" set to the computed key; returns (new text, key)."""
    data = unpack_rule(json.loads(text))
    key = rule_symmetry_key({"domain": data["domain"], "nodes": data["nodes"], "weights": data["weights"]})
    line = ' "symmetry": ' + json.dumps(key)
    if FIELD.search(text):
        new = FIELD.sub(lambda m: line + m.group(1), text, count=1)
    elif QUALITY.search(text):
        new = QUALITY.sub(lambda m: m.group(1) + "\n" + line + ",", text, count=1)
    else:
        raise ValueError("no field quality to put the field symmetry after")
    if content_sha(new) != content_sha(text):
        raise ValueError("the checksum of the numbers changed")
    json.loads(new)
    return new, key


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", help="rule files (.json)")
    parser.add_argument("--all", action="store_true", help="all rule files of the atlas")
    parser.add_argument("--check", action="store_true", help="only report files whose field differs, change nothing")
    args = parser.parse_args()
    files = list(args.files)
    if args.all:
        from rule_paths import rule_files
        files += sorted(map(str, rule_files(os.path.join(ROOT, "rules"))))
    changed = 0
    for path in files:
        with open(path, encoding="utf8") as fh:
            text = fh.read()
        new, key = symmetry_text(text)
        if new == text:
            continue
        changed += 1
        print("%s: %s" % (os.path.relpath(path, ROOT), key))
        if not args.check:
            with open(path, "w", encoding="utf8") as fh:
                fh.write(new)
    print("%d of %d files %s" % (changed, len(files), "differ" if args.check else "changed"))
    return 1 if args.check and changed else 0


if __name__ == "__main__":
    sys.exit(main())
