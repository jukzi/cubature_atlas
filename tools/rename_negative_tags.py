"""Rename only NI/NO Atlas rule IDs, preserving exact data and trusted proofs.

Dry run by default. After the compatibility code lands, run from a clean
branch with --write; git mv records the physical moves. Existing replay and
copy provenance is not rewritten.
"""
import argparse
from pathlib import Path
import subprocess

from prepare_pr_rules import negative_tag_rename_texts
from rule_paths import NEGATIVE_TAGS, family_directory, negative_name_variants

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    renames = []
    for family in NEGATIVE_TAGS:
        folder = family_directory(ROOT / "rules", family)
        for old in sorted(folder.glob("*/CA-*.json")):
            names = negative_name_variants(old.name, family)
            if len(names) != 2 or old.name == names[0]:
                continue
            new = old.with_name(names[0])
            old_proof = old.with_suffix(".proof")
            new_proof = new.with_suffix(".proof")
            if new.exists() or new_proof.exists():
                raise ValueError(f"Destination already exists: {new}")
            raw, proof = negative_tag_rename_texts(
                old.read_text(encoding="utf8"), old_proof.read_text(encoding="utf8"),
                old.relative_to(ROOT).as_posix(), new.relative_to(ROOT).as_posix(),
            )
            renames.append((old, new, raw, proof))
    for old, new, raw, proof in renames:
        print(f"{old.relative_to(ROOT)} -> {new.name}")
        if args.write:
            for src, dst in ((old, new), (old.with_suffix(".proof"), new.with_suffix(".proof"))):
                subprocess.run(["git", "mv", str(src), str(dst)], cwd=ROOT, check=True)
            new.write_text(raw, encoding="utf8", newline="\n")
            new.with_suffix(".proof").write_text(proof, encoding="utf8", newline="\n")
            subprocess.run(["git", "add", str(new), str(new.with_suffix(".proof"))], cwd=ROOT, check=True)
    print(f"{len(renames)} rules and matching sidecars {'renamed' if args.write else 'would be renamed'}")


if __name__ == "__main__":
    main()
